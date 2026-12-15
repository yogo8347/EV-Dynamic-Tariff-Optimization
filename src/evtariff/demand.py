"""Demand Prediction Agent: forecast zone-hour charging load, utilisation and congestion risk.

Forecast design
---------------
* Unit of prediction : traffic zone x hour (275 zones, 4,344 hours).
* Horizon            : ``h`` hours ahead (h=24 = day-ahead, which is what a tariff schedule needs;
                       h=1 is reported as an operational reference).
* Leak-free features : only lags of at least ``h`` hours, calendar, public holidays and weather
                       (actual weather stands in for a weather forecast - a stated assumption).
* Models             : seasonal-naive (same hour last week), Ridge, global LightGBM.
* Split              : chronological. Fit on Sep-Dec, tune on Jan, report on untouched Feb.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.linear_model import Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

from . import config as C

# Chinese public holidays inside the window (State Council schedule, dates inclusive).
HOLIDAYS = [("2022-09-10", "2022-09-12"), ("2022-10-01", "2022-10-07"),
            ("2022-12-31", "2023-01-02"), ("2023-01-21", "2023-01-27")]


def holiday_flag(times: pd.Series) -> pd.Series:
    flag = pd.Series(0, index=times.index)
    d = times.dt.normalize()
    for a, b in HOLIDAYS:
        flag[(d >= a) & (d <= b)] = 1
    return flag


def zone_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Static per-zone descriptors computed on the TRAIN period only (no look-ahead)."""
    tr = panel[panel["period"] == "train"]
    g = tr.groupby("zone")
    return pd.DataFrame({
        "piles": g["piles"].first(),
        "vol_mean": g["volume"].mean().clip(lower=1.0),
        "util_mean": g["util"].mean(),
        "util_ceiling": g["util"].quantile(0.95).clip(lower=0.05),
    })


def make_features(panel: pd.DataFrame, horizon: int = 24, zs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Zone-hour feature table for a given forecast horizon (all lags >= horizon).

    ``zs`` are the per-zone descriptors; by default they are computed from the train period of ``panel``. A
    deployed model passes the descriptors it was trained with, so new data never changes them."""
    zs = zone_stats(panel) if zs is None else zs
    p = panel.merge(zs[["vol_mean", "util_mean", "util_ceiling"]], left_on="zone", right_index=True)
    p["volnorm"] = p["volume"] / p["vol_mean"]
    h = horizon
    feats = {}
    for var in ("util", "volnorm", "occ_rate"):
        wide = p.pivot(index="time", columns="zone", values=var).sort_index()
        for lag in (h, h + 24, h + 48, h + 144, 168, 336):
            if lag >= h:
                feats[f"{var}_lag{lag}"] = wide.shift(lag).stack()
        feats[f"{var}_sameh7"] = (sum(wide.shift(h + 24 * k) for k in range(7)) / 7).stack()
        feats[f"{var}_day_mean"] = wide.shift(h).rolling(24, min_periods=12).mean().stack()
        feats[f"{var}_day_max"] = wide.shift(h).rolling(24, min_periods=12).max().stack()
    F = pd.DataFrame(feats)
    F.index.names = ["time", "zone"]
    F = F.reset_index()
    base = p[["time", "zone", "period", "volume", "util", "occ_rate", "volnorm", "piles", "vol_mean",
              "util_ceiling", "util_mean", "hour", "dow", "is_weekend", "T", "U", "nRAIN"]]
    out = base.merge(F, on=["time", "zone"], how="left")
    out["holiday"] = holiday_flag(out["time"]).to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["zone_cat"] = out["zone"].astype("category")
    return out.dropna(subset=[c for c in out.columns if c.endswith(f"lag{max(h, 336)}")]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"time", "zone", "period", "volume", "util", "occ_rate", "volnorm", "vol_mean", "util_ceiling"}
    return [c for c in df.columns if c not in drop]


def regression_metrics(y, yhat) -> dict:
    return {"RMSE": float(np.sqrt(mean_squared_error(y, yhat))), "MAE": float(mean_absolute_error(y, yhat)),
            "R2": float(r2_score(y, yhat))}


LGB_PARAMS = dict(n_estimators=600, learning_rate=0.1, num_leaves=63, min_child_samples=200, max_bin=127,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  random_state=C.SEED, n_jobs=-1, verbose=-1)


def _fit_lgb(Xtr, ytr, Xva, yva):
    m = LGBMRegressor(**LGB_PARAMS)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
    return m


def run_demand_agent(panel: pd.DataFrame, horizon: int = 24):
    """Train/evaluate the forecasters. Returns (metrics table, scored frame, fitted artefacts)."""
    df = make_features(panel, horizon)
    cols = feature_columns(df)
    tr, va, te = (df[df["period"] == s] for s in ("train", "valid", "test"))
    trva = pd.concat([tr, va])
    rows = []

    def add(target, model, y_true, y_hat, scale=None):
        y_true, y_hat = np.asarray(y_true), np.asarray(y_hat)
        if scale is not None:
            y_true, y_hat = y_true * scale, y_hat * scale
        rows.append({"horizon_h": horizon, "target": target, "model": model, **regression_metrics(y_true, y_hat)})

    scored = te[["time", "zone", "period", "volume", "util", "occ_rate", "piles", "util_ceiling",
                 "hour", "dow", "is_weekend", "vol_mean"]].copy()
    models = {}
    # ---- utilisation (0-1) and load (kWh; modelled per zone-mean then rescaled) ----
    for target, ycol, scale_col in (("utilisation", "util", None), ("load_kwh", "volnorm", "vol_mean")):
        scale = te[scale_col].to_numpy() if scale_col else None
        lag_week = te[f"{'util' if ycol == 'util' else 'volnorm'}_lag168"].fillna(te[ycol].mean())
        add(target, "seasonal naive (same hour last week)", te[ycol], lag_week, scale)
        ridge_cols = [c for c in cols if c not in ("zone_cat",)]
        mu = tr[ridge_cols].mean(); sd = tr[ridge_cols].std().replace(0, 1)
        rg = Ridge(alpha=10.0).fit(((tr[ridge_cols] - mu) / sd).fillna(0), tr[ycol])
        add(target, "Ridge (lag features)", te[ycol], rg.predict(((te[ridge_cols] - mu) / sd).fillna(0)), scale)
        m = _fit_lgb(tr[cols], tr[ycol], va[cols], va[ycol])
        best = m.best_iteration_
        final = LGBMRegressor(**{**LGB_PARAMS, "n_estimators": best}).fit(trva[cols], trva[ycol])
        yhat = np.clip(final.predict(te[cols]), 0, None)
        add(target, "LightGBM (global)", te[ycol], yhat, scale)
        scored[f"{target}_pred"] = yhat * (scale if scale is not None else 1.0)
        if target == "load_kwh":
            scored["load_kwh_actual"] = te["volume"].to_numpy()
        models[target] = (final, best)
    scored["util_pred"] = scored["utilisation_pred"].clip(0, 1)
    scored["rel_util_pred"] = scored["util_pred"] / scored["util_ceiling"]
    scored["rel_util_actual"] = scored["util"] / scored["util_ceiling"]

    # ---- congestion probability: P(busy piles >= 80% of capacity) ----
    for d in (tr, va, te, trva):
        d.loc[:, "congested"] = (d["occ_rate"] >= C.SURGE_THRESHOLD).astype(int)
    clf = LGBMClassifier(**{**LGB_PARAMS, "n_estimators": 300, "learning_rate": 0.1, "is_unbalance": False})
    clf.fit(tr[cols], tr["congested"], eval_set=[(va[cols], va["congested"])],
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
    clf_final = LGBMClassifier(**{**LGB_PARAMS, "n_estimators": max(clf.best_iteration_, 50)}).fit(trva[cols], trva["congested"])
    pc = clf_final.predict_proba(te[cols])[:, 1]
    scored["congestion_prob"] = pc
    scored["congested"] = te["congested"].to_numpy()
    rows.append({"horizon_h": horizon, "target": "congestion (occ>=80%)", "model": "LightGBM classifier",
                 "ROC_AUC": roc_auc_score(te["congested"], pc), "PR_AUC": average_precision_score(te["congested"], pc),
                 "Brier": brier_score_loss(te["congested"], pc), "base_rate": float(te["congested"].mean())})
    importance = pd.Series(models["load_kwh"][0].feature_importances_, index=cols).sort_values(ascending=False)
    return pd.DataFrame(rows), scored, importance
