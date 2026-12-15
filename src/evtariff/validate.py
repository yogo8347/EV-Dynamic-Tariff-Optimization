"""Honest validation of the demand and pricing agents.

What this module adds on top of ``demand.run_demand_agent`` / ``tariff``:

* baselines that are hard to beat (persistence, same-hour-last-week, zone x hour-of-week mean, zone mean);
* train / validation / test scores for the same model (over- and under-fitting check) and a learning curve;
* R2 on the pooled kWh scale (flattered by a few large zones) next to R2 on the zone-normalised scale;
* day-block bootstrap intervals (the unit of resampling is a calendar day, because hours within a day are
  strongly dependent);
* pricing settings (the congestion cap) chosen on the VALIDATION month with models that never saw it, then the
  test month scored once, with intervals, an elasticity sweep and a random-placebo comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C, demand as D, tariff as T

TARGETS = {"utilisation": ("util", None), "load_kwh": ("volnorm", "vol_mean")}


# ------------------------------------------------------------------------------------------------ bootstrap
def day_bootstrap(parts: pd.DataFrame, stat, n: int = 1000, seed: int = C.SEED) -> tuple[float, float, float]:
    """``parts`` has one row per day of additive sufficient statistics; ``stat`` maps summed parts to a number.
    Returns (point estimate, 2.5%, 97.5%) from resampling whole days with replacement."""
    rng = np.random.default_rng(seed)
    arr = parts.to_numpy(dtype=float)
    cols = {c: i for i, c in enumerate(parts.columns)}

    def f(s):
        return stat({c: s[i] for c, i in cols.items()})
    point = f(arr.sum(0))
    k = len(arr)
    draws = [f(arr[rng.integers(0, k, k)].sum(0)) for _ in range(n)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def reg_parts(date, y, yhat, y_ref=None) -> pd.DataFrame:
    """Additive per-day pieces for RMSE / MAE / R2 (y_ref lets R2 be defined against another scale)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    d = pd.DataFrame({"n": 1.0, "se": (y - yhat) ** 2, "ae": np.abs(y - yhat), "sy": y, "syy": y ** 2})
    return d.groupby(np.asarray(date)).sum()


def reg_stat_rmse(s): return float(np.sqrt(s["se"] / s["n"]))
def reg_stat_mae(s): return float(s["ae"] / s["n"])
def reg_stat_r2(s): return float(1 - s["se"] / (s["syy"] - s["sy"] ** 2 / s["n"]))


def reg_row(name, target, split, date, y, yhat, ci=True, extra=None) -> dict:
    p = reg_parts(date, y, yhat)
    row = {"target": target, "split": split, "model": name}
    for lab, fn in (("R2", reg_stat_r2), ("RMSE", reg_stat_rmse), ("MAE", reg_stat_mae)):
        if ci:
            pt, lo, hi = day_bootstrap(p, fn, n=400)
            row.update({lab: pt, f"{lab}_lo": lo, f"{lab}_hi": hi})
        else:
            row[lab] = fn(p.sum().to_dict())
    return {**row, **(extra or {})}


# ------------------------------------------------------------------------------------------------ demand
def _fit_reg(Xtr, ytr, Xva, yva):
    m = LGBMRegressor(**D.LGB_PARAMS)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
    return m


def demand_validation(panel: pd.DataFrame, horizon: int = 24, log=print):
    """Return dict of tables plus the scored validation and test frames used by the pricing check."""
    df = D.make_features(panel, horizon)
    df["congested"] = (df["occ_rate"] >= C.SURGE_THRESHOLD).astype(int)
    cols = D.feature_columns(df)
    cols = [c for c in cols if c != "congested"]
    tr, va, te = (df[df["period"] == s].copy() for s in ("train", "valid", "test"))
    trva = pd.concat([tr, va])
    rows, scored = [], {}
    curve = []

    for target, (ycol, scale_col) in TARGETS.items():
        sc = (lambda d: d[scale_col].to_numpy()) if scale_col else (lambda d: 1.0)
        kind = "volnorm" if ycol == "volnorm" else "util"
        A = _fit_reg(tr[cols], tr[ycol], va[cols], va[ycol])
        best = A.best_iteration_
        B = LGBMRegressor(**{**D.LGB_PARAMS, "n_estimators": best}).fit(trva[cols], trva[ycol])
        log(f"{target}: best_iter={best}")
        pa_tr, pa_va = np.clip(A.predict(tr[cols]), 0, None), np.clip(A.predict(va[cols]), 0, None)
        pb_te = np.clip(B.predict(te[cols]), 0, None)
        scored[target] = (pa_va, pb_te)

        # --- same model, three splits: the over / under-fitting check (model A never saw test; B refit) ---
        for split, d, p in (("train (in-sample)", tr, pa_tr), ("validation (used for early stopping)", va, pa_va),
                            ("test (refit on train+valid)", te, pb_te)):
            rows.append(reg_row("LightGBM", target, split, d["date"] if "date" in d else d["time"].dt.normalize(),
                                d[ycol].to_numpy() * sc(d), p * sc(d), ci=split.startswith("test"),
                                extra={"scale": "kWh pooled" if scale_col else "0-1"}))
            rows.append(reg_row("LightGBM", target + " (normalised)", split, d["time"].dt.normalize(),
                                d[ycol], p, ci=False, extra={"scale": "zone-normalised"}))

        # --- baselines on TEST, always scored with identical rows ---
        dte = te["time"].dt.normalize()
        key = [te["zone"].to_numpy(), te["dow"].to_numpy(), te["hour"].to_numpy()]
        how = trva.groupby(["zone", "dow", "hour"])[ycol].mean()
        how_pred = how.reindex(pd.MultiIndex.from_arrays(key)).to_numpy()
        how_pred = np.where(np.isnan(how_pred), trva[ycol].mean(), how_pred)
        zmean = tr.groupby("zone")[ycol].mean()
        mean_pred = te["zone"].map(zmean).fillna(tr[ycol].mean()).to_numpy()
        ridge_cols = [c for c in cols if c != "zone_cat"]
        mu, sd = tr[ridge_cols].mean(), tr[ridge_cols].std().replace(0, 1)
        rg = Ridge(alpha=10.0).fit(((tr[ridge_cols] - mu) / sd).fillna(0), tr[ycol])
        base = {
            "zone mean (mean model)": mean_pred,
            "persistence (same hour yesterday)": te[f"{kind}_lag24"].fillna(te[ycol].mean()).to_numpy(),
            "seasonal naive (same hour last week)": te[f"{kind}_lag168"].fillna(te[ycol].mean()).to_numpy(),
            "zone x hour-of-week mean (train+valid)": how_pred,
            "Ridge (lag features)": np.clip(rg.predict(((te[ridge_cols] - mu) / sd).fillna(0)), 0, None),
        }
        for nm, p in base.items():
            rows.append(reg_row(nm, target, "test (baseline)", dte, te[ycol].to_numpy() * sc(te), p * sc(te), ci=True,
                                extra={"scale": "kWh pooled" if scale_col else "0-1"}))
            rows.append(reg_row(nm, target + " (normalised)", "test (baseline)", dte, te[ycol], p, ci=False,
                                extra={"scale": "zone-normalised"}))
        # MSE skill of LightGBM over each baseline, with a day-block interval
        e_l = (te[ycol].to_numpy() - pb_te) ** 2
        for nm, p in base.items():
            e_b = (te[ycol].to_numpy() - p) ** 2
            parts = pd.DataFrame({"l": e_l, "b": e_b}).groupby(dte.to_numpy()).sum()
            pt, lo, hi = day_bootstrap(parts, lambda s: 1 - s["l"] / s["b"], n=400)
            rows.append({"target": target, "split": "test", "model": f"skill of LightGBM vs {nm}",
                         "R2": pt, "R2_lo": lo, "R2_hi": hi, "scale": "MSE skill = 1 - MSE_lgb / MSE_base"})

        # --- learning curve: more training months, fixed trees, scored on validation ---
        for upto in (9, 10, 11, 12):
            sub = tr[tr["time"].dt.month.between(9, upto)]
            m = LGBMRegressor(**{**D.LGB_PARAMS, "n_estimators": best}).fit(sub[cols], sub[ycol])
            pv = np.clip(m.predict(va[cols]), 0, None)
            curve.append({"target": target, "train_months": f"Sep-{['', '', '', '', '', '', '', '', '', 'Sep', 'Oct', 'Nov', 'Dec'][upto]}",
                          "n_train": len(sub),
                          "R2_train": 1 - ((sub[ycol] - np.clip(m.predict(sub[cols]), 0, None)) ** 2).sum() / ((sub[ycol] - sub[ycol].mean()) ** 2).sum(),
                          "R2_valid": 1 - ((va[ycol] - pv) ** 2).sum() / ((va[ycol] - va[ycol].mean()) ** 2).sum()})
        log(f"{target} done")

    # --- congestion classifier vs simple rules ---
    clfA = LGBMClassifier(**{**D.LGB_PARAMS, "n_estimators": 300})
    clfA.fit(tr[cols], tr["congested"], eval_set=[(va[cols], va["congested"])],
             callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
    clfB = LGBMClassifier(**{**D.LGB_PARAMS, "n_estimators": max(clfA.best_iteration_, 50)}).fit(trva[cols], trva["congested"])
    pc_va, pc_te = clfA.predict_proba(va[cols])[:, 1], clfB.predict_proba(te[cols])[:, 1]
    howc = trva.groupby(["zone", "dow", "hour"])["congested"].mean()
    how_c = howc.reindex(pd.MultiIndex.from_arrays([te["zone"], te["dow"], te["hour"]])).fillna(0).to_numpy()
    scores = {"LightGBM classifier": pc_te,
              "occupancy yesterday same hour (persistence)": te["occ_rate_lag24"].fillna(0).to_numpy(),
              "occupancy last week same hour": te["occ_rate_lag168"].fillna(0).to_numpy(),
              "mean occupancy same hour over last 7 days": te["occ_rate_sameh7"].fillna(0).to_numpy(),
              "zone x hour-of-week congestion frequency": how_c}
    dte = te["time"].dt.normalize().to_numpy()
    days = np.unique(dte)
    idx_by_day = {d: np.where(dte == d)[0] for d in days}
    rng = np.random.default_rng(C.SEED)
    y = te["congested"].to_numpy()
    crow = []
    boots = [np.concatenate([idx_by_day[d] for d in rng.choice(days, len(days))]) for _ in range(200)]
    for nm, s in scores.items():
        r = {"model": nm, "ROC_AUC": roc_auc_score(y, s), "PR_AUC": average_precision_score(y, s)}
        ra = [roc_auc_score(y[i], s[i]) for i in boots]
        pa = [average_precision_score(y[i], s[i]) for i in boots]
        r.update({"ROC_AUC_lo": np.percentile(ra, 2.5), "ROC_AUC_hi": np.percentile(ra, 97.5),
                  "PR_AUC_lo": np.percentile(pa, 2.5), "PR_AUC_hi": np.percentile(pa, 97.5), "base_rate": float(y.mean())})
        crow.append(r)
    # calibration of the classifier on test (deciles of predicted probability)
    q = pd.qcut(pd.Series(pc_te).rank(method="first"), 10, labels=False)
    calib = pd.DataFrame({"bin": q, "pred": pc_te, "obs": y}).groupby("bin").mean().reset_index()
    cal_in = {"train_valid_AUC_check": float(roc_auc_score(va["congested"], pc_va))}

    va_scored = va[["time", "zone"]].copy()
    va_scored["util_pred"], va_scored["load_kwh_pred"] = scored["utilisation"][0], scored["load_kwh"][0] * va["vol_mean"].to_numpy()
    te_scored = te[["time", "zone"]].copy()
    te_scored["util_pred"], te_scored["load_kwh_pred"] = scored["utilisation"][1], scored["load_kwh"][1] * te["vol_mean"].to_numpy()
    for s, d in ((va_scored, va), (te_scored, te)):
        s["util_pred"] = s["util_pred"].clip(0, 1)
        s["rel_util_pred"] = s["util_pred"] / d["util_ceiling"].to_numpy()
    tables = {"validation_demand": pd.DataFrame(rows), "validation_learning_curve": pd.DataFrame(curve),
              "validation_congestion": pd.DataFrame(crow), "validation_congestion_calibration": calib}
    return tables, va_scored, te_scored, cal_in


# ------------------------------------------------------------------------------------------------ pricing
def pricing_frame(scored: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    cols = ["time", "zone", "date", "hour", "piles", "price_inr", "cost_inr", "volume", "util", "occ_rate"]
    d = scored.merge(panel[cols], on=["time", "zone"])
    occ = panel.pivot(index="time", columns="zone", values="occ_rate")
    ref = pd.concat([occ.shift(168).stack().rename("o168"), occ.shift(24).stack().rename("o24")], axis=1).reset_index()
    d = d.merge(ref, on=["time", "zone"], how="left")
    fill = panel[panel["period"] == "train"].groupby("zone")["occ_rate"].mean()      # train-only fill, no look-ahead
    for c in ("o168", "o24"):
        d[c] = d[c].fillna(d["zone"].map(fill))
    d["occ_ref"] = d[["o168", "o24"]].max(axis=1)
    return d.sort_values(["time", "zone"]).reset_index(drop=True)


def _day_parts(sim: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    low = (base["util"] < C.DISCOUNT_THRESHOLD).to_numpy()
    p = pd.DataFrame({"rev": sim["revenue"].to_numpy(), "rev0": base["revenue"].to_numpy(),
                      "kwh": sim["kwh"].to_numpy(), "kwh0": base["kwh"].to_numpy(),
                      "q": sim["queue_proxy"].to_numpy(), "q0": base["queue_proxy"].to_numpy(),
                      "off": np.where(low, sim["kwh"], 0.0), "off0": np.where(low, base["kwh"], 0.0)})
    return p.groupby(sim["date"].to_numpy()).sum()


def pricing_with_ci(d: pd.DataFrame, m: np.ndarray, eps_true: float, shift: float = C.DEFAULT_SHIFT_SHARE) -> dict:
    base = T.simulate(d, np.ones(len(d)), eps_true, shift)
    sim = T.simulate(d, m, eps_true, shift, base_m=np.ones(len(d)))
    parts = _day_parts(sim, base)
    stats = {"revenue_gain_pct": lambda s: 100 * (s["rev"] / s["rev0"] - 1),
             "kwh_change_pct": lambda s: 100 * (s["kwh"] / s["kwh0"] - 1),
             "offpeak_uplift_pct": lambda s: 100 * (s["off"] / s["off0"] - 1),
             "queue_reduction_pct": lambda s: 100 * (1 - s["q"] / s["q0"]) if s["q0"] > 0 else np.nan}
    out = {"queue_base_pile_hours": float(parts["q0"].sum())}
    for k, fn in stats.items():
        pt, lo, hi = day_bootstrap(parts, fn, n=1000)
        out.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
    return out


def choose_cap_on_validation(d_valid: pd.DataFrame, eps_belief: float, caps=(0.75, 0.6, 0.5, 0.4, 0.3),
                             max_kwh_loss_pct=3.0) -> tuple[float, pd.DataFrame]:
    """Pick the congestion cap on the validation month: highest revenue gain with no kWh loss beyond
    ``max_kwh_loss_pct`` and a non-increasing queue. Nothing from the test month is used."""
    rows = []
    base = T.simulate(d_valid, np.ones(len(d_valid)), eps_belief)
    for cap in caps:
        m = T.policy_target(d_valid, eps_belief, occ_cap=cap)
        k = T.kpis(T.simulate(d_valid, m, eps_belief, base_m=np.ones(len(d_valid))), base)
        ok = k["kwh_change_pct"] >= -max_kwh_loss_pct and k["queue_proxy_reduction_pct"] >= 0
        rows.append({"occ_cap": cap, "feasible": ok, **k})
    tab = pd.DataFrame(rows)
    feas = tab[tab["feasible"]]
    best = feas.sort_values("revenue_gain_pct", ascending=False).iloc[0]["occ_cap"] if len(feas) else C.OCC_CAP
    return float(best), tab


def placebo(d: pd.DataFrame, m: np.ndarray, eps: float, n: int = 20, seed: int = C.SEED) -> dict:
    """Same multipliers, assigned to RANDOM zone-hours: shows how much of the gain is the forecast targeting
    and how much is just 'raising prices when demand is inelastic'."""
    rng = np.random.default_rng(seed)
    base = T.simulate(d, np.ones(len(d)), eps)
    res = []
    for _ in range(n):
        k = T.kpis(T.simulate(d, rng.permutation(m), eps, base_m=np.ones(len(d))), base)
        res.append((k["revenue_gain_pct"], k["queue_proxy_reduction_pct"], k["offpeak_uplift_pct"], k["kwh_change_pct"]))
    r = np.array(res)
    return {"placebo_revenue_gain_pct": r[:, 0].mean(), "placebo_queue_reduction_pct": r[:, 1].mean(),
            "placebo_offpeak_uplift_pct": r[:, 2].mean(), "placebo_kwh_change_pct": r[:, 3].mean()}
