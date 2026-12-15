"""Day-to-day use: train a model bundle, then turn recent charging history into a 24-hour forecast and a tariff
recommendation per traffic zone, with explicit warnings for stale, short, gappy or odd input.

Input history (long CSV, one row per zone-hour, local time, no time zone):

    time, zone, volume, duration, occupancy            required
    T, U, nRAIN                                         optional weather (otherwise climatology is used)

``volume`` kWh delivered, ``duration`` charging hours, ``occupancy`` busy piles. Zone ids and pile counts must
exist in the model bundle (they come from UrbanEV ``inf.csv`` at training time).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C, demand as D, tariff as T

MIN_HISTORY_HOURS = 24 * 15            # lag 336 h (14 days) plus the 24 h feature window
REQUIRED = ["time", "zone", "volume", "duration", "occupancy"]
WEATHER = ["T", "U", "nRAIN"]
HORIZON = 24
MODEL_VERSION = 1


class InputError(ValueError):
    """Raised when the input cannot be used at all (a wrong forecast would be worse than none)."""


@dataclass
class Report:
    warnings: list[str] = field(default_factory=list)

    def warn(self, msg: str):
        self.warnings.append(msg)


# --------------------------------------------------------------------------------------------- training
def train_bundle(panel: pd.DataFrame, occ_cap: float = C.OCC_CAP, log=print) -> dict:
    """Fit the three forecasters exactly as validated (train Sep-Dec, early-stop on Jan for the tree count), then
    refit on every month available."""
    from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
    zs = D.zone_stats(panel)
    df = D.make_features(panel, HORIZON, zs)
    df["congested"] = (df["occ_rate"] >= C.SURGE_THRESHOLD).astype(int)
    cols = [c for c in D.feature_columns(df) if c != "congested"]
    tr, va = df[df["period"] == "train"], df[df["period"] == "valid"]
    models = {}
    for name, ycol in (("utilisation", "util"), ("load", "volnorm")):
        m = LGBMRegressor(**D.LGB_PARAMS).fit(tr[cols], tr[ycol], eval_set=[(va[cols], va[ycol])],
                                              callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
        models[name] = LGBMRegressor(**{**D.LGB_PARAMS, "n_estimators": m.best_iteration_}).fit(df[cols], df[ycol])
        log(f"{name}: {m.best_iteration_} trees")
    c = LGBMClassifier(**{**D.LGB_PARAMS, "n_estimators": 300}).fit(
        tr[cols], tr["congested"], eval_set=[(va[cols], va["congested"])],
        callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
    models["congestion"] = LGBMClassifier(**{**D.LGB_PARAMS, "n_estimators": max(c.best_iteration_, 50)}).fit(
        df[cols], df["congested"])
    el = T.estimate_elasticity(panel).iloc[-1]
    wmean = panel.drop_duplicates("time").set_index("time")[WEATHER].groupby(lambda t: t.hour).mean()
    return {"version": MODEL_VERSION, "models": models, "cols": cols, "zone_stats": zs,
            "zones": sorted(int(z) for z in zs.index), "eps_belief": float(el["elasticity"]),
            "eps_ci": (float(el["ci95_low"]), float(el["ci95_high"])), "occ_cap": float(occ_cap),
            "weather_hour_mean": wmean, "trained_until": str(panel["time"].max()),
            "trained_from": str(panel["time"].min())}


def save_bundle(bundle: dict, path) -> None:
    import joblib
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path) -> dict:
    """Bundles are pickles: only load files you trained yourself or fully trust."""
    import joblib
    b = joblib.load(path)
    if not isinstance(b, dict) or b.get("version") != MODEL_VERSION:
        raise InputError(f"{path} is not an evtariff model bundle of version {MODEL_VERSION}")
    return b


# --------------------------------------------------------------------------------------------- input checks
def read_history(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InputError(f"input is missing required columns {missing}; got {list(df.columns)}")
    return df


def clean_history(df: pd.DataFrame, bundle: dict, rep: Report) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    bad_t = int(df["time"].isna().sum())
    if bad_t:
        rep.warn(f"{bad_t} rows have an unreadable time and were dropped")
        df = df[df["time"].notna()]
    if getattr(df["time"].dt, "tz", None) is not None:
        rep.warn("time has a time zone; it was converted to naive local time without shifting. Use the local time the model was trained on (UTC+8)")
        df["time"] = df["time"].dt.tz_localize(None)
    if (df["time"] != df["time"].dt.floor("h")).any():
        rep.warn("some timestamps are not on the hour; they were floored to the hour")
        df["time"] = df["time"].dt.floor("h")
    for c in ["zone", "volume", "duration", "occupancy"] + [w for w in WEATHER if w in df]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["zone"].notna()].astype({"zone": int})
    unknown = sorted(set(df["zone"]) - set(bundle["zones"]))
    if unknown:
        rep.warn(f"{len(unknown)} zone(s) unknown to the model were ignored (first few: {unknown[:5]})")
        df = df[df["zone"].isin(bundle["zones"])]
    if df.empty:
        raise InputError("no usable rows after removing unknown zones and bad timestamps")
    dup = int(df.duplicated(["zone", "time"]).sum())
    if dup:
        rep.warn(f"{dup} duplicate zone-hour rows; the last one was kept")
        df = df.drop_duplicates(["zone", "time"], keep="last")
    neg = int(((df[["volume", "duration", "occupancy"]] < 0).any(axis=1)).sum())
    if neg:
        rep.warn(f"{neg} rows with negative volume/duration/occupancy were set to missing")
        df.loc[(df[["volume", "duration", "occupancy"]] < 0).any(axis=1), ["volume", "duration", "occupancy"]] = np.nan
    return df


def _climatology(bundle: dict, hours: pd.DatetimeIndex) -> pd.DataFrame:
    wm = bundle["weather_hour_mean"]
    return pd.DataFrame({c: wm[c].reindex(hours.hour).to_numpy() for c in WEATHER}, index=hours)


def forecast(bundle: dict, hist: pd.DataFrame, now: pd.Timestamp | None = None, allow_stale: bool = False,
             max_age_hours: int = 3) -> tuple[pd.DataFrame, Report]:
    """Forecast the 24 hours after the last timestamp in ``hist`` and recommend tariff multipliers."""
    rep = Report()
    hist = clean_history(hist, bundle, rep)
    zs = bundle["zone_stats"]
    last = hist["time"].max()
    first = hist["time"].min()

    if (last - first) < pd.Timedelta(hours=MIN_HISTORY_HOURS - 1):
        raise InputError(f"need at least {MIN_HISTORY_HOURS // 24} days of hourly history (the model reads lags up to "
                         f"14 days); got {(last - first) / pd.Timedelta(days=1):.1f} days")
    if now is not None:
        age = (pd.Timestamp(now) - last) / pd.Timedelta(hours=1)
        if age > 24 and not allow_stale:
            raise InputError(f"history is stale: last record {last} is {age:.0f} h before now={now}. The forecast would "
                             f"be for a past day. Pass newer data or --allow-stale to override.")
        if age > max_age_hours:
            rep.warn(f"history is {age:.0f} h old (last record {last}); forecast covers the 24 h after that, "
                     f"not after now")
        if age < 0:
            rep.warn(f"last record {last} is in the future relative to now={now}")
    else:
        rep.warn("freshness not checked (no --now given)")

    horizon_end = last + pd.Timedelta(hours=HORIZON)
    months = {t.month for t in pd.date_range(last + pd.Timedelta(hours=1), horizon_end, freq="h")}
    if months - {9, 10, 11, 12, 1, 2}:
        rep.warn("forecast falls outside Sep-Feb, the only months the model was trained on; demand and weather "
                 "response in other seasons are untested")
    if horizon_end > pd.Timestamp("2023-02-28 23:00"):
        rep.warn("the built-in public-holiday calendar ends in Feb 2023; later holidays are NOT flagged")

    # --- gaps / odd values per zone over the last 14 days ---
    grid = pd.date_range(first, horizon_end, freq="h")
    zones = sorted(hist["zone"].unique())
    missing_zones = sorted(set(bundle["zones"]) - set(zones))
    if missing_zones:
        rep.warn(f"{len(missing_zones)} model zone(s) have no input rows and get no forecast (first few: {missing_zones[:5]})")
    full = pd.MultiIndex.from_product([zones, grid], names=["zone", "time"])
    p = hist.set_index(["zone", "time"]).reindex(full).reset_index()
    p["piles"] = p["zone"].map(zs["piles"]).astype(float)
    recent = p[(p["time"] > last - pd.Timedelta(days=14)) & (p["time"] <= last)]
    miss = recent.groupby("zone")["volume"].apply(lambda s: s.isna().mean())
    flags = pd.Series("ok", index=zones)
    flags[miss > 0.10] = "gaps"
    if (miss > 0.10).any():
        rep.warn(f"{int((miss > 0.10).sum())} zone(s) miss more than 10% of the last 14 days (flagged 'gaps'); "
                 f"their forecasts are less reliable")
    over = (p["duration"] > p["piles"] * 1.05) | (p["occupancy"] > p["piles"] * 1.05)
    if over.any():
        n = int(over.sum())
        rep.warn(f"{n} zone-hours report more charging hours or busy piles than the zone has piles "
                 f"(capacity mismatch?); values were clipped to capacity")
        flags[p.loc[over, "zone"].unique()] = "over_capacity"
    wk = p[(p["time"] > last - pd.Timedelta(days=7)) & (p["time"] <= last)].groupby("zone").agg(
        occ=("occupancy", "mean"), kwh=("volume", "sum"), piles=("piles", "first"))
    stuck = (wk["occ"] >= 0.8 * wk["piles"]) & (wk["kwh"] <= 0)
    if stuck.any():
        rep.warn(f"{int(stuck.sum())} zone(s) report >=80% of piles occupied for a week with zero kWh delivered "
                 f"(flagged 'stuck_occupancy': broken piles or a stuck sensor?); congestion forecasts there are "
                 f"unreliable and no discount is recommended")
        flags[stuck[stuck].index] = "stuck_occupancy"
    day1 = p[(p["time"] > last - pd.Timedelta(hours=24)) & (p["time"] <= last)].groupby("zone")["volume"].mean()
    typical = zs["vol_mean"].reindex(day1.index)
    extreme = day1 > 8 * typical
    if extreme.any():
        rep.warn(f"{int(extreme.sum())} zone(s) averaged over 8x their normal load in the last 24 h (flagged "
                 f"'extreme'); check the meters")
        flags[extreme[extreme].index] = "extreme"
    # --- weather: observed where supplied, hour-of-day climatology elsewhere ---
    clim = _climatology(bundle, grid)
    if all(c in hist.columns for c in WEATHER):
        w = hist.groupby("time")[WEATHER].mean().reindex(grid)
        if w.loc[w.index > last].isna().any().any():
            rep.warn("weather for the forecast hours is climatology (hour-of-day mean), not a weather forecast; "
                     "supply T, U, nRAIN for the future hours to improve it")
        w = w.fillna(clim)
    else:
        w = clim
        rep.warn("no weather columns (T, U, nRAIN) supplied; hour-of-day climatology was used")
    p = p.merge(w.rename_axis("time").reset_index(), on="time", how="left", suffixes=("_in", ""))
    for c in WEATHER:
        if f"{c}_in" in p:
            p = p.drop(columns=f"{c}_in")

    # --- panel in the training layout ---
    p["util"] = (p["duration"] / p["piles"]).clip(0, 1)
    p["occ_rate"] = (p["occupancy"] / p["piles"]).clip(0, 1)
    t = p["time"]
    p["hour"], p["dow"] = t.dt.hour, t.dt.dayofweek
    p["is_weekend"] = (p["dow"] >= 5).astype(int)
    p["period"] = np.where(p["time"] > last, "future", "hist")
    p = p.sort_values(["zone", "time"]).reset_index(drop=True)

    F = D.make_features(p, HORIZON, zs)
    fut = F[F["period"] == "future"].copy()
    if fut.empty:
        raise InputError("could not build features for the forecast hours (history too short or too gappy)")
    cols = bundle["cols"]
    fut["zone_cat"] = pd.Categorical(fut["zone"], categories=sorted(fut["zone"].unique()))
    X = fut[cols]
    m = bundle["models"]
    out = fut[["time", "zone"]].copy()
    out["util_pred"] = np.clip(m["utilisation"].predict(X), 0, 1)
    out["load_kwh_pred"] = np.clip(m["load"].predict(X), 0, None) * fut["vol_mean"].to_numpy()
    out["congestion_prob"] = m["congestion"].predict_proba(X)[:, 1]
    out["rel_util_pred"] = out["util_pred"] / fut["util_ceiling"].to_numpy()

    occ = p.pivot(index="time", columns="zone", values="occ_rate")
    ref = pd.concat([occ.shift(168).stack(future_stack=True).rename("o168"),
                     occ.shift(24).stack(future_stack=True).rename("o24")], axis=1).reset_index()
    out = out.merge(ref, on=["time", "zone"], how="left")
    out["occ_ref"] = out[["o168", "o24"]].max(axis=1).fillna(0.5)     # unknown occupancy: no discount allowed
    out["multiplier"] = T.policy_target(out, eps_belief=bundle["eps_belief"], occ_cap=bundle["occ_cap"])
    out["tariff_inr_per_kwh"] = C.BASELINE_TARIFF_INR * out["multiplier"]
    out["action"] = np.select([out["multiplier"] > 1.001, out["multiplier"] < 0.999], ["surge", "discount"], "hold")
    out["data_quality"] = out["zone"].map(flags)
    out = out.drop(columns=["o168", "o24"]).sort_values(["time", "zone"]).reset_index(drop=True)
    rep.warn("tariffs are a SIMULATION-based recommendation: the price sensitivity "
             f"({bundle['eps_belief']:.2f}, 95% CI {bundle['eps_ci'][0]:.2f} to {bundle['eps_ci'][1]:.2f}) is an "
             "association from observational data, and Rs/kWh is rescaled so the historic mean is Rs 15")
    return out, rep


def export_sample(raw_dir, end: str, days: int = 21) -> pd.DataFrame:
    """Cut a demo history out of the UrbanEV raw files (wide tables -> the long input format)."""
    old = C.RAW
    C.RAW = Path(raw_dir)
    try:
        from . import data
        raw = data.load_raw()
    finally:
        C.RAW = old
    end_t = pd.Timestamp(end)
    start = end_t - pd.Timedelta(days=days) + pd.Timedelta(hours=1)
    parts = {n: raw["wide"][n].loc[start:end_t].stack().rename(n) for n in ("volume", "duration", "occupancy")}
    df = pd.concat(parts.values(), axis=1).reset_index()
    df.columns = ["time", "zone", "volume", "duration", "occupancy"]
    df = df.merge(raw["weather"].loc[start:end_t].reset_index().rename(columns={"index": "time"}), on="time", how="left")
    return df
