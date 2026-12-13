"""Load the raw UrbanEV tables and build the unified zone-by-hour analytical base.

UrbanEV (CC0, Shenzhen, 2022-09-01 .. 2023-02-28, hourly) is reported per traffic-analysis
zone (TAZ). Station-level capacity in ``inf.csv`` is aggregated to the same TAZ level so that
every table shares the same timestamp x zone grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

TABLES_WIDE = ["occupancy", "duration", "volume", "e_price", "s_price"]


def _read_wide(name: str) -> pd.DataFrame:
    df = pd.read_csv(C.RAW / f"{name}.csv", index_col=0, parse_dates=True)
    df.columns = df.columns.astype(int)
    df.index.name = "time"
    return df


def load_raw() -> dict:
    """Return the five wide hourly tables, the zone capacity table and the weather table."""
    wide = {n: _read_wide(n) for n in TABLES_WIDE}
    inf = pd.read_csv(C.RAW / "inf.csv")
    zones = (inf.groupby("TAZID")
                .agg(piles=("charge_count", "sum"), stations=("station_id", "nunique"),
                     lon=("longitude", "mean"), lat=("latitude", "mean"), area=("area", "first"))
                .reindex(wide["occupancy"].columns))
    weather = _load_weather()
    return {"wide": wide, "zones": zones, "weather": weather}


def _load_weather() -> pd.DataFrame:
    """Average the two Shenzhen weather stations (airport, city centre) into one hourly series."""
    frames = []
    for name in ("weather_airport", "weather_central"):
        w = pd.read_csv(C.RAW / f"{name}.csv")
        w["time"] = pd.to_datetime(w["time"], format="%Y/%m/%d %H:%M")
        frames.append(w.set_index("time").add_suffix(f"_{name.split('_')[1]}"))
    w = pd.concat(frames, axis=1).sort_index()
    out = pd.DataFrame(index=w.index)
    for col in ["T", "U", "nRAIN"]:
        out[col] = w[[f"{col}_airport", f"{col}_central"]].mean(axis=1)
    out.index = out.index.floor("h")
    out = out[~out.index.duplicated(keep="first")]
    return out


def validate(raw: dict) -> pd.DataFrame:
    """Data-quality report (written to outputs/tables/data_quality.csv)."""
    rows = []
    for name, df in raw["wide"].items():
        rows.append({
            "table": name, "rows": len(df), "zones": df.shape[1],
            "start": df.index.min(), "end": df.index.max(),
            "missing_hours": int(len(pd.date_range(df.index.min(), df.index.max(), freq="h")) - len(df)),
            "nan_cells": int(df.isna().sum().sum()), "zero_share": float((df == 0).mean().mean()),
            "negative_cells": int((df < 0).sum().sum()),
        })
    return pd.DataFrame(rows)


def build_panel(raw: dict) -> pd.DataFrame:
    """Long-format zone-by-hour panel with economically meaningful features.

    Engineered columns
    ------------------
    util         Charger Utilisation Rate = charging hours / (piles x 1h)         (brief definition)
    occ_rate     Occupancy Density       = busy piles / piles
    queue_proxy  Queue Length Proxy      = piles x max(0, occ_rate - 0.80)       (piles-equivalent waiting)
    price_inr    Observed tariff rescaled so the six-month mean equals the Rs 15 baseline
    cost_inr     Energy procurement cost per kWh on the same rescaling (e_price share)
    revenue_inr  Rs revenue of the hour = kWh x price_inr
    rev_per_kwh  Pricing-efficiency score for the hour
    """
    w, z = raw["wide"], raw["zones"]
    piles = z["piles"]
    long = {name: df.stack().rename(name) for name, df in w.items()}
    panel = pd.concat(long.values(), axis=1).reset_index()
    panel.columns = ["time", "zone"] + list(long)
    panel["piles"] = panel["zone"].map(piles).astype(float)

    panel["util"] = (panel["duration"] / panel["piles"]).clip(0, 1)
    panel["occ_rate"] = (panel["occupancy"] / panel["piles"]).clip(0, 1)
    panel["queue_proxy"] = panel["piles"] * (panel["occ_rate"] - 0.80).clip(lower=0)

    total_cny = panel["e_price"] + panel["s_price"]
    scale = C.BASELINE_TARIFF_INR / total_cny.mean()           # CNY -> baseline-normalised Rs
    panel["price_inr"] = total_cny * scale
    panel["cost_inr"] = panel["e_price"] * scale
    panel["revenue_inr"] = panel["volume"] * panel["price_inr"]
    panel["margin_inr"] = panel["volume"] * (panel["price_inr"] - panel["cost_inr"])
    panel["rev_per_kwh"] = np.where(panel["volume"] > 0, panel["revenue_inr"] / panel["volume"].replace(0, np.nan), np.nan)

    t = panel["time"]
    panel["hour"] = t.dt.hour
    panel["dow"] = t.dt.dayofweek
    panel["is_weekend"] = (panel["dow"] >= 5).astype(int)
    panel["month"] = t.dt.month
    panel["date"] = t.dt.normalize()
    panel = panel.merge(raw["weather"], left_on="time", right_index=True, how="left")
    for col in ["T", "U", "nRAIN"]:                              # transparent gap-filling: forward fill <=3h
        panel[col] = panel.groupby("zone")[col].transform(lambda s: s.ffill(limit=3).bfill(limit=3))
    panel["period"] = np.select(
        [panel["time"] <= pd.Timestamp(C.TRAIN_END), panel["time"] <= pd.Timestamp(C.VALID_END)],
        ["train", "valid"], default="test")
    return panel.sort_values(["zone", "time"]).reset_index(drop=True)


def load_panel(cache: bool = True) -> pd.DataFrame:
    """Build (or load the cached) analytical base."""
    path = C.PROCESSED / "panel.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    panel = build_panel(load_raw())
    if cache:
        C.PROCESSED.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(path)
    return panel
