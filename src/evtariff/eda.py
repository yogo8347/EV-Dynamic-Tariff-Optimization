"""Exploratory analysis: every figure is tied to a pricing implication and saved with its numbers."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import config as C
from .demand import HOLIDAYS

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
PAL = {"peak": "#d1495b", "shoulder": "#edae49", "off": "#00798c", "base": "#30638e", "grey": "#8d99ae"}


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def daypart_labels(panel: pd.DataFrame) -> pd.Series:
    """Peak / shoulder / off-peak by hour, from the TRAIN-period city-wide load profile (top / bottom third)."""
    prof = panel[panel["period"] == "train"].groupby("hour")["volume"].sum()
    rank = prof.rank(pct=True)
    lab = pd.Series(np.where(rank > 2 / 3, "peak", np.where(rank <= 1 / 3, "off-peak", "shoulder")), index=prof.index)
    return panel["hour"].map(lab)


def cluster_zones(panel: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Station-type proxy: k-means on each zone's normalised 24h weekday profile + weekend ratio."""
    tr = panel[panel["period"] == "train"]
    wd = tr[tr["is_weekend"] == 0].groupby(["zone", "hour"])["volume"].mean().unstack()
    we = tr[tr["is_weekend"] == 1].groupby("zone")["volume"].mean()
    prof = wd.div(wd.sum(axis=1), axis=0)
    X = prof.copy()
    X["weekend_ratio"] = (we / wd.mean(axis=1)).clip(0, 3)
    X.columns = X.columns.astype(str)
    lab = KMeans(k, n_init=20, random_state=C.SEED).fit_predict(StandardScaler().fit_transform(X))
    out = pd.DataFrame({"zone": prof.index, "cluster": lab}).set_index("zone")
    night = prof.loc[:, 0:6].sum(axis=1)  # prof columns are integer hours
    day = prof.loc[:, 9:17].sum(axis=1)
    summ = pd.DataFrame({"night_share": night.groupby(out["cluster"]).mean(), "day_share": day.groupby(out["cluster"]).mean()})
    names = {}
    names[summ["night_share"].idxmax()] = "overnight-heavy"
    rest = [c for c in summ.index if c not in names]
    if rest:
        names[summ.loc[rest, "day_share"].idxmax()] = "daytime public"
        for c in rest:
            names.setdefault(c, "mixed / evening")
    out["segment"] = out["cluster"].map(names)
    return out


def run_eda(panel: pd.DataFrame) -> dict:
    res = {}
    panel = panel.copy()
    panel["daypart"] = daypart_labels(panel)
    seg = cluster_zones(panel)
    panel = panel.merge(seg["segment"], left_on="zone", right_index=True)
    res["segments"] = seg.reset_index()

    # 1. long-run trend -------------------------------------------------------------------------
    daily = panel.groupby("date")["volume"].sum() / 1e3
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(daily.index, daily.values, color=PAL["grey"], lw=0.8, label="daily MWh")
    ax.plot(daily.index, daily.rolling(7, center=True).mean(), color=PAL["base"], lw=2, label="7-day mean")
    for a, b in HOLIDAYS:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=PAL["peak"], alpha=0.12)
    ax.set(title="Long-run demand: Shenzhen charging load (shaded = public holidays)", ylabel="MWh / day")
    ax.legend(frameon=False)
    _save(fig, "01_long_run_demand")
    monthly = panel.groupby(panel["time"].dt.to_period("M"))["volume"].sum() / 1e6
    res["monthly_gwh"] = monthly.rename("GWh").reset_index().astype({"time": str})

    # 2. intraday cycles, weekday vs weekend, by segment ---------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    for ax, (s, g) in zip(axes, panel.groupby("segment")):
        for wk, ls in ((0, "-"), (1, "--")):
            h = g[g["is_weekend"] == wk].groupby("hour")["util"].mean()
            ax.plot(h.index, h.values * 100, ls, lw=2, label="weekend" if wk else "weekday", color=PAL["base"] if wk == 0 else PAL["peak"])
        ax.set(title=f"{s} ({g['zone'].nunique()} zones)", xlabel="hour of day")
    axes[0].set_ylabel("mean charger utilisation, %")
    axes[0].legend(frameon=False)
    _save(fig, "02_intraday_by_segment")
    prof = panel.groupby(["segment", "is_weekend", "hour"])["util"].mean().reset_index()
    res["intraday_profile"] = prof

    # 3. hour x day-of-week heatmap -------------------------------------------------------------
    hm = panel.groupby(["dow", "hour"])["util"].mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(hm.values, aspect="auto", cmap="YlOrRd")
    ax.set(yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], xticks=range(0, 24, 2),
           xticklabels=range(0, 24, 2), xlabel="hour of day", title="Mean utilisation (%) - demand is highest overnight, not in the evening")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="%")
    _save(fig, "03_hour_by_weekday_heatmap")

    # 4. volatility by daypart --------------------------------------------------------------------
    vol = panel.groupby(["daypart", "zone"])["util"].agg(["mean", "std"]).reset_index()
    vol["cv"] = vol["std"] / vol["mean"].replace(0, np.nan)
    summ = vol.groupby("daypart").agg(mean_util=("mean", "mean"), std_util=("std", "mean"), cv=("cv", "median"))
    summ = summ.reindex(["peak", "shoulder", "off-peak"])
    res["volatility_by_daypart"] = summ.reset_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(summ.index, summ["cv"], color=[PAL["peak"], PAL["shoulder"], PAL["off"]])
    ax.set(title="Volatility (median CV of utilisation per zone)", ylabel="std / mean")
    _save(fig, "04_volatility_by_daypart")

    # 5. spatial overload / underload table -------------------------------------------------------
    zs = panel.groupby("zone").agg(piles=("piles", "first"), mean_util=("util", "mean"), p95_util=("util", lambda s: s.quantile(0.95)),
                                   share_occ_ge80=("occ_rate", lambda s: (s >= 0.8).mean()),
                                   share_util_lt30=("util", lambda s: (s < 0.3).mean()),
                                   queue_proxy_total=("queue_proxy", "sum"),
                                   segment=("segment", "first")).reset_index()
    zs["flag"] = np.select([zs["share_occ_ge80"] >= zs["share_occ_ge80"].quantile(0.9), zs["mean_util"] <= zs["mean_util"].quantile(0.1)],
                           ["overloaded", "underused"], "normal")
    res["zone_utilisation"] = zs.sort_values("share_occ_ge80", ascending=False)
    when = panel[panel["occ_rate"] >= 0.8].groupby("hour").size().reindex(range(24), fill_value=0)
    res["congestion_hours"] = when.rename("hours_with_occ_ge80").reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(when.index, when.values, color=PAL["peak"])
    ax.set(title="When zones hit >=80% occupancy (zone-hours, Sep-Feb)", xlabel="hour of day", ylabel="zone-hours")
    _save(fig, "05_congestion_by_hour")

    # 6. price signal vs demand: TOU zones vs flat zones ------------------------------------------
    nuniq = panel.groupby("zone")["e_price"].nunique()
    panel["tariff_type"] = panel["zone"].map(nuniq.gt(1).map({True: "time-of-use", False: "flat"}))
    sh = panel.groupby(["tariff_type", "hour"])["volume"].sum().unstack(0)
    sh = sh / sh.sum()
    pr = panel.groupby(["tariff_type", "hour"])["price_inr"].mean().unstack(0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), sharex=True)
    for col, c in (("flat", PAL["grey"]), ("time-of-use", PAL["base"])):
        axes[0].plot(sh.index, sh[col] * 100, lw=2, color=c, label=col)
        axes[1].plot(pr.index, pr[col], lw=2, color=c, label=col)
    axes[0].set(title="Share of daily kWh by hour", xlabel="hour", ylabel="% of kWh")
    axes[1].set(title="Average tariff (Rs-equivalent / kWh)", xlabel="hour")
    axes[0].legend(frameon=False)
    _save(fig, "06_tou_vs_flat")
    res["tou_zone_count"] = int((nuniq > 1).sum())
    res["tou_vs_flat_share"] = sh.reset_index()

    # 7. weather ------------------------------------------------------------------------------------
    panel["rain"] = panel["nRAIN"].round().clip(0, 3)
    wx = panel.groupby("rain").agg(mean_util=("util", "mean"), hours=("util", "size")).reset_index()
    res["rain_effect"] = wx
    # 8. correlation of key drivers -----------------------------------------------------------------
    res["panel_segmented"] = panel[["zone", "segment", "tariff_type", "daypart"]].drop_duplicates("zone")
    return res
