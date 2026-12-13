"""Figures for the demand, pricing and monitoring stages (reads the tables written by run_pipeline.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import config as C  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10})
BLUE, RED, TEAL, GREY, AMB = "#30638e", "#d1495b", "#00798c", "#8d99ae", "#edae49"
T = lambda n: pd.read_csv(C.TABLES / f"{n}.csv")  # noqa: E731


def save(fig, name):
    fig.tight_layout(); fig.savefig(C.FIGURES / f"{name}.png", bbox_inches="tight"); plt.close(fig)


sched = pd.read_parquet(C.PROCESSED / "tariff_schedule_test.parquet")
sc = pd.read_parquet(C.PROCESSED / "demand_scored.parquet")

# 07 forecast vs actual, city total, one test week
city = sc.groupby("time")[["load_kwh_actual", "load_kwh_pred"]].sum() / 1e3
wk = city.loc["2023-02-13":"2023-02-19"]
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(wk.index, wk["load_kwh_actual"], color=GREY, lw=2, label="actual")
ax.plot(wk.index, wk["load_kwh_pred"], color=BLUE, lw=1.6, label="day-ahead forecast")
ax.set(title="Demand Prediction Agent: city-wide load, one untouched test week", ylabel="MWh / hour"); ax.legend(frameon=False)
save(fig, "07_forecast_vs_actual")

# 08 model comparison
m = T("demand_metrics")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
u = m[m.target == "utilisation"]
axes[0].barh(u.model, u.R2, color=[GREY, AMB, BLUE]); axes[0].set(title="Utilisation R2 (day-ahead, test month)", xlim=(0, 1))
l = m[m.target == "load_kwh"]
axes[1].barh(l.model, l.MAE, color=[GREY, AMB, BLUE]); axes[1].set(title="Load MAE, kWh per zone-hour (lower is better)")
axes[1].set_yticklabels([])
for ax, col, s in ((axes[0], u.R2, "{:.2f}"), (axes[1], l.MAE, "{:.1f}")):
    for i, v in enumerate(col): ax.text(v, i, " " + s.format(v), va="center")
save(fig, "08_model_comparison")

# 09 policy comparison
p = T("policy_comparison").set_index("policy")
p = p.loc[["Historic time-of-use", "Brief rule on absolute utilisation (80% / 30%)", "Agent: surge only", "Agent: discount only", "Agent: surge + discount"]]
lab = ["Historic\ntime-of-use", "Brief rule\n(absolute util.)", "Agent:\nsurge only", "Agent:\ndiscount only", "Agent:\nsurge+discount"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, col, ttl in zip(axes, ["revenue_gain_pct", "offpeak_uplift_pct", "queue_proxy_reduction_pct"],
                        ["Revenue gain vs Rs 15 fixed (%)", "Off-peak uplift (%)", "Queue-proxy reduction (%)"]):
    v = p[col].clip(-60, 60)
    ax.bar(range(len(v)), v, color=[RED if x < 0 else TEAL for x in p[col]]); ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(v))); ax.set_xticklabels(lab, fontsize=6.5, rotation=20); ax.set_title(ttl, fontsize=10)
    for i, x in enumerate(p[col]): ax.text(i, v.iloc[i], f"{x:.1f}", ha="center", va="bottom" if x >= 0 else "top", fontsize=8)
save(fig, "09_policy_comparison")

# 10 robustness heatmaps
r = T("robustness_elasticity_shift")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, col, ttl in zip(axes, ["revenue_gain_pct", "queue_proxy_reduction_pct"], ["Revenue gain (%)", "Queue-proxy reduction (%)"]):
    pv = r.pivot(index="true_elasticity", columns="shift_share", values=col)
    im = ax.imshow(pv.values, cmap="RdYlGn", aspect="auto", vmin=-abs(pv.values).max(), vmax=abs(pv.values).max())
    ax.set(xticks=range(3), xticklabels=pv.columns, yticks=range(4), yticklabels=pv.index, xlabel="share of surge-displaced demand re-appearing off-peak",
           title=ttl); ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]): ax.text(j, i, f"{pv.values[i, j]:.1f}", ha="center", va="center", fontsize=9)
axes[0].set_ylabel("true price elasticity")
save(fig, "10_robustness_heatmaps")

# 11 monitoring: belief convergence + queue
lg = T("monitoring_daily_log"); lg["date"] = pd.to_datetime(lg["date"])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=False)
for ax, (sname, g) in zip(axes, lg.groupby("scenario", sort=False)):
    for ag, c in (("static", GREY), ("learning", BLUE)):
        h = g[g.agent == ag]; ax.plot(h["date"], h["belief_eps"], color=c, lw=2, label=ag)
    ax.axhline(g["true_eps"].iloc[0], color=RED, ls="--", label="true elasticity")
    ax.set_title(sname, fontsize=10); ax.tick_params(axis="x", labelrotation=30)
axes[0].set_ylabel("agent's elasticity belief"); axes[0].legend(frameon=False, fontsize=8)
save(fig, "11_monitoring_learning")

# 12 tariff schedule shape
sched["hour"] = pd.to_datetime(sched["time"]).dt.hour
a = sched.groupby("hour")["action"].value_counts(normalize=True).unstack().fillna(0) * 100
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharex=True)
axes[0].bar(a.index, a.get("surge", 0), color=RED, label="surge"); axes[0].bar(a.index, a.get("discount", 0), bottom=a.get("surge", 0), color=TEAL, label="discount")
axes[0].set(title="Share of zone-hours repriced, by hour", xlabel="hour", ylabel="%"); axes[0].legend(frameon=False)
mm = sched.groupby("hour")["tariff_inr_per_kwh"].mean(); axes[1].plot(mm.index, mm.values, color=BLUE, lw=2); axes[1].axhline(C.BASELINE_TARIFF_INR, color=GREY, ls="--")
axes[1].set(title="Average agent tariff (Rs/kWh) vs Rs 15 baseline", xlabel="hour")
save(fig, "12_tariff_schedule_by_hour")
print("figures done")
