"""End-to-end reproducible pipeline: python scripts/run_pipeline.py  (about 30-60 min on a laptop, mostly LightGBM).

Stages are cached under data/processed so re-runs are quick:  --force  recomputes the demand forecasts.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import config as C, data, demand, eda, monitor, tariff as T  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(df: pd.DataFrame, name: str, index=False):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=index)


def main(force: bool):
    raw = data.load_raw()
    save(data.validate(raw), "data_quality")
    panel = data.load_panel()
    log(f"panel {panel.shape}")

    # ---- EDA ----------------------------------------------------------------------------------------------
    res = eda.run_eda(panel)
    for k in ("segments", "monthly_gwh", "intraday_profile", "volatility_by_daypart", "zone_utilisation",
              "congestion_hours", "rain_effect", "tou_vs_flat_share"):
        save(res[k], f"eda_{k}")
    log("EDA done")

    # ---- elasticity (association, fitted on train+valid only) ----------------------------------------------
    el = T.estimate_elasticity(panel[panel["period"] != "test"])
    save(el, "elasticity_estimate")
    eps_hat = float(el.iloc[-1]["elasticity"])
    log(f"elasticity estimate {eps_hat:.3f}")

    # ---- demand agent ---------------------------------------------------------------------------------------
    cache = C.PROCESSED / "demand_scored.parquet"
    if cache.exists() and not force:
        scored = pd.read_parquet(cache)
        metrics = pd.read_csv(C.TABLES / "demand_metrics.csv")
        imp = pd.read_csv(C.TABLES / "demand_feature_importance.csv", index_col=0).iloc[:, 0]
    else:
        metrics, scored, imp = demand.run_demand_agent(panel, 24)
        scored.to_parquet(cache)
        save(metrics, "demand_metrics")
        imp.rename("importance").to_csv(C.TABLES / "demand_feature_importance.csv")
    log("demand agent done\n" + metrics.round(4).to_string())

    # ---- pricing agent ---------------------------------------------------------------------------------------
    extra = panel[["time", "zone", "date", "price_inr", "cost_inr"]]
    occ_w = panel.pivot(index="time", columns="zone", values="occ_rate")
    occ_ref = pd.concat([occ_w.shift(168).stack().rename("o168"), occ_w.shift(24).stack().rename("o24")], axis=1).reset_index()
    d = scored.merge(extra, on=["time", "zone"]).merge(occ_ref, on=["time", "zone"], how="left")
    for c in ("o168", "o24"):
        d[c] = d[c].fillna(d.groupby("zone")["occ_rate"].transform("mean"))
    d["occ_ref"] = d[["o168", "o24"]].max(axis=1)      # known >= 24h ahead: yesterday / last week same hour
    d = d.sort_values(["time", "zone"]).reset_index(drop=True)
    pols = {
        "Fixed Rs 15 (baseline)": T.policy_flat(d),
        "Historic time-of-use": T.policy_observed_tou(d),
        "Brief rule on absolute utilisation (80% / 30%)": T.policy_brief_literal(d),
        "Agent: surge only": T.policy_target(d, eps_hat, discount=False),
        "Agent: discount only": T.policy_target(d, eps_hat, surge=False),
        "Agent: surge + discount": T.policy_target(d, eps_hat),
    }
    main_tab = T.compare_policies(d, pols, eps=eps_hat)
    save(main_tab, "policy_comparison")
    log("policy comparison\n" + main_tab.round(2).T.to_string())

    # robustness grid: the agent believes eps_hat but the world has another elasticity / shifting share
    rows = []
    for e in C.ELASTICITY_GRID:
        for s in C.SHIFT_SHARE_GRID:
            r = T.compare_policies(d, {"agent": T.policy_target(d, eps_hat)}, eps=e, shift=s).iloc[0].to_dict()
            rows.append({"true_elasticity": e, "shift_share": s, **r})
    save(pd.DataFrame(rows), "robustness_elasticity_shift")
    # threshold sensitivity (reported as sensitivity only; the headline uses the brief's 80% / 30%)
    sens = T.tune_targets(d, eps_hat)
    gs = []
    for cap in (0.75, 0.6, 0.5, 0.4, 0.3):
        kk = T.compare_policies(d, {"agent": T.policy_target(d, eps_hat, occ_cap=cap)}, eps=eps_hat).iloc[0].to_dict()
        gs.append({"occ_cap": cap, **kk})
    save(pd.DataFrame(gs), "sensitivity_guard")
    save(sens, "sensitivity_thresholds")
    # segment view
    seg = res["panel_segmented"].set_index("zone")["segment"]
    d["segment"] = d["zone"].map(seg)
    m = T.policy_target(d, eps_hat)
    sim = T.simulate(d, m, eps_hat, base_m=np.ones(len(d)))
    base = T.simulate(d, np.ones(len(d)), eps_hat)
    parts = []
    for s, idx in d.groupby("segment").indices.items():
        parts.append({"segment": s, **T.kpis(sim.iloc[idx], base.iloc[idx])})
    save(pd.DataFrame(parts), "policy_by_segment")
    # zone-level ranking (brief asks for rankings)
    z = sim.assign(base_rev=base["revenue"].to_numpy(), base_kwh=base["kwh"].to_numpy(), base_q=base["queue_proxy"].to_numpy()).groupby("zone").agg(
        revenue=("revenue", "sum"), base_rev=("base_rev", "sum"), queue=("queue_proxy", "sum"), base_q=("base_q", "sum"),
        mean_mult=("mult", "mean"))
    z["revenue_gain_pct"] = 100 * (z["revenue"] - z["base_rev"]) / z["base_rev"]
    z["queue_reduction_pct"] = 100 * (z["base_q"] - z["queue"]) / z["base_q"].replace(0, np.nan)
    save(z.sort_values("revenue_gain_pct", ascending=False).reset_index(), "zone_ranking")
    out = d[["time", "zone", "util", "util_pred", "rel_util_pred", "congestion_prob", "load_kwh_actual", "load_kwh_pred"]].copy()
    out["multiplier"], out["tariff_inr_per_kwh"] = m, C.BASELINE_TARIFF_INR * m
    out["action"] = np.select([m > 1.001, m < 0.999], ["surge", "discount"], "hold")
    out.to_parquet(C.PROCESSED / "tariff_schedule_test.parquet")
    save(out.sample(5000, random_state=C.SEED).sort_values(["time", "zone"]), "tariff_schedule_sample")

    # ---- monitoring & learning agent ----------------------------------------------------------------------
    runs, logs = [], []
    for name, prior, true in (("prior too inelastic", -0.2, -0.8), ("prior correct", -0.5, -0.5), ("prior too elastic", -0.9, -0.3)):
        for learn in (False, True):
            lg, _ = monitor.run_loop(d, true_eps=true, prior_eps=prior, learn=learn)
            lg.insert(0, "scenario", name); lg.insert(1, "agent", "learning" if learn else "static")
            logs.append(lg)
            runs.append({"scenario": name, "agent": "learning" if learn else "static", "prior_eps": prior, "true_eps": true, **monitor.summarise(lg)})
    save(pd.concat(logs), "monitoring_daily_log")
    save(pd.DataFrame(runs), "monitoring_summary")
    log("monitoring\n" + pd.DataFrame(runs).round(3).to_string())
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
