"""Monitoring & Learning Agent: a day-by-day feedback loop around the pricing agent.

Each simulated day of the untouched test month:
  1. the Pricing Agent sets next-day multipliers from the demand forecast and its CURRENT elasticity belief;
  2. the day is "played" in the simulator with the TRUE elasticity (unknown to the agent, plus noise);
  3. the Monitoring Agent compares realised kWh with the forecast baseline, measures the response to price,
     and updates the belief with a conjugate Gaussian (Bayesian) update;
  4. waiting-time (queue proxy), response rate and pricing efficiency are logged.

A *static* agent keeps its prior belief forever, so the gap between the two shows what learning buys when the
prior is wrong. All elasticities here are simulation parameters, not measured outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import tariff as T


def _posterior(mu, tau2, x, y, sigma2):
    """Gaussian prior N(mu, tau2) on the elasticity; observations y = eps * x + noise(sigma2)."""
    prec = 1.0 / tau2 + (x @ x) / sigma2
    mean = (mu / tau2 + (x @ y) / sigma2) / prec
    return mean, 1.0 / prec


def run_loop(d: pd.DataFrame, true_eps: float, prior_eps: float, learn: bool = True, tau: float = 0.3,
             hi: float = 0.8, lo: float = 0.3, shift: float = C.DEFAULT_SHIFT_SHARE, noise: float = 0.10,
             seed: int = C.SEED, min_kwh: float = 5.0, min_obs: int = 20,
             explore_share: float = 0.10) -> tuple[pd.DataFrame, np.ndarray]:
    """Run the loop over the days of ``d`` (needs util_pred, rel_util_pred, load_kwh_pred columns)."""
    rng = np.random.default_rng(seed)
    d = d.sort_values(["date", "time", "zone"]).reset_index(drop=True)
    belief, var = prior_eps, tau ** 2
    rows, mult = [], np.ones(len(d))
    for day, idx in d.groupby("date").indices.items():
        g = d.iloc[idx]
        m = T.policy_target(g, eps_belief=min(belief, -0.05), hi=hi, lo=lo)
        # exploration holdout: a random share of zone-hours gets a randomised price nudge (x0.9 / x1.0 / x1.1) instead
        # of the agent's price. Because the choice of which hours to reprice depends on the forecast, learning from
        # those hours directly would be biased; randomised hours give an unbiased read of the price response.
        hold = rng.random(len(g)) < explore_share
        m[hold] = rng.choice([0.9, 1.0, 1.1], size=int(hold.sum()))   # randomised +/-10% price nudges
        base = T.simulate(g, np.ones(len(g)), true_eps, shift)
        sim = T.simulate(g, m, true_eps, shift, base_m=np.ones(len(g)))
        # measurement noise on realised kWh (meters / behaviour), applied to what the agent observes
        obs = sim["kwh"].to_numpy() * np.exp(rng.normal(0, noise, len(g)))
        fc = np.maximum(g["load_kwh_pred"].to_numpy(), 1e-9)
        ok = (fc >= min_kwh) & (obs > 0)
        # regress log(realised / forecast-at-observed-price) on log(new price / observed price)
        lrn = ok & hold
        x_all = np.log(C.BASELINE_TARIFF_INR * m[lrn] / g["price_inr"].to_numpy()[lrn])
        y_all = np.log(obs[lrn] / fc[lrn])
        sigma2 = max(float(np.var(y_all - belief * x_all)), 1e-3)
        if learn and lrn.sum() >= min_obs:
            belief_new, var = _posterior(belief, var, x_all - x_all.mean(), y_all - y_all.mean(), sigma2)
            belief = float(np.clip(belief_new, -2.0, -0.02))
        up, dn = m > 1.001, m < 0.999
        # Customer Response Rate: share of repriced hours (price moved >2% vs the observed price) in which
        # realised kWh moved in the direction demand theory predicts (price up -> kWh below forecast, down -> above).
        xfull = np.log(C.BASELINE_TARIFF_INR * m / g["price_inr"].to_numpy())
        sel = ok & (up | dn) & (np.abs(xfull) > 0.02)
        resp = 100 * float(np.mean(np.sign(np.log(obs[sel] / fc[sel])) == -np.sign(xfull[sel]))) if sel.any() else np.nan
        k = T.kpis(sim, base)
        rows.append({
            "date": day, "belief_eps": belief, "true_eps": true_eps,
            "repriced_zone_hours": int((up | dn).sum()),
            "customer_response_rate_pct": resp,
            "queue_base": base["queue_proxy"].sum(), "queue_policy": sim["queue_proxy"].sum(),
            "revenue_base": base["revenue"].sum(), "revenue_policy": sim["revenue"].sum(),
            "kwh_base": base["kwh"].sum(), "kwh_policy": sim["kwh"].sum(),
            "rev_per_kwh_policy": sim["revenue"].sum() / sim["kwh"].sum(),
            "rev_per_kwh_base": base["revenue"].sum() / base["kwh"].sum(),
            "revenue_gain_pct": k["revenue_gain_pct"], "offpeak_uplift_pct": k["offpeak_uplift_pct"],
        })
        mult[idx] = m
    return pd.DataFrame(rows), mult


def summarise(log: pd.DataFrame) -> dict:
    qb, qp = log["queue_base"].sum(), log["queue_policy"].sum()
    return {
        "waiting_time_reduction_pct": 100 * (qb - qp) / qb if qb > 0 else np.nan,
        "revenue_gain_pct": 100 * (log["revenue_policy"].sum() - log["revenue_base"].sum()) / log["revenue_base"].sum(),
        "kwh_change_pct": 100 * (log["kwh_policy"].sum() - log["kwh_base"].sum()) / log["kwh_base"].sum(),
        "customer_response_rate_pct": float(np.average(log["customer_response_rate_pct"].fillna(0), weights=log["repriced_zone_hours"].clip(lower=1))),
        "pricing_efficiency_inr_per_kwh": log["revenue_policy"].sum() / log["kwh_policy"].sum(),
        "pricing_efficiency_base": log["revenue_base"].sum() / log["kwh_base"].sum(),
        "final_belief_eps": float(log["belief_eps"].iloc[-1]),
    }
