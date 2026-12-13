"""Tariff Pricing Agent and the demand-response simulator it is evaluated in.

IMPORTANT - what is and is not evidence
---------------------------------------
UrbanEV is observational: nobody ran a price experiment. Price changes are therefore evaluated in a
*simulator* in which demand responds to price with a constant elasticity ``eps``:

    kWh_new = kWh_observed * (price_new / price_observed) ** eps

``eps`` is estimated from the data with fixed effects (an association, not a causal estimate) and
every headline number is re-computed over a grid of elasticities and demand-shifting shares.
Results are model-based projections, not measured outcomes of a live pricing pilot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

BASE = C.BASELINE_TARIFF_INR


# --------------------------------------------------------------------------------------------- estimation
def _within(df: pd.DataFrame, cols: list[str], groups: list[str], iters: int = 30) -> pd.DataFrame:
    X = df[cols].copy()
    for _ in range(iters):
        for g in groups:
            X = X - X.groupby(df[g]).transform("mean")
    return X


def estimate_elasticity(panel: pd.DataFrame) -> pd.DataFrame:
    """Log-log fixed-effects association between price and charging volume.

    ln(kWh) = b * ln(price) + zone x hour-of-day effects + date effects + e
    Identified only from within-zone-hour price changes over time (tariff schedule revisions), whose
    standard deviation is small (about 1.6%), so the estimate is imprecise. Standard errors are clustered by zone.
    """
    p = panel[panel["volume"] > 0].copy()
    p["ly"], p["lp"] = np.log(p["volume"]), np.log(p["price_inr"])
    p["zh"] = p["zone"] * 100 + p["hour"]
    rows = []
    for label, groups in (("zone + hour effects", ["zone", "hour"]),
                          ("zone x hour + date effects (preferred)", ["zh", "date"])):
        W = _within(p, ["ly", "lp"], groups)
        b = float((W.lp * W.ly).sum() / (W.lp ** 2).sum())
        res = W.ly - b * W.lp
        score = (W.lp * res).groupby(p["zone"]).sum()
        se = float(np.sqrt((score ** 2).sum()) / (W.lp ** 2).sum())
        rows.append({"specification": label, "elasticity": b, "std_error": se,
                     "ci95_low": b - 1.96 * se, "ci95_high": b + 1.96 * se,
                     "residual_price_sd": float(W.lp.std()), "n_obs": len(p)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- policies
def clip_m(m):
    return np.clip(m, C.BOUNDS.floor, C.BOUNDS.cap)


def policy_flat(d: pd.DataFrame, **_) -> np.ndarray:
    return np.ones(len(d))


def policy_observed_tou(d: pd.DataFrame, **_) -> np.ndarray:
    """Historic time-of-use schedule (rescaled so its mean is the Rs 15 baseline)."""
    return d["price_inr"].to_numpy() / BASE


def policy_brief_literal(d: pd.DataFrame, s_max=0.30, d_max=0.20, **_) -> np.ndarray:
    """Case-brief rule on ABSOLUTE predicted utilisation: surge above 80%, discount below 30%."""
    u = d["util_pred"].to_numpy()
    up = np.clip((u - C.SURGE_THRESHOLD) / (1 - C.SURGE_THRESHOLD), 0, 1)
    down = np.clip((C.DISCOUNT_THRESHOLD - u) / C.DISCOUNT_THRESHOLD, 0, 1)
    return clip_m(1 + s_max * up - d_max * down)


def policy_target(d: pd.DataFrame, eps_belief=C.DEFAULT_ELASTICITY, hi=0.8, lo=0.3,
                  surge=True, discount=True, occ_cap=C.OCC_CAP, **_) -> np.ndarray:
    """Price-to-target rule on zone-RELATIVE predicted utilisation r = util / zone ceiling (p95 of train).

    If r > hi the agent raises the price just enough (under its elasticity belief) for demand to fall to
    ``hi``; if r < lo it discounts just enough to lift demand to ``lo``. m = (target / r) ** (1 / eps).
    Congestion guard: utilisation counts charging hours, occupancy counts busy piles, and the two differ, so a
    discount is limited so that last-week same-hour occupancy (``occ_ref``, known in advance) stays below
    ``occ_cap`` after the demand response, and is withheld entirely where it is already above it.
    """
    r = np.maximum(d["rel_util_pred"].to_numpy(), 1e-3)
    m = np.ones(len(d))
    if surge:
        hot = r > hi
        m[hot] = (hi / r[hot]) ** (1.0 / eps_belief)
    if discount:
        cold = r < lo
        md = (lo / r[cold]) ** (1.0 / eps_belief)
        if "occ_ref" in d:
            occ = np.maximum(d["occ_ref"].to_numpy()[cold], 1e-3)
            lower = np.where(occ >= occ_cap, 1.0, (occ_cap / occ) ** (1.0 / eps_belief))
            md = np.maximum(md, lower)
        m[cold] = md
    return clip_m(m)


# --------------------------------------------------------------------------------------------- simulator
def simulate(d: pd.DataFrame, m: np.ndarray, eps: float = C.DEFAULT_ELASTICITY,
             shift: float = C.DEFAULT_SHIFT_SHARE, base_m: np.ndarray | None = None) -> pd.DataFrame:
    """Apply tariff multipliers ``m`` (x Rs 15) to the observed hours and return outcomes per zone-hour."""
    out = d[["time", "zone", "date", "hour", "piles", "price_inr", "cost_inr"]].copy()
    v0 = d["volume"].to_numpy(dtype=float)
    u0 = d["util"].to_numpy(dtype=float)
    o0 = d["occ_rate"].to_numpy(dtype=float)
    P = BASE * np.asarray(m, dtype=float)
    f = (P / d["price_inr"].to_numpy()) ** eps
    v1 = v0 * f
    # the same simulator is used for the baseline (flat Rs 15) so comparisons are like for like
    if base_m is not None:
        vb = v0 * ((BASE * base_m) / d["price_inr"].to_numpy()) ** eps
        displaced = np.clip(vb - v1, 0, None) * (np.asarray(m) > np.asarray(base_m))
        tmp = pd.DataFrame({"zone": d["zone"].to_numpy(), "date": d["date"].to_numpy(), "disp": displaced,
                            "w": np.clip(np.asarray(base_m) - np.asarray(m), 0, None) * vb})
        tot_disp = tmp.groupby(["zone", "date"])["disp"].transform("sum").to_numpy()
        tot_w = tmp.groupby(["zone", "date"])["w"].transform("sum").to_numpy()
        add = np.where(tot_w > 0, shift * tot_disp * tmp["w"].to_numpy() / np.where(tot_w > 0, tot_w, 1), 0.0)
        v1 = v1 + add
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(v0 > 0, v1 / v0, 0.0)
    ratio = np.minimum(ratio, np.where(u0 > 0, 1.0 / np.maximum(u0, 1e-9), 1.0))   # util cannot exceed 100%
    v1 = v0 * ratio
    out["mult"] = np.asarray(m)
    out["price_new"] = P
    out["kwh"] = v1
    out["kwh_obs"] = v0
    out["util"] = np.clip(u0 * ratio, 0, 1)
    out["util_obs"] = u0
    out["occ"] = np.clip(o0 * ratio, 0, 1)
    out["queue_proxy"] = d["piles"].to_numpy() * np.clip(out["occ"] - 0.80, 0, None)
    out["revenue"] = v1 * P
    out["margin"] = v1 * (P - d["cost_inr"].to_numpy())
    return out


def kpis(sim: pd.DataFrame, base: pd.DataFrame, low_util_mask: np.ndarray | None = None) -> dict:
    """The brief's pricing metrics for a simulated policy against a simulated baseline."""
    rev, rev0 = sim["revenue"].sum(), base["revenue"].sum()
    low = (base["util"] < C.DISCOUNT_THRESHOLD).to_numpy() if low_util_mask is None else low_util_mask
    q0, q1 = base["queue_proxy"].sum(), sim["queue_proxy"].sum()
    return {
        "revenue_gain_pct": 100 * (rev - rev0) / rev0,
        "margin_gain_pct": 100 * (sim["margin"].sum() - base["margin"].sum()) / base["margin"].sum(),
        "kwh_change_pct": 100 * (sim["kwh"].sum() - base["kwh"].sum()) / base["kwh"].sum(),
        "mean_util_base_pct": 100 * base["util"].mean(),
        "mean_util_policy_pct": 100 * sim["util"].mean(),
        "p95_util_base_pct": 100 * base["util"].quantile(0.95),
        "p95_util_policy_pct": 100 * sim["util"].quantile(0.95),
        "offpeak_uplift_pct": 100 * (sim["kwh"].to_numpy()[low].sum() / max(base["kwh"].to_numpy()[low].sum(), 1e-9) - 1),
        "queue_proxy_reduction_pct": 100 * (q0 - q1) / q0 if q0 > 0 else np.nan,
        "peak_queue_hours_reduction_pct": 100 * (((base["occ"] >= .8).sum() - (sim["occ"] >= .8).sum()) / max((base["occ"] >= .8).sum(), 1)),
        "pricing_efficiency_inr_per_kwh": sim["revenue"].sum() / sim["kwh"].sum(),
        "share_hours_surged_pct": 100 * (sim["mult"] > 1.001).mean(),
        "share_hours_discounted_pct": 100 * (sim["mult"] < 0.999).mean(),
    }


def compare_policies(d: pd.DataFrame, policies: dict, eps=C.DEFAULT_ELASTICITY, shift=C.DEFAULT_SHIFT_SHARE) -> pd.DataFrame:
    base_m = np.ones(len(d))
    base = simulate(d, base_m, eps, shift)
    rows = []
    for name, m in policies.items():
        sim = simulate(d, m, eps, shift, base_m=base_m)
        rows.append({"policy": name, **kpis(sim, base)})
    return pd.DataFrame(rows)


def tune_targets(d: pd.DataFrame, eps_belief, grid_hi=(0.6, 0.7, 0.8, 0.9), grid_lo=(0.2, 0.3, 0.4, 0.5),
                 max_kwh_loss_pct=3.0, eps_sim=None, shift=C.DEFAULT_SHIFT_SHARE) -> pd.DataFrame:
    """Validation-month search for (hi, lo) targets: maximise revenue subject to no loss of delivered kWh
    beyond ``max_kwh_loss_pct`` and a non-increasing congestion queue."""
    eps_sim = eps_belief if eps_sim is None else eps_sim
    base_m = np.ones(len(d))
    base = simulate(d, base_m, eps_sim, shift)
    rows = []
    for hi in grid_hi:
        for lo in grid_lo:
            m = policy_target(d, eps_belief, hi=hi, lo=lo)
            k = kpis(simulate(d, m, eps_sim, shift, base_m=base_m), base)
            ok = (k["kwh_change_pct"] >= -max_kwh_loss_pct) and (k["queue_proxy_reduction_pct"] >= 0)
            rows.append({"hi": hi, "lo": lo, "feasible": ok, **k})
    return pd.DataFrame(rows).sort_values(["feasible", "revenue_gain_pct"], ascending=False)
