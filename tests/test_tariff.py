import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import config as C, monitor, tariff as T  # noqa: E402


def toy(n=48 * 20, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2023-02-01", periods=n, freq="h")
    rel = np.clip(0.5 + 0.45 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, .05, n), 0.02, 1.2)
    d = pd.DataFrame({"time": t, "zone": 1, "date": t.normalize(), "hour": t.hour, "piles": 40.0,
                      "price_inr": 15.0, "cost_inr": 8.5})
    d["util"] = np.clip(rel * 0.5, 0, 1)
    d["occ_rate"] = np.clip(rel * 0.8, 0, 1)
    d["volume"] = 40 * d["util"] * 20
    d["util_pred"], d["rel_util_pred"] = d["util"], rel
    d["load_kwh_pred"] = d["volume"]
    return d


def test_multiplier_bounds_and_direction():
    d = toy()
    m = T.policy_target(d, eps_belief=-0.5)
    assert m.min() >= C.BOUNDS.floor - 1e-9 and m.max() <= C.BOUNDS.cap + 1e-9
    assert (m[d.rel_util_pred > 0.8] >= 1).all() and (m[d.rel_util_pred < 0.3] <= 1).all()
    assert np.allclose(m[(d.rel_util_pred >= 0.3) & (d.rel_util_pred <= 0.8)], 1)


def test_flat_policy_has_zero_gain():
    d = toy()
    base = T.simulate(d, np.ones(len(d)), -0.5)
    k = T.kpis(T.simulate(d, np.ones(len(d)), -0.5, base_m=np.ones(len(d))), base)
    assert abs(k["revenue_gain_pct"]) < 1e-9 and abs(k["kwh_change_pct"]) < 1e-9


def test_surge_lowers_congestion_and_utilisation_never_exceeds_one():
    d = toy()
    m = T.policy_target(d, -0.5)
    base = T.simulate(d, np.ones(len(d)), -0.5)
    sim = T.simulate(d, m, -0.5, base_m=np.ones(len(d)))
    assert sim["queue_proxy"].sum() <= base["queue_proxy"].sum() + 1e-9
    assert sim["util"].max() <= 1.0 and sim["util"].min() >= 0.0


def test_shifted_demand_never_exceeds_displaced_demand():
    d = toy()
    m = T.policy_target(d, -0.5)
    s0 = T.simulate(d, m, -0.5, shift=0.0, base_m=np.ones(len(d)))["kwh"].sum()
    s1 = T.simulate(d, m, -0.5, shift=1.0, base_m=np.ones(len(d)))["kwh"].sum()
    base = T.simulate(d, np.ones(len(d)), -0.5)["kwh"].sum()
    assert s0 <= s1 + 1e-9 and s1 <= base * 1.5


def test_learning_agent_moves_belief_towards_truth():
    d = toy()
    log, _ = monitor.run_loop(d, true_eps=-0.9, prior_eps=-0.2, learn=True, noise=0.02, min_obs=5, explore_share=0.5)
    assert log["belief_eps"].iloc[-1] < -0.2        # moved towards the more elastic truth
    static, _ = monitor.run_loop(d, true_eps=-0.9, prior_eps=-0.2, learn=False)
    assert (static["belief_eps"] == -0.2).all()
