import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import config as C, data, demand  # noqa: E402


def tiny_raw(hours=24 * 3):
    t = pd.date_range("2022-09-01", periods=hours, freq="h", name="time")
    zones = [101, 102]
    rng = np.random.default_rng(0)
    wide = {
        "occupancy": pd.DataFrame(rng.integers(0, 9, (hours, 2)).astype(float), index=t, columns=zones),
        "duration": pd.DataFrame(rng.uniform(0, 8, (hours, 2)), index=t, columns=zones),
        "volume": pd.DataFrame(rng.uniform(0, 160, (hours, 2)), index=t, columns=zones),
        "e_price": pd.DataFrame(np.tile([[0.8, 1.0]], (hours, 1)), index=t, columns=zones),
        "s_price": pd.DataFrame(np.tile([[0.6, 0.5]], (hours, 1)), index=t, columns=zones),
    }
    zinfo = pd.DataFrame({"piles": [10, 20], "stations": [1, 2], "lon": [114.0, 114.1], "lat": [22.5, 22.6], "area": [1.0, 2.0]}, index=zones)
    weather = pd.DataFrame({"T": 25.0, "U": 70.0, "nRAIN": 0.0}, index=t)
    return {"wide": wide, "zones": zinfo, "weather": weather}


def test_panel_features_follow_their_definitions():
    raw = tiny_raw()
    p = data.build_panel(raw)
    assert len(p) == 72 * 2
    assert p["util"].between(0, 1).all() and p["occ_rate"].between(0, 1).all()
    z = p[p["zone"] == 101].iloc[0]
    exp_util = min(raw["wide"]["duration"].loc[z["time"], 101] / 10, 1)
    assert abs(z["util"] - exp_util) < 1e-9
    assert abs(p["price_inr"].mean() - C.BASELINE_TARIFF_INR) < 1e-9          # rescaled to the Rs 15 baseline
    assert (p["queue_proxy"] >= 0).all()
    over = p[p["occ_rate"] > 0.8]
    assert np.allclose(over["queue_proxy"], over["piles"] * (over["occ_rate"] - 0.8))
    assert (p.loc[p["occ_rate"] <= 0.8, "queue_proxy"] == 0).all()


def test_periods_are_chronological():
    p = data.build_panel(tiny_raw())
    assert set(p["period"]) == {"train"}                                        # Sep 1-3 is inside the training months
    assert p["revenue_inr"].ge(0).all()


def test_validate_reports_no_gaps_on_clean_input():
    q = data.validate(tiny_raw())
    assert (q["missing_hours"] == 0).all() and (q["nan_cells"] == 0).all()


def test_holiday_flag_marks_golden_week_only():
    t = pd.Series(pd.to_datetime(["2022-09-20 10:00", "2022-10-03 10:00", "2023-01-23 08:00", "2023-02-10 12:00"]))
    assert demand.holiday_flag(t).tolist() == [0, 1, 1, 0]
