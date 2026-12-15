import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import cli, config as C, data, demand, service as S  # noqa: E402

HOURS = 24 * 150           # 2022-09-01 .. 2023-01-28: train + validation months
ZONES = [101, 102, 103]


def synthetic_raw():
    t = pd.date_range("2022-09-01", periods=HOURS, freq="h", name="time")
    rng = np.random.default_rng(1)
    daily = 0.5 + 0.4 * np.sin((t.hour.to_numpy() - 6) / 24 * 2 * np.pi)
    piles = np.array([10, 20, 30])
    util = np.clip(daily[:, None] * np.array([0.5, 0.4, 0.6]) + rng.normal(0, 0.03, (HOURS, 3)), 0, 1)
    week = (np.arange(HOURS) // 168)[:, None]
    price = 0.8 + 0.01 * (week % 3) + np.zeros((HOURS, 3))
    wide = {
        "occupancy": pd.DataFrame(np.round(util * piles * 1.3).clip(0, piles), index=t, columns=ZONES),
        "duration": pd.DataFrame(util * piles, index=t, columns=ZONES),
        "volume": pd.DataFrame(util * piles * 7 * rng.uniform(0.9, 1.1, (HOURS, 3)), index=t, columns=ZONES),
        "e_price": pd.DataFrame(price, index=t, columns=ZONES),
        "s_price": pd.DataFrame(price * 0.7, index=t, columns=ZONES),
    }
    zinfo = pd.DataFrame({"piles": piles, "stations": 1, "lon": 114.0, "lat": 22.5, "area": 1.0}, index=ZONES)
    weather = pd.DataFrame({"T": 20 + 5 * np.sin(np.arange(HOURS) / 24), "U": 70.0, "nRAIN": 0.0}, index=t)
    return {"wide": wide, "zones": zinfo, "weather": weather}


@pytest.fixture(scope="module")
def panel():
    return data.build_panel(synthetic_raw())


@pytest.fixture(scope="module")
def bundle(panel):
    demand.LGB_PARAMS.update(n_estimators=40, min_child_samples=20)
    return S.train_bundle(panel, log=lambda *_: None)


@pytest.fixture()
def history(panel):
    last = panel["time"].max()
    h = panel[panel["time"] > last - pd.Timedelta(days=20)]
    return h[["time", "zone", "volume", "duration", "occupancy", "T", "U", "nRAIN"]].copy()


def test_features_never_look_inside_the_forecast_window(panel):
    """Features of every hour before T0+24 must not change when data from T0 onwards is rewritten."""
    zs = demand.zone_stats(panel)
    cut = pd.Timestamp("2022-11-01 12:00")
    a = demand.make_features(panel, 24, zs)
    p2 = panel.copy()
    late = p2["time"] >= cut
    for c in ("volume", "util", "occ_rate", "duration", "occupancy"):
        p2.loc[late, c] = 999.0
    b = demand.make_features(p2, 24, zs)
    lagged = [c for c in a.columns if any(k in c for k in ("_lag", "_sameh7", "_day_mean", "_day_max"))]
    early = a["time"] < cut + pd.Timedelta(hours=24)
    pd.testing.assert_frame_equal(a.loc[early, lagged].reset_index(drop=True), b.loc[b["time"] < cut + pd.Timedelta(hours=24), lagged].reset_index(drop=True))
    assert not a.loc[~early, lagged].reset_index(drop=True).equals(b.loc[b["time"] >= cut + pd.Timedelta(hours=24), lagged].reset_index(drop=True))


def test_forecast_shape_bounds_and_actions(bundle, history):
    out, rep = S.forecast(bundle, history, now=history["time"].max() + pd.Timedelta(minutes=30))
    assert len(out) == 24 * len(ZONES)
    assert out["time"].min() == history["time"].max() + pd.Timedelta(hours=1)
    assert out["util_pred"].between(0, 1).all() and out["congestion_prob"].between(0, 1).all()
    assert out["multiplier"].between(C.BOUNDS.floor, C.BOUNDS.cap).all()
    assert set(out["action"]) <= {"surge", "discount", "hold"}
    assert out["load_kwh_pred"].ge(0).all()
    assert any("SIMULATION" in w for w in rep.warnings)          # the caveat is always printed


def test_stale_history_is_refused_unless_overridden(bundle, history):
    now = history["time"].max() + pd.Timedelta(days=3)
    with pytest.raises(S.InputError, match="stale"):
        S.forecast(bundle, history, now=now)
    out, rep = S.forecast(bundle, history, now=now, allow_stale=True)
    assert len(out) and any("old" in w for w in rep.warnings)


def test_short_history_missing_columns_and_unknown_zones(bundle, history):
    with pytest.raises(S.InputError, match="at least"):
        S.forecast(bundle, history[history["time"] > history["time"].max() - pd.Timedelta(days=5)])
    with pytest.raises(S.InputError, match="missing required"):
        S.read_history(_write(history.drop(columns=["volume"])))
    h = history.copy()
    h.loc[h["zone"] == 103, "zone"] = 999
    out, rep = S.forecast(bundle, h)
    assert set(out["zone"]) == {101, 102}
    assert any("unknown" in w for w in rep.warnings) and any("no input rows" in w for w in rep.warnings)


def test_odd_input_is_flagged_not_silently_used(bundle, history):
    h = history.copy()
    h.loc[(h["zone"] == 101) & (h["time"] > h["time"].max() - pd.Timedelta(hours=24)), "volume"] = 1e6
    h.loc[(h["zone"] == 102) & (h["time"] > h["time"].max() - pd.Timedelta(days=10)), ["volume", "duration", "occupancy"]] = np.nan
    h.iloc[5, h.columns.get_loc("volume")] = -5
    stuck = (h["zone"] == 103) & (h["time"] > h["time"].max() - pd.Timedelta(days=8))
    h.loc[stuck, ["volume", "duration"]] = 0.0
    h.loc[stuck, "occupancy"] = 30.0
    out, rep = S.forecast(bundle, h)
    q = out.groupby("zone")["data_quality"].first()
    assert q[101] == "extreme" and q[102] == "gaps" and q[103] == "stuck_occupancy"
    assert any("negative" in w for w in rep.warnings)


def test_missing_weather_uses_climatology_with_warning(bundle, history):
    out, rep = S.forecast(bundle, history[["time", "zone", "volume", "duration", "occupancy"]])
    assert len(out) == 72 and any("climatology" in w for w in rep.warnings)


def test_out_of_season_forecast_warns(bundle, history):
    h = history.copy()
    h["time"] = h["time"] + pd.Timedelta(days=150)               # July
    out, rep = S.forecast(bundle, h)
    assert any("Sep-Feb" in w for w in rep.warnings)


def _write(df, name="h.csv", tmp=[None]):
    import tempfile
    d = Path(tempfile.mkdtemp())
    p = d / name
    df.to_csv(p, index=False)
    return p


def test_cli_forecast_roundtrip_and_error_exit_code(bundle, history, capsys):
    d = Path(_write(history).parent)
    S.save_bundle(bundle, d / "m.joblib")
    rc = cli.main(["forecast", "--model", str(d / "m.joblib"), "--input", str(d / "h.csv"), "--out", str(d / "f.csv")])
    assert rc == 0
    f = pd.read_csv(d / "f.csv")
    assert len(f) == 72 and {"util_pred", "multiplier", "tariff_inr_per_kwh", "action", "data_quality"} <= set(f.columns)
    rc = cli.main(["forecast", "--model", str(d / "nope.joblib"), "--input", str(d / "h.csv")])
    assert rc == 2 and "error" in capsys.readouterr().err
