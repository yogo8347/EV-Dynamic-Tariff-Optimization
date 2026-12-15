"""Command line: ``evtariff train | sample | forecast`` (see README)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import config as C, service as S


def _train(a) -> int:
    from . import data
    C.RAW = Path(a.raw)
    panel = data.build_panel(data.load_raw())
    bundle = S.train_bundle(panel, occ_cap=a.occ_cap if a.occ_cap is not None else C.OCC_CAP)
    S.save_bundle(bundle, a.out)
    print(f"saved {a.out}  (trained {bundle['trained_from']} .. {bundle['trained_until']}, {len(bundle['zones'])} zones, "
          f"elasticity belief {bundle['eps_belief']:.2f})")
    return 0


def _sample(a) -> int:
    df = S.export_sample(a.raw, a.end, a.days)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} rows, {df['zone'].nunique()} zones, {df['time'].min()} .. {df['time'].max()}")
    return 0


def _forecast(a) -> int:
    try:
        bundle = S.load_bundle(a.model)
        hist = S.read_history(a.input)
        out, rep = S.forecast(bundle, hist, now=pd.Timestamp(a.now) if a.now else None, allow_stale=a.allow_stale)
    except (S.InputError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in rep.warnings:
        print(f"warning: {w}", file=sys.stderr)
    num = out.select_dtypes("number").columns
    out.assign(**{c: out[c].round(4) for c in num}).to_csv(a.out, index=False)
    s = out["action"].value_counts().to_dict()
    print(f"wrote {a.out}: {len(out)} zone-hours for {out['time'].min()} .. {out['time'].max()}; actions {s}")
    if a.top:
        top = out.sort_values("congestion_prob", ascending=False).head(a.top)
        print(top[["time", "zone", "util_pred", "congestion_prob", "multiplier", "action"]].round({"util_pred": 3, "congestion_prob": 3, "multiplier": 3}).to_string(index=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evtariff", description="EV charging demand forecast and tariff recommendation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fit a model bundle from the UrbanEV raw files")
    t.add_argument("--raw", default=str(C.RAW)); t.add_argument("--out", default="models/evtariff.joblib")
    t.add_argument("--occ-cap", type=float, default=None); t.set_defaults(fn=_train)
    s = sub.add_parser("sample", help="cut a demo input history out of the UrbanEV raw files")
    s.add_argument("--raw", default=str(C.RAW)); s.add_argument("--end", default="2023-02-20 23:00")
    s.add_argument("--days", type=int, default=21); s.add_argument("--out", default="sample_history.csv")
    s.set_defaults(fn=_sample)
    f = sub.add_parser("forecast", help="24 h forecast and tariff recommendation from recent history")
    f.add_argument("--model", default="models/evtariff.joblib"); f.add_argument("--input", required=True)
    f.add_argument("--out", default="forecast.csv"); f.add_argument("--now", help="current local time, enables the stale-data check")
    f.add_argument("--allow-stale", action="store_true"); f.add_argument("--top", type=int, default=5, help="print the N riskiest zone-hours")
    f.set_defaults(fn=_forecast)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
