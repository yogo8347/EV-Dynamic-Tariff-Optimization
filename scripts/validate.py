"""Honest re-validation: python scripts/validate.py   (needs data/raw; about 15-30 min, mostly LightGBM)

Writes outputs/tables/validation_*.csv. Pricing settings are chosen on the validation month and the test month
is scored once.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import config as C, data, tariff as T, validate as V  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(df, name):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=False)


def main():
    panel = data.load_panel()
    log(f"panel {panel.shape}")
    tables, va_sc, te_sc, extra = V.demand_validation(panel, 24, log)
    for k, v in tables.items():
        save(v, k)
    log("demand validation done")
    pd.set_option("display.width", 250)
    log("\n" + tables["validation_demand"].round(3).to_string())
    log("\n" + tables["validation_congestion"].round(3).to_string())
    log("\n" + tables["validation_learning_curve"].round(3).to_string())

    # ---- pricing: elasticity belief and cap chosen WITHOUT the test month ------------------------------------
    el_tr = T.estimate_elasticity(panel[panel["period"] == "train"])
    eps_valid = float(el_tr.iloc[-1]["elasticity"])
    d_va = V.pricing_frame(va_sc, panel)
    cap, cap_tab = V.choose_cap_on_validation(d_va, eps_valid)
    cap_tab.insert(0, "elasticity_belief_train_only", eps_valid)
    save(cap_tab, "validation_cap_choice")
    log(f"elasticity (train only) {eps_valid:.3f}; cap chosen on validation: {cap}\n{cap_tab.round(2).to_string()}")

    el = T.estimate_elasticity(panel[panel["period"] != "test"])
    eps_hat = float(el.iloc[-1]["elasticity"])
    d_te = V.pricing_frame(te_sc, panel)
    out = []
    for name, kw in (("surge + discount (cap from validation)", dict(occ_cap=cap)),
                     ("surge + discount (cap 0.40 as first published)", dict(occ_cap=0.40)),
                     ("surge only", dict(discount=False))):
        m = T.policy_target(d_te, eps_hat, **kw)
        r = V.pricing_with_ci(d_te, m, eps_hat)
        r.update(V.placebo(d_te, m, eps_hat))
        out.append({"policy": name, "eps_true": eps_hat, **r})
    # sweep the TRUE elasticity while the agent still believes eps_hat (the assumption does the work)
    m = T.policy_target(d_te, eps_hat, occ_cap=cap)
    for e in (-0.1, -0.3, -0.5, eps_hat, -0.8, -1.04, -1.5):
        r = V.pricing_with_ci(d_te, m, e)
        out.append({"policy": f"surge + discount, true elasticity {e:.2f}", "eps_true": e, **r})
    save(pd.DataFrame(out), "validation_pricing")
    log("\n" + pd.DataFrame(out).round(2).T.to_string())
    save(pd.DataFrame([{"cap_chosen_on_validation": cap, "eps_belief_test": eps_hat, "eps_belief_valid": eps_valid}]),
         "validation_settings")
    log("done")


if __name__ == "__main__":
    main()
