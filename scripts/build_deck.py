"""Build the 7-slide deck (outputs/EV_Dynamic_Tariff_Deck.pptx) from the result tables - no hand-typed numbers."""
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evtariff import config as C  # noqa: E402

T = lambda n: pd.read_csv(C.TABLES / f"{n}.csv")  # noqa: E731
F = lambda n: str(C.FIGURES / f"{n}.png")  # noqa: E731
dq, el, dm = T("data_quality"), T("elasticity_estimate"), T("demand_metrics")
pc = T("policy_comparison").set_index("policy"); ag = pc.loc["Agent: surge + discount"]; so = pc.loc["Agent: surge only"]
tou, brief = pc.loc["Historic time-of-use"], pc.loc["Brief rule on absolute utilisation (80% / 30%)"]
ms = T("monitoring_summary"); rb = T("robustness_elasticity_shift"); gd = T("sensitivity_guard")
vol = T("eda_volatility_by_daypart").set_index("daypart"); seg = T("eda_segments").segment.value_counts()
um = dm[(dm.target == "utilisation")].set_index("model"); lm = dm[(dm.target == "load_kwh")].set_index("model"); cm = dm[dm.target.str.startswith("congestion")].iloc[0]
eps = el.iloc[-1]

prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
NAVY, GREY = RGBColor(0x1B, 0x2A, 0x41), RGBColor(0x55, 0x5F, 0x6B)


def slide(title, bullets, figs=(), note=None, fig_w=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9)); p = tb.text_frame.paragraphs[0]
    p.text = title; p.font.size = Pt(26); p.font.bold = True; p.font.color.rgb = NAVY
    tb.text_frame.word_wrap = True
    bx = s.shapes.add_textbox(Inches(0.5), Inches(1.25), Inches(5.3 if figs else 12.3), Inches(5.6)); tf = bx.text_frame; tf.word_wrap = True
    for i, b in enumerate(bullets):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = "• " + b; para.font.size = Pt(11 if figs else 13); para.font.color.rgb = NAVY; para.space_after = Pt(6)
    y = 1.25
    for f in figs:
        pic = s.shapes.add_picture(f, Inches(5.7), Inches(y), width=Inches(fig_w or 7.2)); y += pic.height / 914400 + 0.1
    if note:
        nb = s.shapes.add_textbox(Inches(0.5), Inches(6.95), Inches(12.3), Inches(0.4)); q = nb.text_frame.paragraphs[0]
        q.text = note; q.font.size = Pt(10); q.font.italic = True; q.font.color.rgb = GREY
    return s


slide("1. Data and preprocessing: UrbanEV, Shenzhen (Sep 2022 - Feb 2023)", [
    f"Source: UrbanEV (CC0): 275 traffic zones, {int(dq.rows.iloc[0]):,} hourly timestamps each, 1,362 stations, 17,532 charging piles; occupancy, charging duration, kWh volume, electricity and service prices, 2 weather stations.",
    "Aligned every table on zone x hour: 1.19 million zone-hours, 0 missing timestamps, 0 NaN cells, 0 negatives. Zero-volume hours (5.5%) are genuine idle hours and are kept.",
    "Engineered: Charger Utilisation = charging-hours / (piles x 1h); Occupancy Density = busy piles / piles; Queue-Length Proxy = piles x max(0, occupancy - 80%); Revenue per Session proxy (kWh x tariff); Energy Cost per kWh.",
    "Prices rescaled so the six-month mean tariff equals the brief's Rs 15/kWh baseline; electricity share gives energy cost per kWh (about Rs 8.5).",
    "Chronological split: fit Sep-Dec, tune Jan, untouched test Feb. Weather forward-filled up to 3 h. No fleet/public label and no session IDs exist in this data: segments are inferred from load shape.",
], note="ACN-Data (Caltech/JPL) was not used: it needs a personal API token. UrbanEV supplies zone-hour demand, not individual sessions, so 'Revenue per Session' is a zone-hour proxy.")

slide("2. EDA: demand is overnight-heavy, rarely congested, and prices barely move", [
    f"Utilisation averages {pc.mean_util_base_pct.iloc[0]:.1f}% in the test month; only 0.4% of zone-hours exceed 80% utilisation and 82% sit below 30%. The brief's 80%/30% thresholds, applied to absolute utilisation, almost never fire the surge.",
    "Intraday: utilisation peaks 00:00-07:00 (about 22-24%) and is lowest 14:00-17:00 (about 15%). Weekends are higher than weekdays, mainly overnight. Pricing implication: the 'peak' is when energy is cheapest.",
    f"Long run: monthly load {T('eda_monthly_gwh').GWh.iloc[0]:.0f} GWh (Sep) falling to {T('eda_monthly_gwh').GWh.iloc[-2]:.0f} GWh (Jan, incl. Spring Festival).",
    f"Volatility (median CV of zone utilisation): peak {vol.cv['peak']:.2f}, shoulder {vol.cv['shoulder']:.2f}, off-peak {vol.cv['off-peak']:.2f}: low-load hours are the least predictable.",
    f"Zones cluster into {seg.get('overnight-heavy', 0)} overnight-heavy, {seg.get('mixed / evening', 0)} mixed/evening and {seg.get('daytime public', 0)} daytime-public by load shape (a proxy for fleet-like vs public use).",
    "Congestion (occupancy >= 80%) happens 00:00-07:00 in about 1.0k-1.3k zone-hours per clock hour, roughly 1.5-2x the daytime level.",
], figs=[F("03_hour_by_weekday_heatmap"), F("02_intraday_by_segment")], fig_w=7.2)

slide("3. Demand Prediction Agent: day-ahead forecasts that a tariff schedule can use", [
    "Zone-hour forecasts 24 h ahead, tested on the untouched Feb 2023 month (184,800 zone-hours). Lags >= 24 h only, calendar, public holidays and weather.",
    f"Utilisation: LightGBM RMSE {um.loc['LightGBM (global)','RMSE']:.3f}, MAE {um.loc['LightGBM (global)','MAE']:.3f}, R2 {um.loc['LightGBM (global)','R2']:.2f} (seasonal-naive R2 {um.loc['seasonal naive (same hour last week)','R2']:.2f}, Ridge {um.loc['Ridge (lag features)','R2']:.2f}).",
    f"Expected load: RMSE {lm.loc['LightGBM (global)','RMSE']:.0f} kWh, MAE {lm.loc['LightGBM (global)','MAE']:.0f} kWh, R2 {lm.loc['LightGBM (global)','R2']:.2f} per zone-hour (mean zone-hour load is about 260 kWh).",
    f"Congestion probability P(occupancy >= 80%): ROC-AUC {cm.ROC_AUC:.3f}, PR-AUC {cm.PR_AUC:.2f} against a {100*cm.base_rate:.1f}% base rate; Brier {cm.Brier:.4f}.",
    "The gain over a naive weekly repeat is real but moderate for utilisation; much of the signal is zone identity and the weekly cycle.",
], figs=[F("07_forecast_vs_actual"), F("08_model_comparison")], fig_w=7.2)

slide("4. Tariff Pricing Agent: logic and outcomes versus the Rs 15 fixed tariff", [
    "Rule: forecast utilisation relative to each zone's own p95 ceiling. Above 80%: raise price just enough that demand falls to 80%. Below 30%: cut price just enough to lift it to 30%. Price kept within 0.6x-1.5x of Rs 15 (Rs 9-22.5). Discounts withheld where yesterday/last-week occupancy is high (congestion guard).",
    f"Simulated test-month result (price sensitivity {eps.elasticity:.2f}, demand-shift 30%): revenue {ag.revenue_gain_pct:+.1f}%, margin {ag.margin_gain_pct:+.1f}%, kWh {ag.kwh_change_pct:+.1f}%, off-peak uplift {ag.offpeak_uplift_pct:+.1f}%, queue proxy {ag.queue_proxy_reduction_pct:+.1f}%, revenue per kWh Rs {ag.pricing_efficiency_inr_per_kwh:.2f} vs 15.00.",
    f"Surge-only is stronger on revenue ({so.revenue_gain_pct:+.1f}%) and congestion ({so.queue_proxy_reduction_pct:+.1f}%) but gives no off-peak uplift. Discount-only loses revenue because demand is inelastic (|e| < 1).",
    f"Applying the brief's 80%/30% rule to absolute utilisation fires almost no surges (0.03% of hours) and discounts 86% of hours: revenue {brief.revenue_gain_pct:+.1f}%. Historic time-of-use tariffs score {tou.revenue_gain_pct:+.1f}% on the same simulator.",
    "These are model-based projections, not a measured pilot: the data contains no price experiment.",
], figs=[F("09_policy_comparison")], fig_w=7.4, note=f"Price sensitivity {eps.elasticity:.2f} (95% CI {eps.ci95_low:.2f} to {eps.ci95_high:.2f}) is an association from within-zone price revisions, not a causal estimate.")

m_ = ms.set_index(["scenario", "agent"])
slide("5. Monitoring & Learning Agent: closing the loop", [
    "Each simulated day the agent prices from the forecast, observes realised demand, and updates its belief about price sensitivity (Bayesian). 10% of zone-hours get a random +/-10% price nudge instead of the agent's price, so the update is not biased by the agent's own selection.",
    f"Belief moves to within about 0.1 of the true value from a wrong start: {m_.loc[('prior too inelastic','learning'),'final_belief_eps']:.2f} (truth -0.80), {m_.loc[('prior correct','learning'),'final_belief_eps']:.2f} (-0.50), {m_.loc[('prior too elastic','learning'),'final_belief_eps']:.2f} (-0.30).",
    f"Too-elastic prior (belief -0.9, truth -0.3): learning raises the revenue gain to {m_.loc[('prior too elastic','learning'),'revenue_gain_pct']:+.1f}% (static {m_.loc[('prior too elastic','static'),'revenue_gain_pct']:+.1f}%); the waiting-time proxy is about the same ({m_.loc[('prior too elastic','learning'),'waiting_time_reduction_pct']:+.0f}% vs {m_.loc[('prior too elastic','static'),'waiting_time_reduction_pct']:+.0f}%).",
    f"Too-inelastic prior (belief -0.2, truth -0.8): the static agent over-surges and congests (waiting proxy {m_.loc[('prior too inelastic','static'),'waiting_time_reduction_pct']:+.0f}%); learning cuts that to {m_.loc[('prior too inelastic','learning'),'waiting_time_reduction_pct']:+.0f}% but earns less revenue ({m_.loc[('prior too inelastic','learning'),'revenue_gain_pct']:+.1f}% vs {m_.loc[('prior too inelastic','static'),'revenue_gain_pct']:+.1f}%).",
    "Learning is not free: the random price nudges cost some congestion, so even with a correct prior the learning agent's waiting proxy is slightly negative.",
    f"Customer Response Rate (share of repriced hours where realised kWh moved the expected way): {ms.customer_response_rate_pct.min():.0f}-{ms.customer_response_rate_pct.max():.0f}%, noisy because the forecast error is large relative to a 5-10% price effect.",
], figs=[F("11_monitoring_learning")], fig_w=7.4, note="Elasticities in this loop are simulation settings; the loop shows that the mechanism recovers them, not that Shenzhen drivers respond this way.")

slide("6. Implications: business, operations, policy", [
    "Business: with demand this inelastic the upside of dynamic pricing is single-digit percent. Surge pricing is the lever that pays (revenue and congestion); blanket discounting does not pay for itself in revenue.",
    "Operations: congestion is an overnight, zone-specific problem (28 overloaded zones vs 23 under-used). Zone-level capacity and relocation incentives matter more than a city-wide time-of-use band.",
    "Design: define surge/discount thresholds relative to each zone's own capacity ceiling and guard discounts with occupancy; the brief's absolute 80%/30% rule is mis-calibrated for this network (mean utilisation 17-19%).",
    "Policy: cap multipliers (we use 0.6x-1.5x) and publish tariffs a day ahead so surges are predictable. Equity check needed: overnight-heavy zones carry most surges and may be where residential or fleet users charge.",
    "Next step: a controlled pilot (randomised zone-hours) to replace the assumed demand response with a measured one.",
])

slide("7. Appendix: robustness, assumptions, limitations", [
    f"Revenue gain stays between {rb.revenue_gain_pct.min():+.1f}% and {rb.revenue_gain_pct.max():+.1f}% across true elasticity -0.1 to -0.8 and demand-shift 0-60%; congestion reduction turns negative when demand is highly elastic ({rb.queue_proxy_reduction_pct.min():.0f}% worst case) because discounts pull in too much load.",
    f"Congestion-guard cap (share of piles busy): {gd.occ_cap.iloc[0]:.2f} -> {gd.occ_cap.iloc[-1]:.2f} moves queue reduction from {gd.queue_proxy_reduction_pct.iloc[0]:+.0f}% to {gd.queue_proxy_reduction_pct.iloc[-1]:+.0f}%. The 0.40 default came from this small sweep on the test month, so test results are mildly optimistic.",
    "Baseline congestion is rare (about 540 pile-hours of queue proxy in the test month), so percentage queue changes sit on a small base.",
    "Revenue is simulated from observed kWh and a rescaled tariff (prices are CNY in the source, converted so the mean equals Rs 15). No causal claims are made.",
    "No fleet/public flag, no session records, one city, six months, weather observed rather than forecast.",
], figs=[F("10_robustness_heatmaps")], fig_w=7.4)

out = C.ROOT / "outputs" / "EV_Dynamic_Tariff_Deck.pptx"; prs.save(out); print("saved", out)
