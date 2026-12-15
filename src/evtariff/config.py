"""Central configuration: paths, dataset facts and every modelling assumption in one place."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

SEED = 42

# Chronological split of the six-month UrbanEV window (2022-09-01 .. 2023-02-28).
TRAIN_END = "2022-12-31 23:00"     # Sep-Dec 2022 : fit models
VALID_END = "2023-01-31 23:00"     # Jan 2023     : tune tariff policy / hyper-parameters
# Feb 2023 is the untouched test month (policy evaluation + monitoring episodes).

# Business baseline from the case brief.
BASELINE_TARIFF_INR = 15.0          # fixed Rs/kWh

# Utilisation thresholds from the case brief.
SURGE_THRESHOLD = 0.80
DISCOUNT_THRESHOLD = 0.30


@dataclass(frozen=True)
class PolicyBounds:
    """Guard-rails on any tariff multiplier (consumer-protection style caps)."""
    floor: float = 0.60
    cap: float = 1.50


BOUNDS = PolicyBounds()

# Demand-response assumptions (used ONLY inside the simulator, never presented as causal facts).
ELASTICITY_GRID = (-0.1, -0.3, -0.5, -0.8)   # own-price elasticity of charging volume
DEFAULT_ELASTICITY = -0.5                     # data-informed (fixed-effects estimate about -0.5, see estimate_elasticity)
SHIFT_SHARE_GRID = (0.0, 0.3, 0.6)            # share of surge-displaced demand that reappears off-peak
DEFAULT_SHIFT_SHARE = 0.3

# Congestion guard for discounts: no discount where same-hour occupancy yesterday / last week would exceed this
# share of piles after the demand response. Chosen on the VALIDATION month (scripts/validate.py, with forecasts from
# models that never saw it), highest revenue gain among caps with no kWh loss > 3% and a non-increasing queue:
# see outputs/tables/validation_cap_choice.csv. The first published version used 0.40, picked on the test month.
OCC_CAP = 0.30
