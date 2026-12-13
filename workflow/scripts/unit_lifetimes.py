"""Generator lifetimes: evidence-based per EIA technology, cost-table lifetime otherwise.

``repo_data/unit_lifetimes/eia_unit_lifetimes.csv`` holds the lifetimes decided
from EIA-860 survival evidence (computed with ``scripts/eia_unit_survival.py``,
not regenerated automatically; method, data vintage and decision in
``docs/source/data-lifetimes.md``). Existing units whose
EIA ``technology_description`` is in that table take its lifetime; every other
unit keeps the cost-table lifetime of its carrier.
"""

import numpy as np
import pandas as pd


def load_unit_lifetimes(path) -> pd.Series:
    """Lifetime in years indexed by EIA ``technology_description``."""
    table = pd.read_csv(path)
    lifetimes = table.set_index("technology_description")["lifetime_years"].astype(float)
    lifetimes.name = "lifetime"
    return lifetimes


def cost_lifetime(costs: pd.DataFrame, carrier: str, default: float = np.inf) -> float:
    """Cost-table lifetime of ``carrier``, or ``default`` where it is not meaningful.

    A missing carrier or field, NaN, or a value <= 0 returns ``default``.
    ``load_costs`` fills blank cost-table entries with 0, so a carrier without a
    lifetime (``hydro``) arrives as 0.0; a 0-year lifetime would make the unit
    active in no investment period.
    """
    try:
        value = float(costs.at[carrier, "lifetime"])
    except (KeyError, TypeError, ValueError):
        return default
    if np.isnan(value) or value <= 0:
        return default
    return value


def existing_unit_lifetimes(plants: pd.DataFrame, costs: pd.DataFrame, table: pd.Series) -> pd.Series:
    """Per-plant lifetime: ``table[technology_description]`` where present, else ``costs.lifetime`` by carrier.

    The fallback is exactly ``plants.carrier.map(costs.lifetime)``, so a carrier
    absent from the cost table stays NaN.
    """
    by_carrier = plants["carrier"].map(costs["lifetime"]).astype(float)
    if table.empty:
        return by_carrier.rename("lifetime")
    if "technology_description" not in plants.columns:
        raise KeyError("plants lack 'technology_description'; cannot apply the per-technology lifetimes table")
    by_technology = plants["technology_description"].map(table).astype(float)
    return by_technology.where(by_technology.notna(), by_carrier).rename("lifetime")
