"""VOM fallback and the thermal marginal-cost assert of build_powerplants (D7, HF-37 item 2).

Six toy plant rows; no PUDL/ADS input.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from build_powerplants import apply_vom_fallbacks, assert_thermal_marginal_costs, fill_missing_by_group

pytestmark = pytest.mark.fast

CC = "Natural Gas Fired Combined Cycle"


def plants() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "carrier": ["CCGT", "CCGT", "CCGT", "CCGT", "OCGT", "solar"],
            "technology_description": [CC, CC, np.nan, "Other Gases", "Natural Gas Fired Combustion Turbine", "PV"],
            "p_nom": [100.0, 50.0, 80.0, 100.0, 40.0, 10.0],
            "vom": [2.0, np.nan, np.nan, 5.0, np.nan, np.nan],
            "operational_status": ["existing"] * 6,
        },
        index=pd.Index(["A", "B", "C", "D", "E", "F"], name="generator_name"),
    )


def test_fill_missing_by_group_keeps_every_row_and_nan_keys():
    df = plants()
    out = fill_missing_by_group(df, "technology_description", "vom")
    assert list(out.index) == list(df.index)
    assert out["B"] == 2.0  # CC group mean (only A reports)
    assert np.isnan(out["C"])  # NaN group key: row kept, value not filled
    assert out["A"] == 2.0 and out["D"] == 5.0  # reported values untouched


def test_fill_missing_by_group_is_capacity_weighted():
    df = pd.DataFrame({"g": ["x", "x", "x"], "p_nom": [100.0, 300.0, 10.0], "v": [1.0, 3.0, np.nan]})
    assert fill_missing_by_group(df, ["g"], "v").iloc[2] == pytest.approx((100 * 1 + 300 * 3) / 400)


def test_technology_then_carrier_fallback_and_labels():
    out = apply_vom_fallbacks(plants())
    assert len(out) == 6
    assert out.at["B", "vom"] == 2.0
    assert out.at["B", "vom_source"] == "technology"
    # C has no technology: carrier mean over A (2.0, 100), B (2.0, 50), D (5.0, 100)
    assert out.at["C", "vom"] == pytest.approx((2.0 * 100 + 2.0 * 50 + 5.0 * 100) / 250)
    assert out.at["C", "vom_source"] == "carrier"
    # E: only OCGT row, nothing to borrow
    assert np.isnan(out.at["E", "vom"])
    assert out.at["E", "vom_source"] == "missing"
    assert out.loc[["A", "D"], "vom_source"].tolist() == ["reported", "reported"]


def test_non_uc_carriers_are_untouched():
    df = plants()
    df.loc["F", "technology_description"] = CC  # would borrow 2.0 if it were thermal
    out = apply_vom_fallbacks(df)
    assert np.isnan(out.at["F", "vom"])
    assert out.at["F", "vom_source"] == "missing"


def test_existing_vom_source_labels_are_kept():
    df = plants()
    df["vom_source"] = ["reported", "missing", "missing", "tech_decade", "missing", "missing"]
    out = apply_vom_fallbacks(df)
    assert out.at["D", "vom_source"] == "tech_decade"
    assert out.at["B", "vom_source"] == "technology"


def test_assert_thermal_marginal_costs_raises_for_an_existing_row():
    df = plants().reset_index()
    df["marginal_cost"] = [20.0, 21.0, 22.0, 23.0, np.nan, np.nan]
    with pytest.raises(ValueError, match=r"\['E'\]"):
        assert_thermal_marginal_costs(df)


def test_assert_thermal_marginal_costs_ignores_retired_and_non_thermal_rows():
    df = plants().reset_index()
    df["marginal_cost"] = [20.0, 21.0, 22.0, 23.0, np.nan, np.nan]  # F is solar
    df.loc[df.generator_name == "E", "operational_status"] = "retired"
    assert_thermal_marginal_costs(df)


def test_zero_thermal_marginal_cost_is_a_warning(caplog):
    df = plants().reset_index()
    df["marginal_cost"] = [0.0, 21.0, 22.0, 23.0, 30.0, np.nan]
    with caplog.at_level(logging.WARNING):
        assert_thermal_marginal_costs(df)
    assert "marginal_cost == 0" in caplog.text
    assert "A" in caplog.text
