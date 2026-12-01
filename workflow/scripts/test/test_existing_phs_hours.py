"""Unit tests for the storage duration of existing pumped hydro in ``add_electricity``."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from add_electricity import DEFAULT_PHS_HOURS, attach_phs_storage, load_existing_phs_hours

pytestmark = pytest.mark.fast

PSH_DIR = Path(__file__).parents[2] / "repo_data" / "psh"
CAP_EXISTING_PSH = PSH_DIR / "cap_existing_psh.csv"
PLANT_COUNTIES = PSH_DIR / "existing_psh_reeds_county.csv"

EFFICIENCY_DISPATCH = 0.894427191


def test_repo_data_gives_every_plant_a_duration():
    hours = load_existing_phs_hours(CAP_EXISTING_PSH, PLANT_COUNTIES)
    assert hours.index.is_unique
    assert hours.notna().all()
    assert hours.between(1, 1000).all()
    # Bath County (VA), Ludington (MI), Helms (CA)
    assert hours.loc[[6167, 1713, 6100]].round(1).tolist() == [10.3, 8.0, 102.0]


def test_plants_in_one_county_share_its_duration():
    hours = load_existing_phs_hours(CAP_EXISTING_PSH, PLANT_COUNTIES)
    # Bad Creek and Jocassee are both in ReEDS county p45073: 103,473 MWh / 2,070 MW
    assert hours.loc[7125] == hours.loc[3262] == pytest.approx(103473.0 / 2070.0)


def test_unknown_county_raises(tmp_path):
    counties = tmp_path / "counties.csv"
    pd.DataFrame({"plant_id_eia": [1], "plant_name_eia": ["X"], "state": ["CA"], "r": ["p99999"]}).to_csv(
        counties,
        index=False,
    )
    with pytest.raises(ValueError, match="p99999"):
        load_existing_phs_hours(CAP_EXISTING_PSH, counties)


def test_attach_uses_plant_hours_and_falls_back_to_default():
    n = pypsa.Network()
    n.add("Bus", ["b0", "b1"])
    plants = pd.DataFrame(
        {
            "prime_mover_code": ["PS", "PS", "HY"],
            "bus_assignment": ["b0", "b1", "b0"],
            "p_nom": [100.0, 50.0, 30.0],
            "build_year": [1980, 1990, 1970],
            "plant_id_eia": [1, 2, 3],
            "plant_name_eia": ["A", "B", "C"],
        },
        index=["A 1", "B 1", "C 1"],
    )
    attach_phs_storage(n, plants, pd.Series({1: 8.0}))

    su = n.storage_units
    assert list(su.index) == ["A 1", "B 1"]
    np.testing.assert_allclose(
        su.max_hours.to_numpy(),
        np.array([8.0, DEFAULT_PHS_HOURS]) / EFFICIENCY_DISPATCH,
    )
    # discharge energy at full state of charge equals the ReEDS energy
    assert su.at["A 1", "p_nom"] * su.at["A 1", "max_hours"] * su.at["A 1", "efficiency_dispatch"] == pytest.approx(
        800.0,
    )
