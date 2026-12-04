"""Unit tests for the storage duration of existing pumped hydro in ``add_electricity``."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from add_electricity import DEFAULT_PHS_HOURS, attach_phs_storage

pytestmark = pytest.mark.fast

PSH_DIR = Path(__file__).parents[2] / "repo_data" / "psh"
CAP_EXISTING_PSH = PSH_DIR / "cap_existing_psh.csv"
PLANT_COUNTIES = PSH_DIR / "existing_psh_reeds_county.csv"

EFFICIENCY_DISPATCH = 0.894427191


def _attach(plant_ids: list[int], *files) -> pd.DataFrame:
    """Attach one 100 MW PS unit per EIA plant id and return the discharge hours."""
    n = pypsa.Network()
    n.add("Bus", "b0")
    plants = pd.DataFrame(
        {
            "prime_mover_code": "PS",
            "bus_assignment": "b0",
            "p_nom": 100.0,
            "build_year": 1980,
            "plant_id_eia": plant_ids,
            "plant_name_eia": [f"plant {i}" for i in plant_ids],
        },
        index=[f"{i} 1" for i in plant_ids],
    )
    attach_phs_storage(n, plants, *files)
    su = n.storage_units
    return su.max_hours * su.efficiency_dispatch


def test_repo_data_gives_every_plant_a_duration():
    plant_ids = pd.read_csv(PLANT_COUNTIES).plant_id_eia.tolist()
    hours = _attach(plant_ids, CAP_EXISTING_PSH, PLANT_COUNTIES)
    assert len(hours) == len(plant_ids)
    assert hours.between(1, 1000).all()
    assert (hours != DEFAULT_PHS_HOURS).any()
    # Bath County (VA), Ludington (MI), Helms (CA)
    assert hours.loc[["6167 1", "1713 1", "6100 1"]].round(1).tolist() == [10.3, 8.0, 102.0]


def test_plants_in_one_county_share_its_duration():
    # Bad Creek and Jocassee are both in ReEDS county p45073: 103,473 MWh / 2,070 MW
    hours = _attach([7125, 3262], CAP_EXISTING_PSH, PLANT_COUNTIES)
    np.testing.assert_allclose(hours.to_numpy(), 103473.0 / 2070.0)


def test_plants_without_reeds_data_take_the_default():
    hours = _attach([6167, 999999], CAP_EXISTING_PSH, PLANT_COUNTIES)
    assert hours.loc["999999 1"] == pytest.approx(DEFAULT_PHS_HOURS)
    assert hours.loc["6167 1"] == pytest.approx(29478.6 / 2862.0)
    # without the ReEDS files every plant takes the default
    np.testing.assert_allclose(_attach([6167]).to_numpy(), DEFAULT_PHS_HOURS)
