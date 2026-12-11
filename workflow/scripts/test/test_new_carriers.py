"""Unit tests for picking the carriers ``add_extra_components`` offers at every bus.

A renewable carrier with no resource site in the footprint (e.g. ``offwind_floating``
in an inland run) is skipped by ``attach_wind_and_solar``. It must not then be added at
every bus with ``p_max_pu = 1`` as if it were a new conventional technology (#974).

Only thermal carriers get a candidate at every bus (``thermal_candidate_carriers``,
one generic candidate per bus, existing plants or not); an extendable site-bound
carrier without a generator in the network gets nothing, with a warning
(``carriers_without_sites``).
"""

import logging
import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from add_extra_components import carriers_without_sites, thermal_candidate_carriers

pytestmark = pytest.mark.fast

RENEWABLE_CARRIERS = ["onwind", "solar", "offwind", "offwind_floating", "hydro"]


def test_renewable_without_sites_is_not_offered(caplog):
    extendable = ["solar", "onwind", "offwind_floating", "CCGT", "nuclear"]
    present = {"solar", "onwind", "CCGT", "nuclear"}

    with caplog.at_level(logging.WARNING, logger="add_extra_components"):
        missing = carriers_without_sites(extendable, present, RENEWABLE_CARRIERS)
    offered = thermal_candidate_carriers(extendable, RENEWABLE_CARRIERS)

    # every thermal carrier gets one generic candidate per bus, whether or not it has plants
    assert offered == ["CCGT", "nuclear"]
    assert "offwind_floating" not in offered
    assert missing == ["offwind_floating"]
    assert "offwind_floating" in caplog.text


def test_new_conventional_carrier_is_offered():
    extendable = ["solar", "CCGT-95CCS", "OCHT"]

    assert thermal_candidate_carriers(extendable, RENEWABLE_CARRIERS) == ["CCGT-95CCS", "OCHT"]
    assert carriers_without_sites(extendable, {"solar", "CCGT"}, RENEWABLE_CARRIERS) == []


def test_egs_without_sites_is_not_offered(caplog):
    with caplog.at_level(logging.WARNING, logger="add_extra_components"):
        missing = carriers_without_sites(["EGS", "CCGT"], {"CCGT"}, RENEWABLE_CARRIERS)

    assert "EGS" not in thermal_candidate_carriers(["EGS", "CCGT"], RENEWABLE_CARRIERS)
    assert missing == ["EGS"]
    assert "EGS" in caplog.text


def test_nuclear_is_offered_even_when_present():
    assert thermal_candidate_carriers(["nuclear"], RENEWABLE_CARRIERS) == ["nuclear"]
    assert carriers_without_sites(["nuclear"], {"nuclear"}, RENEWABLE_CARRIERS) == []


def test_no_warning_when_every_renewable_has_sites(caplog):
    with caplog.at_level(logging.WARNING, logger="add_extra_components"):
        missing = carriers_without_sites(["solar", "onwind"], {"solar", "onwind"}, RENEWABLE_CARRIERS)

    assert missing == []
    assert thermal_candidate_carriers(["solar", "onwind"], RENEWABLE_CARRIERS) == []
    assert caplog.text == ""
