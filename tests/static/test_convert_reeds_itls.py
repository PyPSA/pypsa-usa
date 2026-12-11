"""Tier A — the ReEDS ITL converter and the tables it ships.

``convert_reeds_itls.py`` resolves the hash-keyed ReEDS ITL database into the
four ``itl_NARIS_*.csv`` tables. The converter is checked on a three-zone ReEDS
tree built in ``tmp_path``; the shipped tables are checked for the layout the
workflow reads.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

TRANSMISSION = Path(__file__).resolve().parents[2] / "workflow" / "repo_data" / "ReEDS_Constraints" / "transmission"

spec = importlib.util.spec_from_file_location("convert_reeds_itls", TRANSMISSION / "convert_reeds_itls.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

#: Counties of the three zones of the toy zone set. p1 and p2 form group A, p3 group B.
COUNTIES = {"p1": ["01003", "01001"], "p2": ["01005"], "p3": ["02001"]}
GROUPS = {"p1": "A", "p2": "A", "p3": "B"}


@pytest.fixture
def reeds(tmp_path):
    """A ReEDS checkout with one zone set (``z3``) of three zones in two transmission groups."""
    zone_dir = tmp_path / "inputs" / "zones" / "z3"
    zone_dir.mkdir(parents=True)
    (tmp_path / "inputs" / "transmission").mkdir()

    zone_hash = {zone: convert.hash_counties(fips) for zone, fips in COUNTIES.items()}
    group_hash = {
        "A": convert.hash_counties(COUNTIES["p1"] + COUNTIES["p2"]),
        "B": convert.hash_counties(COUNTIES["p3"]),
    }
    pd.DataFrame({"r": list(zone_hash), "md5": list(zone_hash.values())}).to_csv(zone_dir / "zonehash.csv", index=False)
    pd.DataFrame({"r": list(GROUPS), "transgrp": list(GROUPS.values())}).to_csv(zone_dir / "hierarchy.csv", index=False)
    pd.DataFrame(
        [(fips, zone) for zone, counties in COUNTIES.items() for fips in counties],
        columns=["FIPS", "r"],
    ).to_csv(zone_dir / "county2zone.csv", index=False)
    pd.DataFrame({"interconnect": "eastern", "interface": ["p1~~p2", "p2~~p3"]}).to_csv(
        zone_dir / "interfaces_r.csv",
        index=False,
    )
    pd.DataFrame({"interconnect": "eastern", "interface": ["A~~B"]}).to_csv(
        zone_dir / "interfaces_transgrp.csv",
        index=False,
    )
    pd.DataFrame(
        [
            (zone_hash["p1"], zone_hash["p2"], 100.0, 90.0),
            (zone_hash["p2"], zone_hash["p3"], 50.0, 60.0),
            (group_hash["A"], group_hash["B"], 40.0, 45.0),
            ("unused", "hashes", 1.0, 1.0),
        ],
        columns=["md5_from", "md5_to", "MW_forward", "MW_reverse"],
    ).to_csv(tmp_path / "inputs" / "transmission" / "itl_NARIS.csv", index=False)
    return tmp_path


@pytest.mark.fast
def test_hash_counties_sorts_and_keeps_leading_zeros():
    # md5 of "01001,01003": the hash ReEDS stores for a zone made of these two counties
    assert convert.hash_counties(["01003", "01001"]) == convert.hash_counties(["01001", "01003"])
    assert convert.hash_counties(["01001"]) != convert.hash_counties(["1001"])


@pytest.mark.fast
def test_zone_level_table(reeds):
    table = convert.to_table(convert.read_itls(reeds, "z3", "r"), "interface", ("r", "rr"))
    assert list(table.columns) == ["interface", "r", "rr", "MW_f0", "MW_r0", "MW_f1", "MW_r1"]
    assert table.to_dict("list") == {
        "interface": ["p1||p2", "p2||p3"],
        "r": ["p1", "p2"],
        "rr": ["p2", "p3"],
        "MW_f0": [100.0, 50.0],
        "MW_r0": [90.0, 60.0],
        "MW_f1": [0.0, 0.0],
        "MW_r1": [0.0, 0.0],
    }


@pytest.mark.fast
def test_group_level_table_hashes_the_member_counties(reeds):
    table = convert.to_table(convert.read_itls(reeds, "z3", "transgrp"), "interface", ("transgrp", "transgrpp"))
    assert table.to_dict("list") == {
        "interface": ["A||B"],
        "transgrp": ["A"],
        "transgrpp": ["B"],
        "MW_f0": [40.0],
        "MW_r0": [45.0],
        "MW_f1": [0.0],
        "MW_r1": [0.0],
    }


@pytest.mark.fast
def test_zones_are_ordered_by_number_and_limits_follow():
    itls = pd.DataFrame(
        {
            "r": ["p10", "p2", "p1"],
            "rr": ["p9", "p10", "p2"],
            "MW_forward": [1.0, 2.0, 3.0],
            "MW_reverse": [4.0, 5.0, 6.0],
        },
    )
    assert convert.orient(itls).to_dict("list") == {
        "r": ["p1", "p2", "p9"],
        "rr": ["p2", "p10", "p10"],
        "MW_forward": [3.0, 2.0, 4.0],
        "MW_reverse": [6.0, 5.0, 1.0],
    }


@pytest.mark.fast
def test_interface_without_itl_raises(reeds):
    itls = reeds / "inputs" / "transmission" / "itl_NARIS.csv"
    pd.read_csv(itls).iloc[1:].to_csv(itls, index=False)
    with pytest.raises(KeyError, match="p1~~p2"):
        convert.read_itls(reeds, "z3", "r")


@pytest.mark.fast
@pytest.mark.parametrize(("filename", "columns"), [(name, spec) for name, spec in convert.TABLES.items()])
def test_shipped_tables_keep_the_layout_the_workflow_reads(filename, columns):
    _, _, interface_col, zone_cols = columns
    table = pd.read_csv(TRANSMISSION / filename)
    assert list(table.columns) == [interface_col, *zone_cols, "MW_f0", "MW_r0", "MW_f1", "MW_r1"]
    assert (table[interface_col] == table[zone_cols[0]] + "||" + table[zone_cols[1]]).all()
    assert not table[interface_col].duplicated().any()
    # an interface is listed once, never in both directions
    pairs = table[list(zone_cols)].apply(frozenset, axis=1)
    assert not pairs.duplicated().any()
    assert (table[["MW_f0", "MW_r0"]] >= 0).all().all()
    assert table[["MW_f0", "MW_r0"]].notna().all().all()
