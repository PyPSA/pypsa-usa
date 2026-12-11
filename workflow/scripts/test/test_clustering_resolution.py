"""clustering.resolution: parsing, letter translation, validation and the stamp helper.

Pure tests: no network, no snakemake run. The default block reproduces what the
plain integer (the ``m`` letter) meant before the block existed.
"""

import copy
import logging
import os
import sys
import time

import pytest
import yaml

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from clustering_resolution import (
    DEFAULT_RESOLUTION,
    LEGACY_ALL_RESOLUTION,
    LEGACY_SUFFIX_RESOLUTION,
    PROFILE_CARRIERS,
    Resolution,
    carrier_class,
    check_network_resolution,
    keeps_resource_regions,
    legacy_suffix_of,
    merge_block,
    parse_clusters,
    resolution_problems,
    resolve_resolution,
    thermal_base_messages,
    validate_clustering_resolution,
    write_if_changed,
)

pytestmark = pytest.mark.fast

RENEWABLES = ["onwind", "offwind_floating", "solar", "hydro"]
KNOWN = {
    "nuclear",
    "oil",
    "OCGT",
    "CCGT",
    "coal",
    "geothermal",
    "biomass",
    "waste",
    "onwind",
    "offwind_floating",
    "solar",
    "hydro",
    "battery",
    "PHS",
    "4hr_battery_storage",
    "EGS",
}


def _problems(block, wc="4", exclude=()):
    res = resolve_resolution(wc, block, exclude)
    return resolution_problems(res, known_carriers=KNOWN, renewable_carriers=RENEWABLES)


def _config(clusters=("4",), block=None, exclude=()):
    clustering = {"cluster_network": {"exclude_carriers": list(exclude)}}
    if block is not None:
        clustering["resolution"] = block
    return {
        "scenario": {"clusters": list(clusters)},
        "clustering": clustering,
        "electricity": {
            "conventional_carriers": ["nuclear", "oil", "OCGT", "CCGT", "coal", "geothermal", "biomass", "waste"],
            "renewable_carriers": RENEWABLES,
            "extendable_carriers": {
                "Generator": ["solar", "onwind", "CCGT", "OCGT", "nuclear", "hydrogen_ct"],
                "StorageUnit": ["4hr_battery_storage"],
            },
        },
    }


# --------------------------------------------------------------------------- parse_clusters


@pytest.mark.parametrize(
    "wc,expected",
    [("4", (4, "")), (4, (4, "")), ("4a", (4, "a")), ("134m", (134, "m")), ("4s", (4, "s")), ("all", (None, ""))],
)
def test_parse_clusters_accepts(wc, expected):
    assert parse_clusters(wc) == expected


@pytest.mark.parametrize("wc", ["4x", "a4", "", "4ms", "-4", 0])
def test_parse_clusters_rejects(wc):
    with pytest.raises(ValueError):
        parse_clusters(wc)


# --------------------------------------------------------------------------- default block


def test_default_block_equals_m():
    """The default block is what the plain integer and ``m`` meant: no default value moves."""
    assert DEFAULT_RESOLUTION == LEGACY_SUFFIX_RESOLUTION["m"]
    assert DEFAULT_RESOLUTION is not LEGACY_SUFFIX_RESOLUTION["m"]
    assert legacy_suffix_of(resolve_resolution("4", None)) == "m"
    assert legacy_suffix_of(resolve_resolution(4, {})) == "m"


def test_config_default_block_equals_the_constant():
    """``config.default.yaml`` carries the default block verbatim (the constant is only the fallback)."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "repo_data", "config", "config.default.yaml")
    with open(path) as fh:
        config = yaml.safe_load(fh)
    assert config["clustering"]["resolution"] == DEFAULT_RESOLUTION
    validate_clustering_resolution(config)


def test_plain_integer_takes_the_configured_block():
    block = {"existing": {"thermal": "base"}}
    res = resolve_resolution("4", block)
    assert res.source == "config"
    assert res.existing["thermal"] == "base"
    assert res.existing["renewable"] == "resource_region"  # merged over the default
    assert resolve_resolution("4", None).to_dict() == {**DEFAULT_RESOLUTION, "source": "config"}


def test_merge_block_does_not_mutate_the_default():
    before = copy.deepcopy(DEFAULT_RESOLUTION)
    merged = merge_block({"existing": {"thermal": "cluster"}, "overrides": {"CCGT": {"existing": "base"}}})
    merged["existing"]["hydro"] = "cluster"
    assert before == DEFAULT_RESOLUTION


# --------------------------------------------------------------------------- legacy letters


@pytest.mark.parametrize(
    "letter,existing,new_build",
    [
        ("m", ("cluster", "resource_region", "base", "cluster"), ("cluster", "resource_region", "cluster")),
        ("s", ("cluster", "cluster", "cluster", "cluster"), ("cluster", "cluster", "cluster")),
        ("c", ("base", "cluster", "cluster", "cluster"), ("cluster", "cluster", "cluster")),
        ("a", ("base", "resource_region", "base", "cluster"), ("cluster", "resource_region", "cluster")),
    ],
)
def test_letter_translation_table(letter, existing, new_build):
    """One row per letter; storage is merged per cluster bus under every letter, ``a`` included."""
    res = resolve_resolution(f"4{letter}", None)
    assert res.source == f"suffix:{letter}"
    assert tuple(res.existing[c] for c in ("thermal", "renewable", "hydro", "storage")) == existing
    assert tuple(res.new_build[c] for c in ("thermal", "renewable", "storage")) == new_build
    assert res.load == "cluster"
    assert legacy_suffix_of(res) == letter
    assert resolution_problems(res, known_carriers=KNOWN, renewable_carriers=RENEWABLES) == []


def test_a_is_not_the_default_block():
    assert LEGACY_SUFFIX_RESOLUTION["a"] != DEFAULT_RESOLUTION
    assert LEGACY_SUFFIX_RESOLUTION["a"]["existing"]["storage"] == "cluster"


# --------------------------------------------------------------------------- all


def test_all_with_default_block_keeps_every_class_native():
    """``all`` was a no-op clustering: thermal, hydro, storage per unit; renewables per region."""
    for block in (None, {}, copy.deepcopy(DEFAULT_RESOLUTION)):
        res = resolve_resolution("all", block)
        assert res.source == "all"
        assert {k: v for k, v in res.to_dict().items() if k != "source"} == LEGACY_ALL_RESOLUTION
        assert res.existing == {"thermal": "base", "renewable": "resource_region", "hydro": "base", "storage": "base"}
        assert resolution_problems(res, known_carriers=KNOWN, renewable_carriers=RENEWABLES) == []
    assert legacy_suffix_of(resolve_resolution("all", None)) is None


def test_all_with_non_default_block_is_honoured_as_written():
    res = resolve_resolution("all", {"existing": {"thermal": "resource_region"}})
    assert res.source == "config"
    assert res.existing["thermal"] == "resource_region"
    assert res.existing["storage"] == DEFAULT_RESOLUTION["existing"]["storage"]


def test_all_takes_exclude_carriers_on_top():
    res = resolve_resolution("all", None, ["CCGT"])
    assert res.source == "all"
    assert res.overrides == {"CCGT": {"existing": "base"}}


def test_letter_with_a_full_default_block_is_accepted():
    res = resolve_resolution("4m", copy.deepcopy(DEFAULT_RESOLUTION))
    assert res.source == "suffix:m"


def test_letter_with_a_non_default_block_is_an_error():
    with pytest.raises(ValueError, match="set either the suffix or"):
        resolve_resolution("4m", {"existing": {"thermal": "base"}})
    with pytest.raises(ValueError, match="set either the suffix or"):
        validate_clustering_resolution(_config(["4m"], {"existing": {"thermal": "base"}}))


def test_legacy_suffix_of_returns_none_for_a_block_no_letter_stands_for():
    res = resolve_resolution("4", {"existing": {"thermal": "resource_region"}})
    assert legacy_suffix_of(res) is None
    res = resolve_resolution("4", {"overrides": {"CCGT": {"existing": "cluster"}}})
    assert legacy_suffix_of(res) is None


# --------------------------------------------------------------------------- D2 rejections


@pytest.mark.parametrize(
    "block,cell",
    [
        ({"existing": {"renewable": "base"}, "new_build": {"renewable": "base"}}, "existing.renewable"),
        ({"new_build": {"thermal": "base"}}, "new_build.thermal"),
        ({"new_build": {"thermal": "resource_region"}}, "new_build.thermal"),
        ({"new_build": {"storage": "base"}}, "new_build.storage"),
        ({"new_build": {"storage": "resource_region"}}, "new_build.storage"),
        ({"existing": {"renewable": "cluster"}}, "new_build.renewable"),
        ({"new_build": {"hydro": "cluster"}}, "new_build.hydro"),
        ({"load": "resource_region"}, "load"),
        ({"existing": {"foo": "base"}}, "existing.foo"),
    ],
)
def test_rejected_cells_name_the_cell(block, cell):
    problems = _problems(block)
    assert problems, block
    assert any(f"clustering.resolution.{cell}" in p for p in problems), problems


def test_rejection_messages_carry_the_reason():
    (msg,) = (p for p in _problems({"new_build": {"thermal": "base"}}) if "new_build.thermal" in p)
    assert "no unit identity" in msg
    (msg,) = (p for p in _problems({"new_build": {"thermal": "resource_region"}}) if "new_build.thermal" in p)
    assert "degenerate LP" in msg
    msgs = _problems({"existing": {"renewable": "base"}, "new_build": {"renewable": "base"}})
    assert any("{simpl}: all" in p for p in msgs)
    (msg,) = _problems({"existing": {"renewable": "cluster"}})
    assert "add_extra_components splits them" in msg


def test_allowed_cells_produce_no_problem():
    for block in (
        {"existing": {"thermal": "resource_region", "hydro": "cluster", "storage": "resource_region"}},
        {"existing": {"renewable": "cluster"}, "new_build": {"renewable": "cluster"}},
        {"existing": {"thermal": "cluster", "storage": "cluster", "hydro": "resource_region"}},
    ):
        assert _problems(block) == [], block


# --------------------------------------------------------------------------- overrides


def test_unknown_override_carrier_rejected():
    problems = _problems({"overrides": {"unobtainium": {"existing": "cluster"}}})
    assert any("overrides.unobtainium" in p and "unknown carrier" in p for p in problems)


def test_override_applies_to_one_carrier_only():
    res = resolve_resolution("4", {"overrides": {"CCGT": {"existing": "base"}}})
    assert res.existing_level("CCGT", "thermal") == "base"
    assert res.existing_level("OCGT", "thermal") == "cluster"
    assert res.new_build_level("CCGT", "thermal") == "cluster"
    assert _problems({"overrides": {"CCGT": {"existing": "base"}}}) == []


def test_override_cells_are_validated_like_class_cells():
    problems = _problems({"overrides": {"CCGT": {"new_build": "base"}}})
    assert any("overrides.CCGT.new_build" in p for p in problems)
    problems = _problems({"overrides": {"hydro": {"new_build": "cluster"}}})
    assert any("overrides.hydro.new_build" in p and "not extendable" in p for p in problems)
    problems = _problems({"overrides": {"battery": {"existing": "cluster"}}})
    assert problems == []


def test_renewable_override_must_set_equal_axes():
    problems = _problems({"overrides": {"solar": {"existing": "cluster"}}})
    assert any("overrides.solar" in p and "must be equal" in p for p in problems)
    assert _problems({"overrides": {"solar": {"existing": "cluster", "new_build": "cluster"}}}) == []


# --------------------------------------------------------------------------- exclude_carriers


def test_exclude_carriers_become_native_level_overrides(caplog):
    res = resolve_resolution("4m", None, ["CCGT", "solar", "battery"])
    assert res.overrides == {
        "CCGT": {"existing": "base"},
        "solar": {"existing": "resource_region", "new_build": "resource_region"},
        "battery": {"existing": "base"},
    }
    assert res.existing_level("CCGT", "thermal") == "base"
    assert res.existing_level("OCGT", "thermal") == "cluster"
    with caplog.at_level(logging.WARNING, logger="clustering_resolution"):
        validate_clustering_resolution(_config(["4m"], exclude=["CCGT"]))
    assert any("exclude_carriers is deprecated" in r.message for r in caplog.records)


def test_exclude_and_override_of_one_carrier_is_an_error():
    with pytest.raises(ValueError, match=r"both in clustering.cluster_network.exclude_carriers"):
        resolve_resolution("4", {"overrides": {"CCGT": {"existing": "cluster"}}}, ["CCGT"])


# --------------------------------------------------------------------------- validate (parse time)


def test_validate_logs_letter_deprecation_and_nothing_for_a_plain_integer(caplog):
    with caplog.at_level(logging.INFO, logger="clustering_resolution"):
        validate_clustering_resolution(_config(["4m", "33"]))
    messages = [r.message for r in caplog.records]
    assert any("suffix letter 'm'" in m and "deprecated" in m for m in messages)
    assert not any("'33'" in m for m in messages)
    assert not any("plain integer" in m for m in messages)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="clustering_resolution"):
        validate_clustering_resolution(_config(["33"]))
    assert caplog.records == []


# --------------------------------------------------------------------------- per-unit thermal warning


@pytest.mark.parametrize("wc", ["4c", "4a", "all"])
def test_thermal_base_warns_on_letters_and_all(wc, caplog):
    with caplog.at_level(logging.WARNING, logger="clustering_resolution"):
        validate_clustering_resolution(_config([wc]))
    assert any(
        "per-unit thermal expansion copies" in r.message and "existing.thermal" in r.message for r in caplog.records
    )


def test_thermal_base_warns_on_block_and_thermal_override_only():
    res = resolve_resolution("4", {"existing": {"thermal": "base"}})
    (msg,) = thermal_base_messages(res, "4", RENEWABLES)
    assert "clustering.resolution.existing.thermal" in msg
    res = resolve_resolution("4", {"overrides": {"CCGT": {"existing": "base"}, "battery": {"existing": "base"}}})
    (msg,) = thermal_base_messages(res, "4", RENEWABLES)
    assert "overrides.CCGT.existing" in msg
    assert "battery" not in msg
    assert thermal_base_messages(resolve_resolution("4", None), "4", RENEWABLES) == []
    assert thermal_base_messages(resolve_resolution("4s", None), "4s", RENEWABLES) == []
    assert thermal_base_messages(resolve_resolution("4", {"existing": {"hydro": "base"}}), "4", RENEWABLES) == []


def test_thermal_resource_region_warns_of_one_expansion_copy_per_region():
    res = resolve_resolution("4", {"existing": {"thermal": "resource_region"}})
    (msg,) = thermal_base_messages(res, "4", RENEWABLES)
    assert "clustering.resolution.existing.thermal" in msg and "one thermal expansion copy per {simpl} region" in msg
    res = resolve_resolution(
        "4", {"existing": {"thermal": "base"}, "overrides": {"CCGT": {"existing": "resource_region"}}}
    )
    base, region = thermal_base_messages(res, "4", RENEWABLES)
    assert "per-unit thermal expansion copies" in base and "overrides.CCGT.existing" in region
    res = resolve_resolution("4", {"existing": {"hydro": "resource_region", "storage": "resource_region"}})
    assert thermal_base_messages(res, "4", RENEWABLES) == []


def test_thermal_base_is_a_warning_not_an_error():
    validate_clustering_resolution(_config(["4"], {"existing": {"thermal": "base"}}))


def test_validate_raises_on_every_problem_at_once():
    block = {"new_build": {"thermal": "base", "storage": "base"}, "load": "resource_region"}
    with pytest.raises(ValueError) as err:
        validate_clustering_resolution(_config(["4"], block))
    text = str(err.value)
    assert "3 problem(s)" in text
    for cell in ("new_build.thermal", "new_build.storage", "load"):
        assert f"clustering.resolution.{cell}" in text


def test_validate_passes_the_default_config():
    validate_clustering_resolution(_config(["4", "all", "4a", "4s"]))


# --------------------------------------------------------------------------- carrier_class


@pytest.mark.parametrize(
    "carrier,component,expected",
    [
        ("CCGT", "Generator", "thermal"),
        ("CCGT-95CCS", "Generator", "thermal"),
        ("hydrogen_ct", "Generator", "thermal"),
        ("nuclear", "Generator", "thermal"),
        ("geothermal", "Generator", "thermal"),
        ("EGS", "Generator", "renewable"),
        ("solar", "Generator", "renewable"),
        ("offwind_floating", "Generator", "renewable"),
        ("hydro", "Generator", "hydro"),
        ("battery", "StorageUnit", "storage"),
        ("4hr_battery_storage", "StorageUnit", "storage"),
        ("PHS", "StorageUnit", "storage"),
    ],
)
def test_carrier_class(carrier, component, expected):
    assert carrier_class(carrier, component, RENEWABLES) == expected


def test_profile_carriers_are_renewable_whatever_the_config_lists():
    for carrier in PROFILE_CARRIERS:
        assert carrier_class(carrier, "Generator", []) == "renewable"


# --------------------------------------------------------------------------- keeps_resource_regions


def test_keeps_resource_regions():
    carriers = ["onwind", "solar"]
    assert keeps_resource_regions(resolve_resolution("4", None), carriers)
    assert keeps_resource_regions(resolve_resolution("4m", None), carriers)
    assert not keeps_resource_regions(resolve_resolution("4s", None), carriers)
    assert not keeps_resource_regions(resolve_resolution("4c", None), carriers)
    merged_solar = resolve_resolution("4", {"overrides": {"solar": {"existing": "cluster", "new_build": "cluster"}}})
    assert not keeps_resource_regions(merged_solar, carriers)
    assert keeps_resource_regions(merged_solar, ["onwind"])


# --------------------------------------------------------------------------- to_dict / network check


def test_to_dict_is_plain_and_sorted():
    res = resolve_resolution("4", {"overrides": {"solar": {"new_build": "cluster", "existing": "cluster"}}})
    d = res.to_dict()
    assert list(d) == sorted(d)
    assert list(d["overrides"]["solar"]) == ["existing", "new_build"]
    assert isinstance(d["existing"], dict)
    assert yaml.safe_load(yaml.safe_dump(d, sort_keys=True)) == d


def test_check_network_resolution():
    res = resolve_resolution("4", None)
    assert check_network_resolution({"clustering_resolution": res.to_dict()}, res, "x") == res.to_dict()
    with pytest.raises(ValueError, match="re-run cluster_network"):
        check_network_resolution({}, res, "x")
    with pytest.raises(ValueError, match="re-run cluster_network"):
        check_network_resolution({"clustering_resolution": resolve_resolution("4s", None).to_dict()}, res, "x")


def test_resolution_is_frozen():
    res = resolve_resolution("4", None)
    assert isinstance(res, Resolution)
    with pytest.raises(AttributeError):
        res.load = "base"


# --------------------------------------------------------------------------- stamp helper


def test_write_if_changed(tmp_path):
    path = tmp_path / "sub" / "clustering_resolution_c4.yaml"
    assert write_if_changed(path, "a: 1\n") is True
    mtime = path.stat().st_mtime_ns
    time.sleep(0.01)
    assert write_if_changed(path, "a: 1\n") is False
    assert path.stat().st_mtime_ns == mtime
    assert write_if_changed(path, "a: 2\n") is True
    assert path.read_text() == "a: 2\n"
