"""clustering.resolution: parsing, letter translation, validation and the stamp helper.

Pure tests: no network, no snakemake run. The default block reproduces what the
plain integer (the ``m`` letter) meant before the block existed.
"""

import copy
import logging
import os
import re
import sys
from pathlib import Path

import pytest
import yaml

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from clustering_resolution import (
    DEFAULT_RESOLUTION,
    LEGACY_ALL_RESOLUTION,
    LEGACY_ALL_TRANSPORT_RESOLUTION,
    LEGACY_SUFFIX_RESOLUTION,
    PROFILE_CARRIERS,
    TRANSPORT_NETWORKS,
    Resolution,
    carrier_class,
    check_network_resolution,
    deprecation_messages,
    merge_block,
    parse_clusters,
    resolution_problems,
    resolution_text,
    resolve_resolution,
    stamp_file,
    thermal_base_messages,
    validate_clustering_resolution,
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


@pytest.mark.parametrize("wc", ["4x", "a4", "", "4ms", "-4", 0, "0", "0m", "00", "04"])
def test_parse_clusters_rejects(wc):
    with pytest.raises(ValueError):
        parse_clusters(wc)


# --------------------------------------------------------------------------- default block


def test_default_block_equals_m():
    """The default block is what the plain integer and ``m`` meant: no default value moves."""
    assert DEFAULT_RESOLUTION == LEGACY_SUFFIX_RESOLUTION["m"]
    assert DEFAULT_RESOLUTION is not LEGACY_SUFFIX_RESOLUTION["m"]
    for res in (resolve_resolution("4", None), resolve_resolution(4, {})):
        assert {k: v for k, v in res.to_dict().items() if k != "source"} == LEGACY_SUFFIX_RESOLUTION["m"]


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
    assert {k: v for k, v in res.to_dict().items() if k != "source"} == LEGACY_SUFFIX_RESOLUTION[letter]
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


def test_all_with_default_block_on_a_transport_model_merges_every_class():
    """On a transport model ``all`` was never a no-op: every carrier was merged per zone (as ``s``)."""
    for block in (None, {}, copy.deepcopy(DEFAULT_RESOLUTION)):
        res = resolve_resolution("all", block, transport_model=True)
        assert res.source == "all"
        assert {k: v for k, v in res.to_dict().items() if k != "source"} == LEGACY_ALL_TRANSPORT_RESOLUTION
        assert set(res.existing.values()) == {"cluster"}
        assert set(res.new_build.values()) == {"cluster"}
        assert resolution_problems(res, known_carriers=KNOWN, renewable_carriers=RENEWABLES) == []
    assert LEGACY_ALL_TRANSPORT_RESOLUTION == LEGACY_SUFFIX_RESOLUTION["s"]
    assert LEGACY_ALL_TRANSPORT_RESOLUTION is not LEGACY_SUFFIX_RESOLUTION["s"]
    # exclude_carriers still take the listed carriers out of the merge
    res = resolve_resolution("all", None, ["CCGT"], transport_model=True)
    assert res.existing_level("CCGT", "thermal") == "base"
    assert res.existing_level("OCGT", "thermal") == "cluster"


def test_transport_model_changes_only_all_with_the_default_block():
    block = {"existing": {"thermal": "resource_region"}}
    assert resolve_resolution("all", block, transport_model=True) == resolve_resolution("all", block)
    for wc in ("4", "4m", "4s", "4c", "4a"):
        assert resolve_resolution(wc, None, transport_model=True) == resolve_resolution(wc, None)


def test_transport_networks_match_is_transport_model():
    from _helpers import is_transport_model

    for network in ("reeds", "tamu", "hifld"):
        assert (is_transport_model(network) is True) == (network in TRANSPORT_NETWORKS)


def test_validation_resolves_all_as_the_transport_model_does(caplog):
    """A transport-model config with ``all`` and a renewable carrier in ``exclude_carriers`` validates."""
    config = _config(["all"], exclude=["onwind"])
    config["model_topology"] = {"transmission_network": "reeds"}
    validate_clustering_resolution(config)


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


def test_lettered_scenario_entry_with_a_non_default_block_is_an_error():
    with pytest.raises(ValueError, match="set either the suffix or"):
        validate_clustering_resolution(_config(["4m"], {"existing": {"thermal": "base"}}))
    # also when another entry of the list is a plain integer
    with pytest.raises(ValueError, match=r"scenario.clusters '4a'.*set either the suffix or"):
        validate_clustering_resolution(_config(["4", "4a"], {"existing": {"thermal": "base"}}))


@pytest.mark.parametrize("letter", sorted(LEGACY_SUFFIX_RESOLUTION))
def test_lettered_target_outside_the_scenario_takes_the_block_of_its_letter(letter):
    """``docs_figures`` asks for ``<N>m``, ``<N>c`` and ``<N>a`` while ``scenario.clusters`` holds the
    plain integer and the config (the tutorial's) carries its own block: the letter decides.
    """
    block = {
        "existing": {"thermal": "cluster", "renewable": "cluster", "hydro": "cluster", "storage": "cluster"},
        "new_build": {"renewable": "cluster"},
        "overrides": {"CCGT": {"existing": "base"}},
    }
    validate_clustering_resolution(_config(["4"], block))  # the config itself is consistent
    res = resolve_resolution(f"4{letter}", block)
    assert res.source == f"suffix:{letter}"
    assert res == resolve_resolution(f"4{letter}", None)
    assert res.overrides == {}
    messages = deprecation_messages(res, f"4{letter}", (), block)
    assert any("configured clustering.resolution block is not used" in m for m in messages)
    # no such note when the configured block is the default
    assert len(deprecation_messages(res, f"4{letter}", (), None)) == 1
    assert len(deprecation_messages(res, f"4{letter}", (), copy.deepcopy(DEFAULT_RESOLUTION))) == 1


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
    res = resolve_resolution("4m", None, ["CCGT", "solar"])
    assert res.overrides == {
        "CCGT": {"existing": "base"},
        "solar": {"existing": "resource_region", "new_build": "resource_region"},
    }
    assert res.existing_level("CCGT", "thermal") == "base"
    assert res.existing_level("OCGT", "thermal") == "cluster"
    with caplog.at_level(logging.WARNING, logger="clustering_resolution"):
        validate_clustering_resolution(_config(["4m"], exclude=["CCGT"]))
    assert any("exclude_carriers is deprecated" in r.message for r in caplog.records)


def test_excluded_renewable_carrier_outside_the_profile_carriers_validates():
    """A carrier that is renewable by ``electricity.renewable_carriers`` only (no weather profile
    of its own) gets the renewable native level, not ``existing: base``, which validation rejects.
    """
    renewables = [*RENEWABLES, "geothermal"]
    res = resolve_resolution("4", None, ["geothermal", "CCGT"], renewable_carriers=renewables)
    assert res.overrides == {
        "geothermal": {"existing": "resource_region", "new_build": "resource_region"},
        "CCGT": {"existing": "base"},
    }
    assert resolution_problems(res, known_carriers=KNOWN, renewable_carriers=renewables) == []
    # hydro is listed as renewable but is its own class: per unit
    res = resolve_resolution("4", None, ["hydro"], renewable_carriers=renewables)
    assert res.overrides == {"hydro": {"existing": "base"}}
    # the parse-time check passes the configured renewable carriers
    config = _config(["4"], exclude=["geothermal"])
    config["electricity"]["renewable_carriers"] = renewables
    validate_clustering_resolution(config)


@pytest.mark.parametrize("carrier", ["battery", "PHS", "4hr_battery_storage", "10hr_PHS"])
def test_excluded_storage_carrier_stays_merged(carrier, caplog):
    """``exclude_carriers`` chose which generator carriers were merged; storage units were merged
    per cluster bus whether listed or not, so a listed storage carrier gets no override.
    """
    res = resolve_resolution("4", None, ["CCGT", carrier])
    assert res.overrides == {"CCGT": {"existing": "base"}}
    assert res.existing_level(carrier, "storage") == "cluster"
    assert resolve_resolution("4", None, [carrier]) == resolve_resolution("4", None)
    # under every letter and under "all" too: the listed carrier follows existing.storage
    for wc in ("4m", "4s", "4c", "4a", "all"):
        assert resolve_resolution(wc, None, [carrier]) == resolve_resolution(wc, None)

    messages = deprecation_messages(res, "4", ["CCGT", carrier])
    assert len(messages) == 2
    assert "['CCGT'] are translated" in messages[0]
    assert "does not apply to storage units" in messages[1] and repr(carrier) in messages[1]
    assert carrier not in messages[0]
    with caplog.at_level(logging.WARNING, logger="clustering_resolution"):
        validate_clustering_resolution(_config(["4"], exclude=[carrier]))
    assert [r.message for r in caplog.records] == [messages[1]]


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


def _stamp(tmp_path, text, record="elec_s75_c4.resolution.yaml"):
    return stamp_file(tmp_path / "networks" / "elec_s75_c4.resolution_stamp.yaml", text, tmp_path / "networks" / record)


def _state(path):
    path = Path(path)
    return path.read_text(), path.stat().st_mtime_ns


def _age(path):
    """Give ``path`` an old mtime, as the stamp of a network built a while ago has."""
    os.utime(path, ns=(10**18, 10**18))


def test_resolution_text_is_the_sorted_block():
    res = resolve_resolution("4", None)
    assert yaml.safe_load(resolution_text(res)) == res.to_dict()
    assert resolution_text(res) == resolution_text(resolve_resolution("4m", None)).replace("suffix:m", "config")
    assert resolution_text(res) != resolution_text(resolve_resolution("4", {"existing": {"thermal": "base"}}))


def test_stamp_file_has_one_file_per_block(tmp_path):
    a, b = _stamp(tmp_path, "a: 1\n"), _stamp(tmp_path, "a: 2\n")
    assert a != b and Path(a).read_text() == "a: 1\n" and Path(b).read_text() == "a: 2\n"
    assert re.fullmatch(r".*/networks/elec_s75_c4\.resolution_stamp\.[0-9a-f]{10}\.yaml", a)
    assert _stamp(tmp_path, "a: 1\n") == a  # the name depends on the text only


def test_stamp_file_is_written_anew_until_the_network_is_built_with_the_block(tmp_path):
    """No record (the network was never built): every call rewrites the stamp, so it is newer
    than anything on disk and cluster_network is due.
    """
    stamp = _stamp(tmp_path, "a: 1\n")
    _age(stamp)
    assert _stamp(tmp_path, "a: 1\n") == stamp
    assert Path(stamp).stat().st_mtime_ns > 10**18


def test_stamp_file_is_left_alone_once_the_network_is_built_with_the_block(tmp_path):
    record = tmp_path / "networks" / "elec_s75_c4.resolution.yaml"
    stamp = _stamp(tmp_path, "a: 1\n")
    record.write_text("a: 1\n")  # what cluster_network writes next to its network
    _age(stamp)
    before = _state(stamp)
    assert _stamp(tmp_path, "a: 1\n") == stamp
    assert _state(stamp) == before


def test_another_block_cannot_make_the_built_network_stale(tmp_path):
    """A dry run with block B after a run with block A: B's stamp is new (the plan re-runs
    cluster_network), A's stamp and the record are untouched, and A is up to date afterwards.
    """
    record = tmp_path / "networks" / "elec_s75_c4.resolution.yaml"
    stamp_a = _stamp(tmp_path, "a: 1\n")
    record.write_text("a: 1\n")
    _age(stamp_a)
    _age(record)
    before = _state(stamp_a), _state(record)

    stamp_b = _stamp(tmp_path, "a: 2\n")
    assert stamp_b != stamp_a and Path(stamp_b).stat().st_mtime_ns > 10**18
    _age(stamp_b)
    assert _stamp(tmp_path, "a: 2\n") == stamp_b
    assert Path(stamp_b).stat().st_mtime_ns > 10**18  # anew on every call, while A is what is built
    assert (_state(stamp_a), _state(record)) == before

    assert _stamp(tmp_path, "a: 1\n") == stamp_a
    assert (_state(stamp_a), _state(record)) == before


def test_going_back_to_a_block_after_building_another_is_due(tmp_path):
    """Run A, run B, then A again: A's stamp exists and is old, but the network holds B."""
    record = tmp_path / "networks" / "elec_s75_c4.resolution.yaml"
    stamp_a = _stamp(tmp_path, "a: 1\n")
    record.write_text("a: 1\n")
    stamp_b = _stamp(tmp_path, "a: 2\n")
    record.write_text("a: 2\n")  # cluster_network ran with B
    _age(stamp_a)
    _age(stamp_b)
    assert _stamp(tmp_path, "a: 2\n") == stamp_b and Path(stamp_b).stat().st_mtime_ns == 10**18
    assert _stamp(tmp_path, "a: 1\n") == stamp_a and Path(stamp_a).stat().st_mtime_ns > 10**18


def test_a_missing_stamp_is_written_even_when_the_record_matches(tmp_path):
    record = tmp_path / "networks" / "elec_s75_c4.resolution.yaml"
    stamp = _stamp(tmp_path, "a: 1\n")
    record.write_text("a: 1\n")
    Path(stamp).unlink()
    assert _stamp(tmp_path, "a: 1\n") == stamp and Path(stamp).read_text() == "a: 1\n"


def test_stamp_file_keeps_a_relative_path_as_written(tmp_path, monkeypatch):
    """Snakemake matches inputs by string: the path comes back as it was given, plus the hash."""
    monkeypatch.chdir(tmp_path)
    given = "resources/run/networks/western/elec_s75_c4a.resolution_stamp.yaml"
    stamp = stamp_file(given, "x\n", "resources/run/networks/western/elec_s75_c4a.resolution.yaml")
    assert re.fullmatch(r"resources/run/networks/western/elec_s75_c4a\.resolution_stamp\.[0-9a-f]{10}\.yaml", stamp)
    assert not list(Path("resources/run/networks/western").glob("*.tmp"))
