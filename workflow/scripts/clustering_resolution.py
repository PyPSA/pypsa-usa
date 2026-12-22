"""Spatial resolution of each asset class: the ``clustering.resolution`` block.

The block replaces the letters of the ``{clusters}`` wildcard (``4m``, ``4s``,
``4c``, ``4a``). It has two axes, ``existing`` and ``new_build``, each mapping an
asset class to a *level*:

``base``
    The asset's own row: an EIA unit (thermal, storage), or the hydro generator
    of a ``{simpl}`` bus (``add_electricity`` attaches hydro as one row per bus,
    so for hydro ``base`` and ``resource_region`` give the same rows).
``resource_region``
    The ``{simpl}`` region: one row per (``{simpl}`` bus, carrier).
``cluster``
    The ``{clusters}`` bus: one row per (cluster bus, carrier).

``overrides`` sets either axis for one carrier. ``load`` is fixed at ``cluster``
(several loads on one bus are mathematically one load); it stays in the block so
the block documents the whole network.

During one release the letters are still accepted: :data:`LEGACY_SUFFIX_RESOLUTION`
translates each letter into a full block and a deprecation warning is logged.
A lettered entry of ``scenario.clusters`` next to a block that differs from the
default is rejected at parse time; a lettered target that is not in
``scenario.clusters`` (requested by name, or by a rule such as ``docs_figures``)
takes the block of its letter, whatever the configured block is.
A plain integer means the configured block; the default block is what ``m``
meant. ``all`` with the default block keeps every asset class at its native
level (:data:`LEGACY_ALL_RESOLUTION`), as the no-op clustering did; on a
transport model (``transmission_network: reeds``), where ``all`` never was a
no-op, it merges every class per zone (:data:`LEGACY_ALL_TRANSPORT_RESOLUTION`).

New thermal capacity is offered as a copy of each existing extendable thermal
row, so ``new_build.thermal`` has one allowed value, ``cluster``. With
``existing.thermal: base`` those copies are per unit (known issue, fixed by the
generic-candidate follow-up); :func:`validate_clustering_resolution` warns.

Imported at Snakemake parse time by ``workflow/rules/common.smk``, so it uses the
standard library only (and PyYAML, which Snakemake itself needs, for the stamp text).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_RESOLUTION",
    "EXISTING_CLASSES",
    "LEGACY_ALL_RESOLUTION",
    "LEGACY_ALL_TRANSPORT_RESOLUTION",
    "LEGACY_SUFFIX_RESOLUTION",
    "LEVELS",
    "NATIVE_LEVEL",
    "NEW_BUILD_CLASSES",
    "PROFILE_CARRIERS",
    "Resolution",
    "carrier_class",
    "check_network_resolution",
    "deprecation_messages",
    "merge_block",
    "parse_clusters",
    "resolution_problems",
    "resolution_text",
    "resolve_resolution",
    "stamp_file",
    "thermal_base_messages",
    "validate_clustering_resolution",
]

LEVELS = ("base", "resource_region", "cluster")
EXISTING_CLASSES = ("thermal", "renewable", "hydro", "storage")
NEW_BUILD_CLASSES = ("thermal", "renewable", "storage")
NATIVE_LEVEL = {"thermal": "base", "renewable": "resource_region", "hydro": "base", "storage": "base"}

#: Generator carriers with a weather profile and a ``p_nom_max`` per ``{simpl}``
#: region. Always class ``renewable``, whatever ``electricity.renewable_carriers`` says.
PROFILE_CARRIERS = frozenset({"onwind", "offwind", "offwind_floating", "solar", "EGS"})

#: Values of ``model_topology.transmission_network`` that build a transport model
#: (``_helpers.is_transport_model``; a test pins the two equal).
TRANSPORT_NETWORKS = frozenset({"reeds"})

#: StorageUnit carriers present without being listed as extendable.
BASE_STORAGE_CARRIERS = frozenset({"battery", "PHS"})


def _legacy(existing: tuple[str, str, str, str], new_build: tuple[str, str, str]) -> dict:
    return {
        "existing": dict(zip(EXISTING_CLASSES, existing)),
        "new_build": dict(zip(NEW_BUILD_CLASSES, new_build)),
        "load": "cluster",
        "overrides": {},
    }


#: Translation of the deprecated ``{clusters}`` letters into a full block. Derived
#: from the former ``parse_clusters_wildcard``; storage is merged per cluster bus
#: under every letter (``StorageUnit`` was always aggregated, ``a`` included).
#: ``new_build.thermal`` is ``cluster`` in all four: new thermal capacity is a copy
#: of each existing extendable row, which is per unit where ``existing.thermal`` is
#: ``base`` (``c``, ``a``).
LEGACY_SUFFIX_RESOLUTION: dict[str, dict] = {
    "m": _legacy(
        ("cluster", "resource_region", "base", "cluster"),
        ("cluster", "resource_region", "cluster"),
    ),
    "s": _legacy(
        ("cluster", "cluster", "cluster", "cluster"),
        ("cluster", "cluster", "cluster"),
    ),
    "c": _legacy(
        ("base", "cluster", "cluster", "cluster"),
        ("cluster", "cluster", "cluster"),
    ),
    "a": _legacy(
        ("base", "resource_region", "base", "cluster"),
        ("cluster", "resource_region", "cluster"),
    ),
}

#: The ``clustering.resolution`` block of ``config.default.yaml`` (a test pins the two equal):
#: what the plain integer and the ``m`` letter meant before the block existed.
DEFAULT_RESOLUTION: dict = copy.deepcopy(LEGACY_SUFFIX_RESOLUTION["m"])

#: ``{clusters}: all`` with the default block on a network that keeps its lines: every
#: asset class at its native level (thermal, hydro and storage per unit, renewables per
#: ``{simpl}`` region), as the former no-op clustering kept them. A non-default block
#: with ``all`` is honoured as written.
LEGACY_ALL_RESOLUTION: dict = _legacy(
    ("base", "resource_region", "base", "base"),
    ("cluster", "resource_region", "cluster"),
)

#: ``{clusters}: all`` with the default block on a transport model
#: (``model_topology.transmission_network: reeds``): every asset class merged per zone.
#: The buses of a transport model are always merged into zones, so ``all`` never was a
#: no-op there; the former ``parse_clusters_wildcard`` aggregated every carrier, as ``s`` did.
LEGACY_ALL_TRANSPORT_RESOLUTION: dict = copy.deepcopy(LEGACY_SUFFIX_RESOLUTION["s"])

# Allowed levels per (axis, class) and the reason a rejected level is rejected.
_ALLOWED = {
    ("existing", "thermal"): LEVELS,
    ("existing", "renewable"): ("resource_region", "cluster"),
    ("existing", "hydro"): LEVELS,
    ("existing", "storage"): LEVELS,
    ("new_build", "thermal"): ("cluster",),
    ("new_build", "renewable"): ("resource_region", "cluster"),
    ("new_build", "storage"): ("cluster",),
}

_REASON_RENEWABLE_BASE = (
    "renewable profiles and p_nom_max exist per {simpl} region only, and existing renewable capacity is "
    "already summed per region; for substation resolution use {simpl}: all"
)
_REASON_CANDIDATE_BASE = "a candidate has no unit identity; candidates are offered per cluster bus"
_REASON_CANDIDATE_RR = (
    "candidates on one cluster bus that differ only in a {simpl} label are identical (a degenerate LP); "
    "there is no information below the cluster bus"
)
_REASON_RENEWABLE_AXES = (
    "one generator row carries a region's existing capacity and its expansion potential until "
    "add_extra_components splits them after clustering, so PyPSA cannot aggregate the two axes differently"
)
_REASON_HYDRO_NEW_BUILD = "hydro is not extendable; it has no new_build axis"
_REASON_LOAD = "several loads on one bus are mathematically one load; load is fixed at cluster"

_CLUSTERS_RE = re.compile(r"^([1-9][0-9]*)([msac]?)$")

_SUFFIX_DEPRECATION = (
    "The {{clusters}} suffix letter {letter!r} (wildcard {wc!r}) is deprecated and will be removed after "
    "one release; it is translated into clustering.resolution = {block}. Set clusters to the integer and "
    "write the block instead."
)
_THERMAL_BASE_WARNING = (
    "scenario.clusters {wc!r}: {cells} keep existing thermal units per unit (level 'base'). New thermal "
    "capacity is offered as a copy of each existing extendable thermal row, so these carriers get "
    "per-unit thermal expansion copies, not one candidate per cluster bus (known issue, fixed by the "
    "generic thermal candidates follow-up)."
)
_THERMAL_REGION_WARNING = (
    "scenario.clusters {wc!r}: {cells} merge existing thermal units per {{simpl}} region (level "
    "'resource_region'). New thermal capacity is offered as a copy of each existing extendable thermal "
    "row, so each cluster bus gets one thermal expansion copy per {{simpl}} region it contains; copies "
    "of one carrier on one bus with equal costs make the LP degenerate."
)
_SUFFIX_OVER_BLOCK = (
    "The {{clusters}} suffix letter {letter!r} (wildcard {wc!r}) decides the resolution of this target; "
    "the configured clustering.resolution block is not used for it."
)
_EXCLUDE_DEPRECATION = (
    "clustering.cluster_network.exclude_carriers is deprecated: {carriers} are translated into "
    "clustering.resolution.overrides at their native level. Write the overrides instead."
)
_EXCLUDE_STORAGE = (
    "clustering.cluster_network.exclude_carriers is deprecated and does not apply to storage units: "
    "{carriers} follow clustering.resolution.existing.storage. To keep a storage carrier per unit, "
    "set clustering.resolution.overrides.<carrier>.existing: base."
)


def _reason(axis: str, cls: str, level: str) -> str:
    if axis == "existing" and cls == "renewable" and level == "base":
        return _REASON_RENEWABLE_BASE
    if axis == "new_build" and level == "base":
        return _REASON_RENEWABLE_BASE if cls == "renewable" else _REASON_CANDIDATE_BASE
    if axis == "new_build" and level == "resource_region":
        return _REASON_CANDIDATE_RR
    return f"allowed levels are {list(_ALLOWED[(axis, cls)])}"


@dataclass(frozen=True)
class Resolution:
    """A resolved ``clustering.resolution`` block (defaults, letter and overrides applied)."""

    existing: Mapping[str, str]
    new_build: Mapping[str, str]
    load: str
    overrides: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    source: str = "config"  # "config" | "suffix:<letter>" | "all"

    def existing_level(self, carrier: str, cls: str) -> str:
        """Level of the existing rows of ``carrier`` (of class ``cls``)."""
        override = self.overrides.get(carrier) or {}
        return override.get("existing", self.existing[cls])

    def new_build_level(self, carrier: str, cls: str) -> str | None:
        """Level of the candidates of ``carrier``; ``None`` for hydro (not extendable)."""
        if cls == "hydro":
            return None
        override = self.overrides.get(carrier) or {}
        return override.get("new_build", self.new_build[cls])

    def to_dict(self) -> dict:
        """Plain, YAML/JSON-serialisable form with sorted keys (stamp file, ``n.meta``, manifest)."""
        return {
            "existing": dict(sorted(self.existing.items())),
            "load": self.load,
            "new_build": dict(sorted(self.new_build.items())),
            "overrides": {c: dict(sorted(v.items())) for c, v in sorted(self.overrides.items())},
            "source": self.source,
        }


def parse_clusters(wc: str | int) -> tuple[int | None, str]:
    """Split the ``{clusters}`` wildcard into (count, deprecated letter).

    ``"4a"`` -> ``(4, "a")``, ``"4"`` / ``4`` -> ``(4, "")``, ``"all"`` -> ``(None, "")``.
    Raises ``ValueError`` on anything else.
    """
    if isinstance(wc, bool):
        raise ValueError(f"unrecognised clusters wildcard {wc!r}; expected <int>, 'all' or <int>[m|s|c|a]")
    if isinstance(wc, int):
        if wc < 1:
            raise ValueError(f"clusters wildcard must be a positive integer, got {wc!r}")
        return wc, ""
    text = str(wc)
    if text == "all":
        return None, ""
    match = _CLUSTERS_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            f"unrecognised clusters wildcard {wc!r}; expected a positive <int>, 'all' or <int>[m|s|c|a]",
        )
    return int(match.group(1)), match.group(2)


def carrier_class(carrier: str, component: str, renewable_carriers: Iterable[str]) -> str:
    """Asset class of a carrier: ``storage``, ``hydro``, ``renewable`` or ``thermal``.

    Every ``StorageUnit`` is ``storage``; Generator ``hydro`` is ``hydro``; the
    renewable carriers (minus ``hydro``) and :data:`PROFILE_CARRIERS` are
    ``renewable``; every other Generator carrier is ``thermal``. ``Load`` is ``load``.
    """
    if component == "StorageUnit":
        return "storage"
    if component == "Load":
        return "load"
    if component != "Generator":
        raise ValueError(f"carrier_class: unsupported component {component!r}")
    if carrier == "hydro":
        return "hydro"
    if carrier in PROFILE_CARRIERS or carrier in set(renewable_carriers):
        return "renewable"
    return "thermal"


def _is_storage_carrier(carrier: str, storage_carriers: Iterable[str]) -> bool:
    return (
        carrier in set(storage_carriers)
        or carrier in BASE_STORAGE_CARRIERS
        or carrier.endswith("battery_storage")
        or "PHS" in carrier
    )


def _override_class(carrier: str, renewable_carriers: Iterable[str], storage_carriers: Iterable[str] = ()) -> str:
    if _is_storage_carrier(carrier, storage_carriers):
        return "storage"
    return carrier_class(carrier, "Generator", renewable_carriers)


def merge_block(block: Mapping | None) -> dict:
    """:data:`DEFAULT_RESOLUTION` deep-updated with a (possibly partial) block.

    Unknown keys are kept, so :func:`resolution_problems` can name them.
    """
    merged = copy.deepcopy(DEFAULT_RESOLUTION)
    if not block:
        return merged
    for key, value in block.items():
        if key in ("existing", "new_build") and isinstance(value, Mapping):
            merged[key].update(value)
        elif key == "overrides":
            overrides = merged["overrides"]
            for carrier, axes in (value or {}).items():
                overrides.setdefault(carrier, {}).update(dict(axes or {}))
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _exclude_split(exclude_carriers: Iterable[str]) -> tuple[list[str], list[str]]:
    """``exclude_carriers`` split into (generator carriers, storage carriers), order kept.

    Storage carriers are recognised by name (``battery``, ``PHS``,
    ``<n>hr_battery_storage``, ``<n>hr_PHS``), the only ``StorageUnit`` carriers
    the workflow creates, so every caller splits the list the same way.
    """
    exclude = list(exclude_carriers or ())
    storage = [c for c in exclude if _is_storage_carrier(c, ())]
    return [c for c in exclude if c not in storage], storage


def _exclude_overrides(
    exclude_carriers: Iterable[str],
    renewable_carriers: Iterable[str] = (),
) -> dict[str, dict[str, str]]:
    """``exclude_carriers`` entries as native-level overrides.

    A renewable carrier (:func:`carrier_class`: :data:`PROFILE_CARRIERS` and
    ``electricity.renewable_carriers``) gets both axes at ``resource_region``
    (its axes must be equal, and ``base`` is not allowed for it); every other
    generator carrier gets ``existing: base``. A storage
    carrier gets no override: ``exclude_carriers`` chose which generator
    carriers ``cluster_network`` merged, and storage units were merged per
    cluster bus whether listed or not (except where clustering was skipped
    altogether: the cluster count equal to the bus count and no generator
    carrier left to merge).
    """
    renewable_carriers = list(renewable_carriers or ())
    overrides: dict[str, dict[str, str]] = {}
    for carrier in _exclude_split(exclude_carriers)[0]:
        if carrier_class(carrier, "Generator", renewable_carriers) == "renewable":
            overrides[carrier] = {"existing": "resource_region", "new_build": "resource_region"}
        else:
            overrides[carrier] = {"existing": "base"}
    return overrides


def resolve_resolution(
    cluster_wc,
    block: Mapping | None,
    exclude_carriers: Iterable[str] = (),
    *,
    transport_model: bool = False,
    renewable_carriers: Iterable[str] = (),
) -> Resolution:
    """Resolve the wildcard, the configured block and ``exclude_carriers`` into a :class:`Resolution`.

    A deprecated letter is translated by :data:`LEGACY_SUFFIX_RESOLUTION` and
    replaces the configured block (:func:`validate_clustering_resolution` rejects
    a lettered ``scenario.clusters`` entry next to a non-default block, so this
    only happens for a lettered target outside ``scenario.clusters``); ``all``
    with the default block becomes :data:`LEGACY_ALL_RESOLUTION`, or
    :data:`LEGACY_ALL_TRANSPORT_RESOLUTION` when ``transport_model`` is set
    (``source="all"`` in both cases).

    ``transport_model`` is ``is_transport_model(model_topology.transmission_network)``
    and ``renewable_carriers`` is ``electricity.renewable_carriers`` (it decides
    which ``exclude_carriers`` entries are renewable). Every caller must pass the
    same two values, or the block recorded with the clustered network will not
    match the one resolved downstream.

    Raises
    ------
    ValueError
        On an unparseable wildcard, or a carrier that is both in
        ``exclude_carriers`` and in ``overrides``.
    """
    _, letter = parse_clusters(cluster_wc)
    merged = merge_block(block)
    if letter:
        merged = copy.deepcopy(LEGACY_SUFFIX_RESOLUTION[letter])
        source = f"suffix:{letter}"
    elif str(cluster_wc) == "all" and merged == DEFAULT_RESOLUTION:
        merged = copy.deepcopy(LEGACY_ALL_TRANSPORT_RESOLUTION if transport_model else LEGACY_ALL_RESOLUTION)
        source = "all"
    else:
        source = "config"

    exclude = list(exclude_carriers or ())
    clash = sorted(set(exclude) & set(merged["overrides"]))
    if clash:
        raise ValueError(
            f"carriers {clash} are both in clustering.cluster_network.exclude_carriers and in "
            "clustering.resolution.overrides; keep only the override.",
        )
    merged["overrides"].update(_exclude_overrides(exclude, renewable_carriers))

    return Resolution(
        existing=dict(merged.get("existing", {})),
        new_build=dict(merged.get("new_build", {})),
        load=merged.get("load", "cluster"),
        overrides={c: dict(v) for c, v in merged["overrides"].items()},
        source=source,
    )


def _check_level(cell: str, axis: str, cls: str, level, problems: list[str]) -> None:
    if level not in LEVELS:
        problems.append(f"{cell} = {level!r} is not a level; use one of {list(LEVELS)}.")
        return
    if level not in _ALLOWED[(axis, cls)]:
        problems.append(f"{cell} = {level!r} is not allowed: {_reason(axis, cls, level)}.")


def resolution_problems(
    resolution: Resolution,
    *,
    known_carriers: set[str],
    renewable_carriers: Iterable[str],
    storage_carriers: Iterable[str] = (),
) -> list[str]:
    """Every rejected cell of ``resolution``, each message naming the cell and the reason (spec D2)."""
    renewable_carriers = list(renewable_carriers)
    prefix = "clustering.resolution"
    problems: list[str] = []

    for key in sorted(set(resolution.existing) - set(EXISTING_CLASSES)):
        problems.append(f"{prefix}.existing.{key} is not an asset class; use one of {list(EXISTING_CLASSES)}.")
    for key in sorted(set(resolution.new_build) - set(NEW_BUILD_CLASSES)):
        reason = _REASON_HYDRO_NEW_BUILD if key == "hydro" else f"use one of {list(NEW_BUILD_CLASSES)}"
        problems.append(f"{prefix}.new_build.{key} is not allowed: {reason}.")

    for cls in EXISTING_CLASSES:
        if cls in resolution.existing:
            _check_level(f"{prefix}.existing.{cls}", "existing", cls, resolution.existing[cls], problems)
        else:
            problems.append(f"{prefix}.existing.{cls} is missing.")
    for cls in NEW_BUILD_CLASSES:
        if cls in resolution.new_build:
            _check_level(f"{prefix}.new_build.{cls}", "new_build", cls, resolution.new_build[cls], problems)
        else:
            problems.append(f"{prefix}.new_build.{cls} is missing.")
    if resolution.existing.get("renewable") != resolution.new_build.get("renewable"):
        problems.append(
            f"{prefix}.new_build.renewable = {resolution.new_build.get('renewable')!r} must equal "
            f"existing.renewable = {resolution.existing.get('renewable')!r}: {_REASON_RENEWABLE_AXES}.",
        )
    if resolution.load != "cluster":
        problems.append(f"{prefix}.load = {resolution.load!r} is not allowed: {_REASON_LOAD}.")

    for carrier, axes in sorted(resolution.overrides.items()):
        cell = f"{prefix}.overrides.{carrier}"
        if carrier not in known_carriers:
            problems.append(
                f"{cell}: unknown carrier {carrier!r}; overrides name a carrier of electricity."
                "conventional_carriers, renewable_carriers or extendable_carriers.",
            )
            continue
        axes = dict(axes or {})
        if not axes:
            problems.append(f"{cell} is empty; set existing and/or new_build.")
            continue
        for key in sorted(set(axes) - {"existing", "new_build"}):
            problems.append(f"{cell}.{key} is not an axis; use existing and/or new_build.")
        cls = _override_class(carrier, renewable_carriers, storage_carriers)
        if "existing" in axes:
            _check_level(f"{cell}.existing", "existing", cls, axes["existing"], problems)
        if "new_build" in axes:
            if cls == "hydro":
                problems.append(f"{cell}.new_build is not allowed: {_REASON_HYDRO_NEW_BUILD}.")
            else:
                _check_level(f"{cell}.new_build", "new_build", cls, axes["new_build"], problems)
        if cls == "renewable":
            existing = resolution.existing_level(carrier, cls)
            new_build = resolution.new_build_level(carrier, cls)
            if existing != new_build:
                problems.append(
                    f"{cell}: existing = {existing!r} and new_build = {new_build!r} must be equal for a "
                    f"renewable carrier: {_REASON_RENEWABLE_AXES}.",
                )
    return problems


def _get(config: Mapping, *keys, default=None):
    node = config
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


def _known_carriers(config: Mapping) -> tuple[set[str], list[str], set[str]]:
    elec = config.get("electricity") or {}
    renewable = list(elec.get("renewable_carriers") or [])
    extendable = elec.get("extendable_carriers") or {}
    storage = set(extendable.get("StorageUnit") or []) | BASE_STORAGE_CARRIERS
    known = (
        set(elec.get("conventional_carriers") or [])
        | set(renewable)
        | set(extendable.get("Generator") or [])
        | storage
        | {"EGS"}
    )
    return known, renewable, storage


def deprecation_messages(
    resolution: Resolution,
    cluster_wc,
    exclude_carriers: Iterable[str] = (),
    block: Mapping | None = None,
) -> list[str]:
    """Deprecation warnings that apply to one resolved wildcard (letter, ``exclude_carriers``).

    With the configured ``block``, a letter that replaced a non-default block says so.
    """
    messages = []
    if resolution.source.startswith("suffix:"):
        letter = resolution.source.split(":", 1)[1]
        translated = {k: v for k, v in resolution.to_dict().items() if k != "source"}
        messages.append(_SUFFIX_DEPRECATION.format(letter=letter, wc=str(cluster_wc), block=translated))
        if block and merge_block(block) != DEFAULT_RESOLUTION:
            messages.append(_SUFFIX_OVER_BLOCK.format(letter=letter, wc=str(cluster_wc)))
    generators, storage = _exclude_split(exclude_carriers)
    if generators:
        messages.append(_EXCLUDE_DEPRECATION.format(carriers=generators))
    if storage:
        messages.append(_EXCLUDE_STORAGE.format(carriers=storage))
    return messages


def thermal_base_messages(
    resolution: Resolution,
    cluster_wc,
    renewable_carriers: Iterable[str] = (),
    storage_carriers: Iterable[str] = (),
) -> list[str]:
    """Warnings when existing thermal rows are not merged per cluster bus, so expansion copies are not either.

    One message for rows kept per unit (``base``) and one for rows merged per
    ``{simpl}`` region (``resource_region``).

    Covers ``existing.thermal`` and every override of a thermal carrier (including
    those translated from ``exclude_carriers``) whose ``existing`` level is ``base``.
    """
    renewable_carriers = list(renewable_carriers)
    cells: dict[str, list[str]] = {"base": [], "resource_region": []}
    level = resolution.existing.get("thermal")
    if level in cells:
        cells[level].append("clustering.resolution.existing.thermal")
    for carrier, axes in sorted(resolution.overrides.items()):
        level = (axes or {}).get("existing")
        if level not in cells:
            continue
        if _override_class(carrier, renewable_carriers, storage_carriers) == "thermal":
            cells[level].append(f"clustering.resolution.overrides.{carrier}.existing")
    messages = []
    for level, template in (("base", _THERMAL_BASE_WARNING), ("resource_region", _THERMAL_REGION_WARNING)):
        if cells[level]:
            messages.append(template.format(wc=str(cluster_wc), cells=", ".join(cells[level])))
    return messages


def validate_clustering_resolution(config: Mapping) -> None:
    """Parse-time check of ``clustering.resolution`` against every ``scenario.clusters`` entry.

    Logs the deprecation warnings (suffix letters, ``exclude_carriers``) and the
    per-unit thermal expansion warning (:func:`thermal_base_messages`).

    A lettered entry next to a block that differs from the default is a problem:
    the config says two things. (A lettered target outside ``scenario.clusters``
    is not checked here; :func:`resolve_resolution` gives it the letter's block.)

    Raises
    ------
    ValueError
        Listing every problem at once.
    """
    block = _get(config, "clustering", "resolution")
    exclude = _get(config, "clustering", "cluster_network", "exclude_carriers", default=[]) or []
    clusters = _get(config, "scenario", "clusters", default=[])
    if isinstance(clusters, str | int):
        clusters = [clusters]
    known, renewable, storage = _known_carriers(config)
    transport_model = _get(config, "model_topology", "transmission_network") in TRANSPORT_NETWORKS

    problems: list[str] = []
    warnings: list[str] = []
    for entry in clusters or []:
        try:
            _, letter = parse_clusters(entry)
            if letter and merge_block(block) != DEFAULT_RESOLUTION:
                raise ValueError(
                    f"scenario.clusters {entry!r} carries the deprecated suffix letter {letter!r} and "
                    "clustering.resolution differs from the default block: set either the suffix or "
                    "clustering.resolution, not both.",
                )
            resolution = resolve_resolution(
                entry,
                block,
                exclude,
                transport_model=transport_model,
                renewable_carriers=renewable,
            )
        except ValueError as exc:
            problems.append(str(exc))
            continue
        for problem in resolution_problems(
            resolution,
            known_carriers=known | set(exclude),
            renewable_carriers=renewable,
            storage_carriers=storage,
        ):
            problems.append(f"scenario.clusters {entry!r}: {problem}")
        warnings.extend(deprecation_messages(resolution, entry, exclude))
        warnings.extend(thermal_base_messages(resolution, entry, renewable, storage))

    for message in dict.fromkeys(warnings):
        logger.warning(message)

    if problems:
        problems = list(dict.fromkeys(problems))
        bullets = "\n".join(f"  ({i + 1}) {p}" for i, p in enumerate(problems))
        raise ValueError(f"Invalid clustering.resolution — {len(problems)} problem(s):\n{bullets}")


def check_network_resolution(meta: Mapping | None, expected: Resolution | Mapping, consumer: str) -> dict:
    """Raise unless ``meta["clustering_resolution"]`` equals ``expected``; return the stored block.

    ``cluster_network`` writes the block into ``n.meta``; every consumer resolves
    the block from its own params and calls this, so a network clustered under
    another block is never silently reused (e.g. a stale file under
    ``--rerun-triggers mtime``). Compared as ``json.dumps(..., sort_keys=True)``.
    """
    expected = expected.to_dict() if isinstance(expected, Resolution) else dict(expected)
    stored = (meta or {}).get("clustering_resolution")
    if stored is None:
        raise ValueError(
            f"{consumer}: the network carries no meta['clustering_resolution'] (built before the "
            "clustering.resolution block existed); re-run cluster_network.",
        )
    if json.dumps(stored, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(
            f"{consumer}: the network was clustered with clustering.resolution {stored}, but this rule "
            f"resolves {expected}; re-run cluster_network.",
        )
    return dict(stored)


def resolution_text(resolution: Resolution) -> str:
    """The resolved block as the text of the stamp and of the record ``cluster_network`` writes."""
    import yaml

    return yaml.safe_dump(resolution.to_dict(), sort_keys=True)


def stamp_file(path: str | Path, text: str, record: str | Path) -> str:
    """The file that stands for the resolved block among the inputs of ``cluster_network``.

    ``record`` is the file ``cluster_network`` writes next to the clustered
    network: the block that network was built with. ``path`` names the stamp;
    the returned path has a hash of ``text`` before the extension, so every
    block has a stamp file of its own.

    - The network was built with this block (``record`` holds ``text``) and the
      stamp of the block exists: the stamp is returned untouched. It is older
      than the network, so nothing is due.
    - Otherwise (never built, built with another block, or the stamp is gone):
      the stamp of this block is written anew and returned. It is newer than
      the network and is not the stamp the network was built from, so
      ``cluster_network`` and what follows it are due, also under
      ``--rerun-triggers mtime``. (Snakemake does not count a rewritten input
      whose content is what the last build of the outputs read, so writing
      the stamp of the built block again, e.g. after it was deleted, changes
      nothing.)

    This is called while the DAG is built, by every Snakemake invocation: dry
    runs, ``--dag``, ``--report``, a run that the directory lock then refuses.
    None of them can make a finished run stale, because none touches the record
    or the stamp of the block the run was built with.
    """
    root, ext = os.path.splitext(str(path))
    stamp = f"{root}.{hashlib.sha1(text.encode()).hexdigest()[:10]}{ext}"
    try:
        built_with = Path(record).read_text()
    except OSError:
        built_with = None
    if built_with == text and os.path.exists(stamp):
        return stamp
    Path(stamp).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{stamp}.{os.getpid()}.tmp")  # two invocations may build the DAG at once
    tmp.write_text(text)
    tmp.replace(stamp)
    return stamp
