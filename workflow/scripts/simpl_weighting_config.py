"""Parse-time checks and settings for resource-quality simpl clustering.

``clustering.simplify_network.weighting_strategy: resource`` replaces the
population k-means at the ``{simpl}`` stage with a resource-quality partition
(``resource_clustering.py``): regions are allocated to each
``(country, sub_network)`` group by a weight blending each renewable carrier's
potential energy with population, and placed by Ward HAC on the substations'
daily capacity-factor profiles.

The clustering carriers are DERIVED, never listed: every carrier in
``electricity.renewable_carriers`` except ``hydro``, i.e. every carrier that
gets a ``build_renewable_profiles`` output. A carrier the resource path cannot
serve (no GODEEEP CF file for the clustering year, no NREL exclusion artifact)
is a parse-time error, never a silent drop.

The CF file the clustering reads is, by default, the one the run's own
renewable profiles read for the first planning horizon (same GODEEEP scenario
and year), so the feature needs no file the run does not already retrieve.
Setting ``resource_weighting.base_weather_year`` instead pins the clustering to
the GODEEEP *historical* file of that year, whatever the run's weather year;
that file must be declared by an active ``godeeep_cf_registry`` source.

Called from ``workflow/rules/common.smk`` at snakemake parse time. It is
stdlib-only (plus the stdlib-only ``godeeep_cf_registry``) so it stays cheap to
import from the Snakefile.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from godeeep_cf_registry import (
    GODEEEP_TECHNOLOGIES,
    CfNotAvailableError,
    cf_filename,
    godeeep_tech_spec,
    resolve_cf,
    resolve_scenario,
    resolve_weather_year,
)

__all__ = [
    "NREL_ARTIFACT_PATTERN",
    "RESOURCE_WEIGHTING_DEFAULTS",
    "cf_request_config",
    "is_offshore",
    "nrel_artifact_name",
    "resource_carriers",
    "resource_cf_year",
    "resource_input_tag",
    "resource_weighting_enabled",
    "resource_weighting_settings",
    "substation_resource_paths",
    "validate_simpl_resource_weighting",
]

#: Defaults of ``clustering.simplify_network.resource_weighting``; the same
#: values ship in ``config.default.yaml``. Used when a config does not layer
#: config.default.yaml or omits a key.
RESOURCE_WEIGHTING_DEFAULTS: dict = {
    "base_weather_year": None,  # None: the run's own CF file (first planning horizon)
    "resource_share": 0.8,
    "offshore_share": 0.1,
    "partition": "hac",
    "cf_resolution": "daily",
    "connectivity": "polygon",
    "polygon_buffer_m": 1000,
    "cf_feature_km": 10,
}

#: Wildcard constraint of ``rule retrieve_nrel_exclusion_artifact``
#: (``workflow/rules/retrieve.smk``). A test pins the two strings together.
NREL_ARTIFACT_PATTERN = r"(avail|caps)_(solar|onwind|offwind|offwind_floating)_(reference|limited|open)(_cec|_boem)?"


def _get(config: Mapping, *keys, default=None):
    node = config
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


def resource_weighting_enabled(config: Mapping) -> bool:
    """Whether ``simplify_network.weighting_strategy`` is ``resource``."""
    return _get(config, "clustering", "simplify_network", "weighting_strategy") == "resource"


def resource_weighting_settings(config: Mapping) -> dict:
    """The ``resource_weighting`` block merged over :data:`RESOURCE_WEIGHTING_DEFAULTS`."""
    block = _get(config, "clustering", "simplify_network", "resource_weighting", default=None) or {}
    return {**RESOURCE_WEIGHTING_DEFAULTS, **dict(block)}


def resource_carriers(config: Mapping) -> list[str]:
    """Clustering carriers: ``electricity.renewable_carriers`` minus ``hydro``, in config order.

    Exactly the set ``rule add_electricity`` requests profiles for. There is no
    override key, so the regions cannot follow a resource the model lacks.
    """
    carriers = _get(config, "electricity", "renewable_carriers", default=None) or []
    return [str(c) for c in carriers if str(c) != "hydro"]


def is_offshore(carrier: str) -> bool:
    """Offshore carriers (``offwind``, ``offwind_floating``) share ``offshore_share``."""
    return carrier.startswith("offwind")


def _first_planning_horizon(config: Mapping):
    horizons = _get(config, "scenario", "planning_horizons", default=None)
    if isinstance(horizons, list | tuple) and horizons:
        return horizons[0]
    return None


def resource_cf_year(config: Mapping) -> tuple[str, int]:
    """``(scenario, year)`` of the GODEEEP CF file the simpl clustering reads.

    With ``resource_weighting.base_weather_year`` unset (the default) this is
    the run's own CF file for the first planning horizon: the scenario of
    ``renewable_scenarios`` and the year ``godeeep_cf_registry.resolve_weather_year``
    gives (``renewable_weather_years[0]`` for ``historical``, the first planning
    horizon for a future scenario). With an integer it is
    ``("historical", base_weather_year)``.

    Raises ValueError when the run's scenario or year cannot be resolved.
    """
    base = resource_weighting_settings(config)["base_weather_year"]
    if base is not None:
        return "historical", int(base)
    scenario = resolve_scenario(config)
    return scenario, resolve_weather_year(config, _first_planning_horizon(config))


def cf_request_config(config: Mapping, scenario: str, year: int) -> Mapping:
    """The config a GODEEEP CF request ``(scenario, year)`` is resolved against.

    ``rule retrieve_godeeep_cf`` resolves every request from the config, which
    names one historical year (``renewable_weather_years[0]``). A pinned
    ``resource_weighting.base_weather_year`` asks for the historical file of
    another year; that request alone resolves as if the config named its year.
    Every other request gets ``config`` back unchanged, so a config that has
    drifted from the DAG keeps failing loudly.
    """
    if not resource_weighting_enabled(config) or scenario != "historical":
        return config
    base = resource_weighting_settings(config)["base_weather_year"]
    if base is None:
        return config
    try:
        if int(base) != int(year):
            return config
    except (TypeError, ValueError):
        return config
    return {**config, "renewable_scenarios": ["historical"], "renewable_weather_years": [int(year)]}


def nrel_artifact_name(kind: str, technology: str, config: Mapping) -> str | None:
    """Base name ``{kind}_{tech}_{access}{_cec}{_boem}`` of an NREL exclusion artifact.

    ``kind`` is ``avail`` or ``caps``. Returns None when
    ``renewable_land_access`` is unset. Same naming as
    ``build_electricity.smk:nrel_exclusion_path``, which builds on it.
    """
    access = config.get("renewable_land_access")
    if not access:
        return None
    cec = "_cec" if config.get("apply_cec_basescreen") and technology in ("onwind", "solar") else ""
    boem = "_boem" if config.get("apply_boem_osw") and technology.startswith("offwind") else ""
    return f"{kind}_{technology}_{access}{cec}{boem}"


def resource_input_tag(config: Mapping) -> str:
    """Name tag of the ``build_substation_resource_potential`` outputs: every CF input in it.

    ``{scenario}{year}`` of :func:`resource_cf_year`, the GODEEEP wind hub
    height when a clustering carrier is wind (``_125m``), and the NREL
    land-access variant of the artifacts (``_reference``, plus ``_cec`` /
    ``_boem`` when an overlay applies to a clustering carrier), e.g.
    ``historical2013_125m_reference``. A changed CF input then gives a new file
    name, so ``--forcerun cluster_resources`` never reuses a stale file under
    ``--rerun-triggers mtime``.
    """
    scenario, year = resource_cf_year(config)
    carriers = resource_carriers(config)
    heights = sorted({godeeep_tech_spec(c, config).wind_height for c in carriers} - {""})
    names = [nrel_artifact_name("avail", c, config) or "" for c in carriers]
    access = str(config.get("renewable_land_access") or "none")
    cec = "_cec" if any(n.endswith("_cec") for n in names) else ""
    boem = "_boem" if any(n.endswith("_boem") for n in names) else ""
    return f"{scenario}{year}{''.join(heights)}_{access}{cec}{boem}"


def substation_resource_paths(config: Mapping, data_dir: str = "data/") -> dict[str, str]:
    """Inputs of rule ``build_substation_resource_potential`` per derived carrier ``c``.

    ``godeeep_cf_<c>`` is the GODEEEP file of :func:`resource_cf_year`; it
    never depends on a planning-horizon wildcard, so the simpl busmap is one
    file for every horizon. ``nrel_avail_<c>`` / ``nrel_caps_<c>`` follow
    :func:`nrel_artifact_name` (empty when ``renewable_land_access`` is unset).
    """
    scenario, year = resource_cf_year(config)
    paths: dict[str, str] = {}
    for carrier in resource_carriers(config):
        spec = godeeep_tech_spec(carrier, config)
        filename = cf_filename(spec.technology, spec.wind_height, scenario, year)
        paths[f"godeeep_cf_{carrier}"] = f"{data_dir}godeeep/{scenario}/{filename}"
        for kind in ("avail", "caps"):
            name = nrel_artifact_name(kind, carrier, config)
            paths[f"nrel_{kind}_{carrier}"] = f"{data_dir}nrel_exclusion/derived/{name}.nc" if name else []
    return paths


def _check_registry(config: Mapping, carriers, year: int, problems: list[str]) -> None:
    """A pinned base year: every carrier's historical file resolves to an active source."""
    request = {**config, "renewable_scenarios": ["historical"], "renewable_weather_years": [year]}
    for carrier in carriers:
        try:
            resolve_cf(request, carrier)
        except (CfNotAvailableError, ValueError) as exc:
            problems.append(
                f"carrier {carrier!r}: no GODEEEP historical CF file for base_weather_year {year}. "
                f"Unset resource_weighting.base_weather_year to cluster on the run's own CF file, "
                f"remove {carrier!r} from electricity.renewable_carriers, or declare the file in "
                f"godeeep_cf_registry. Registry: {exc}",
            )


def validate_simpl_resource_weighting(config: Mapping) -> None:
    """Raise one ValueError listing every problem with the resource simpl weighting.

    A no-op unless ``clustering.simplify_network.weighting_strategy`` is
    ``resource``. Checks: 1. ``algorithm`` is not ``modularity``; 2. GODEEEP
    CFs and ``renewable_land_access``; 3. a pinned ``base_weather_year`` is an
    integer whose historical file every carrier can retrieve (unset, the run's
    own CF file is used, which ``validate_godeeep_cf_config`` already checks);
    4. every carrier is GODEEEP-backed and the set is not empty; 5. every
    carrier's NREL artifact names match the retrieve rule's wildcard; 6.
    ``kmeans`` with a CF feature needs the ReEDS transport model.
    """
    if not resource_weighting_enabled(config):
        return
    problems: list[str] = []
    rw = resource_weighting_settings(config)
    carriers = resource_carriers(config)
    remedy = "remove it from electricity.renewable_carriers or supply the file"

    if _get(config, "clustering", "simplify_network", "algorithm") == "modularity":
        problems.append(
            "simplify_network.algorithm is 'modularity', but weighting_strategy 'resource' ignores "
            "algorithm and partitions with resource_weighting.partition; set algorithm: kmeans.",
        )

    if _get(config, "renewable", "dataset") != "godeeep":
        problems.append(
            f"weighting_strategy 'resource' needs renewable.dataset: godeeep "
            f"(got {_get(config, 'renewable', 'dataset')!r}).",
        )
    if not config.get("renewable_land_access"):
        problems.append("weighting_strategy 'resource' needs renewable_land_access (NREL caps and availability).")

    year = None
    if rw["base_weather_year"] is not None:
        try:
            year = int(rw["base_weather_year"])
        except (TypeError, ValueError):
            problems.append(
                f"resource_weighting.base_weather_year must be an integer or null, got {rw['base_weather_year']!r}.",
            )

    if not carriers:
        problems.append(
            "weighting_strategy 'resource' found no clustering carriers: electricity.renewable_carriers "
            "lists no profiled renewable (everything but hydro).",
        )
    backed = []
    for carrier in carriers:
        if carrier not in GODEEEP_TECHNOLOGIES:
            problems.append(
                f"carrier {carrier!r} has no GODEEEP CF source (known: {list(GODEEEP_TECHNOLOGIES)}); {remedy}.",
            )
        else:
            backed.append(carrier)

    if year is not None and backed:
        _check_registry(config, backed, year, problems)

    pattern = re.compile(NREL_ARTIFACT_PATTERN)
    if config.get("renewable_land_access"):
        for carrier in carriers:
            for kind in ("caps", "avail"):
                name = nrel_artifact_name(kind, carrier, config)
                if name is None or not pattern.fullmatch(name):
                    problems.append(
                        f"carrier {carrier!r}: NREL artifact {name!r} is not one rule "
                        f"retrieve_nrel_exclusion_artifact can fetch ({NREL_ARTIFACT_PATTERN}); {remedy}.",
                    )

    if (
        rw.get("partition") == "kmeans"
        and float(rw.get("cf_feature_km") or 0) > 0
        and _get(config, "model_topology", "transmission_network") != "reeds"
    ):
        problems.append(
            "resource_weighting.partition 'kmeans' with cf_feature_km > 0 fragments simpl regions; it is "
            "only allowed with model_topology.transmission_network: reeds (the TAMU network uses distances "
            "between simpl buses). Use partition: hac or cf_feature_km: 0.",
        )

    if problems:
        raise ValueError(
            "Invalid clustering.simplify_network resource weighting:\n" + "\n".join(f"  - {p}" for p in problems),
        )
