# By PyPSA-USA Authors

import copy
import hashlib
import logging
import re
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import requests
import yaml
from snakemake.utils import update_config
from tax_credits import has_tax_credit_overrides, resolve_tax_credits, year_from_cost_file

# pandas 3 infers `str` dtype for string data; pypsa (until 2.0) converts
# network frames back to numpy object dtype on import. Pin the legacy
# behavior explicitly so every script that imports _helpers is consistent
# and the per-import FutureWarning is silenced.
# Guarded because this module is also imported at DAG-construction time by
# rules/common.smk, which runs under the snakemake launcher's interpreter --
# that may still carry pypsa <1.0, where `pypsa.options` does not exist.
if hasattr(pypsa, "options"):
    pypsa.options.api.legacy_string_dtype = True

REGION_COLS = ["geometry", "name", "x", "y", "country"]

logger = logging.getLogger(__name__)


def _derive_geojson_plot_path(geojson_path: str) -> str | None:
    """Map a geospatial resources path to its results-folder plot path.

    Convention:
      resources/<RDIR>/geospatial/<interconnect>/<name>.geojson
      → results/<RDIR>/<interconnect>/geospatial/<name>.png
    """
    parts = list(Path(geojson_path).parts)
    if "resources" not in parts or "geospatial" not in parts:
        return None
    res_i = parts.index("resources")
    geo_i = parts.index("geospatial", res_i)
    if geo_i + 1 >= len(parts) - 1:
        return None
    rdir = parts[res_i + 1 : geo_i]
    interconnect = parts[geo_i + 1]
    name = Path(parts[-1]).stem
    return str(Path("results", *rdir, interconnect, "geospatial", f"{name}.png"))


def plot_geojson(
    geojson_path: str,
    plot_path: str | None = None,
    title: str | None = None,
    color: str = "lightgray",
    edgecolor: str = "black",
) -> str | None:
    """Render a quick overview PNG for a geojson file.

    If ``plot_path`` is None, derive it from the standard layout
    (see :func:`_derive_geojson_plot_path`). Silently skips when the
    path cannot be derived or the file is missing/unreadable, so callers
    can treat plotting as best-effort instrumentation.
    """
    import geopandas as gpd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if plot_path is None:
        plot_path = _derive_geojson_plot_path(geojson_path)
        if plot_path is None:
            logger.warning("plot_geojson: cannot derive plot path for %s", geojson_path)
            return None

    try:
        gdf = gpd.read_file(geojson_path)
    except Exception as e:
        logger.warning("plot_geojson: failed to read %s: %s", geojson_path, e)
        return None

    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 10))
    if not gdf.empty:
        gdf.plot(ax=ax, color=color, edgecolor=edgecolor, linewidth=0.3)
    ax.set_title(title or Path(geojson_path).stem)
    ax.set_axis_off()
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def configure_logging(snakemake, skip_handlers=False):
    """
    Configure the basic behaviour for the logging module.

    Note: Must only be called once from the __main__ section of a script.

    The setup includes printing log messages to STDERR and to a log file defined
    by either (in priority order): snakemake.log.python, snakemake.log[0] or "logs/{rulename}.log".
    Additional keywords from logging.basicConfig are accepted via the snakemake configuration
    file under snakemake.config.logging.

    Parameters
    ----------
    snakemake : snakemake object
        Your snakemake object containing a snakemake.config and snakemake.log.
    skip_handlers : True | False (default)
        Do (not) skip the default handlers created for redirecting output to STDERR and file.
    """
    kwargs = snakemake.config.get("logging", dict()).copy()
    kwargs.setdefault("level", "INFO")

    if skip_handlers is False:
        fallback_path = Path(__file__).parent.joinpath(
            "..",
            "logs",
            f"{snakemake.rule}.log",
        )
        logfile = snakemake.log.get(
            "python",
            snakemake.log[0] if snakemake.log else fallback_path,
        )
        kwargs.update(
            {
                "handlers": [
                    # Prefer the 'python' log, otherwise take the first log for each
                    # Snakemake rule
                    logging.FileHandler(logfile),
                    logging.StreamHandler(),
                ],
            },
        )
    logging.basicConfig(**kwargs)


def log_network_schema(
    n: "pypsa.Network",
    stage: str,
    baseline: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Log column schema of each PyPSA component on a network.

    Call at script entry (stage="entry") right after pypsa.Network(...).
    Capture the return value and pass it as baseline= to a later call
    at script exit (stage="exit") right before export_to_netcdf — this
    emits row-count and column-set deltas instead of full column lists.

    Empty components are skipped. Column lists are sorted for stable
    output. Logging only — no asserts, no behavior change.

    Returns
    -------
    dict[str, dict]
        Mapping of component name -> {"cols": [...], "rows": int}.
        Pass this back as baseline= on the matching exit call.
    """
    snapshot: dict[str, dict] = {}
    for component in n.components:
        df = component.static
        if df.empty:
            continue
        snapshot[component.name] = {
            "cols": sorted(df.columns.tolist()),
            "rows": len(df),
        }

    if baseline is None:
        for name, info in snapshot.items():
            logger.info(
                "[schema %s] %s: %d rows, %d cols: %s",
                stage,
                name,
                info["rows"],
                len(info["cols"]),
                info["cols"],
            )
        return snapshot

    for name, info in snapshot.items():
        base = baseline.get(name, {"cols": [], "rows": 0})
        added = sorted(set(info["cols"]) - set(base["cols"]))
        removed = sorted(set(base["cols"]) - set(info["cols"]))
        if info["rows"] != base["rows"]:
            logger.info(
                "[schema %s] %s: %d -> %d rows",
                stage,
                name,
                base["rows"],
                info["rows"],
            )
        if added or removed:
            logger.info(
                "[schema %s] %s: +cols=%s, -cols=%s",
                stage,
                name,
                added,
                removed,
            )
    return snapshot


def calculate_annuity(n, r):
    """
    Calculate the annuity factor for an asset with lifetime n years and.

    discount rate of r, e.g. annuity(20, 0.05) * 20 = 1.6
    """
    if isinstance(r, pd.Series):
        return pd.Series(1 / n, index=r.index).where(
            r == 0,
            r / (1.0 - 1.0 / (1.0 + r) ** n),
        )
    elif r > 0:
        return r / (1.0 - 1.0 / (1.0 + r) ** n)
    else:
        return 1 / n


def ccs_capture_rate(name: str) -> float | None:
    """
    Share of the CO2 a carbon-capture carrier captures, read from its name.

    0.95 for ``CCGT-95CCS``, and for a component named after it
    (``p1 CCGT-95CCS_2030``). None for a name without carbon capture.
    """
    match = re.search(r"-(\d+)CCS", name)
    return int(match.group(1)) / 100 if match else None


def ccs_co2_emissions(carrier: str, base_emissions: float) -> float:
    """
    CO2 a carbon-capture carrier still emits, given the emissions of its base technology.

    Same unit as ``base_emissions`` (tCO2 per MWh of fuel in the cost table).
    """
    capture_rate = ccs_capture_rate(carrier)
    if capture_rate is None:
        raise ValueError(f"'{carrier}' names no carbon capture level, e.g. CCGT-95CCS")
    return (1 - capture_rate) * base_emissions


#: The component lists of ``electricity: extendable_carriers``
COMPONENTS_WITH_CARRIERS = ("Generator", "StorageUnit", "Store", "Link")


def check_extendable_carriers(extendable_carriers: dict) -> list[str]:
    """
    Messages for carriers of ``electricity: extendable_carriers`` listed where they have no effect.

    Each list is read by different code, which skips what it does not know
    without saying so: ``StorageUnit`` takes the battery and pumped hydro
    carriers of the cost table, ``Generator`` everything else, and ``Store`` and
    ``Link`` add nothing to the electricity network. An empty list means the
    config is fine.
    """
    from constants import ATB_TECH_MAPPER

    storage = sorted(
        (carrier for carrier in ATB_TECH_MAPPER if carrier.endswith(("hr_battery_storage", "hr_PHS"))),
        key=lambda carrier: (carrier.split("hr_")[1], int(carrier.split("hr_")[0])),
    )
    listed = {component: list(extendable_carriers.get(component) or []) for component in COMPONENTS_WITH_CARRIERS}
    key = "electricity.extendable_carriers"
    messages = []

    not_storage = [carrier for carrier in listed["StorageUnit"] if carrier not in storage]
    if not_storage:
        messages.append(
            f"{key}.StorageUnit: {not_storage} are not storage carriers and are ignored. "
            f"StorageUnit takes {storage}; other technologies go under Generator.",
        )
    misplaced = [carrier for carrier in listed["Generator"] if carrier in storage]
    if misplaced:
        messages.append(
            f"{key}.Generator: {misplaced} are storage carriers and would be built as generators. "
            "List them under StorageUnit.",
        )
    for component in ("Store", "Link"):
        if listed[component]:
            messages.append(
                f"{key}.{component}: {listed[component]} add no components to the network; "
                "no rule builds extendable carriers from this list.",
            )
    return messages


def load_costs(tech_costs: str, costs_config: dict | None = None, year: int | None = None) -> pd.DataFrame:
    """Load tech costs and select the configured ATB scenario/model_case per carrier.

    The CSV emitted by ``build_cost_data`` carries every (atb_scenario, atb_model_case)
    combination plus scenario-independent rows (EGS, sector_costs CSVs) where those
    columns are NA. ``costs_config["atb"]`` provides global defaults
    (``scenario``, ``model_case``) and an optional per-carrier ``overrides`` map. If the
    file predates these columns, the data is pivoted as-is. A configured
    (scenario, model_case) the file does not carry raises instead of selecting nothing.

    ``costs_config["itc_modifier"]`` / ``["ptc_modifier"]`` then override the tax
    credits of the selected cases (:func:`tax_credits.resolve_tax_credits`) for the
    build ``year``, which defaults to the year in the ``costs_{year}.csv`` file name.
    """
    df = pd.read_csv(tech_costs)
    if year is None:
        year = year_from_cost_file(tech_costs)

    if "atb_scenario" not in df.columns or "atb_model_case" not in df.columns:
        costs = df.pivot(index="pypsa-name", columns="parameter", values="value").fillna(0)
        if has_tax_credit_overrides(costs_config):
            costs = resolve_tax_credits(costs, costs_config, year)
        return costs

    atb_cfg = (costs_config or {}).get("atb") or {}
    default_scenario = atb_cfg.get("scenario", "Moderate")
    default_case = atb_cfg.get("model_case", "R&D + TC")
    overrides = atb_cfg.get("overrides") or {}

    has_scenario = df["atb_scenario"].notna() & df["atb_model_case"].notna()
    atb_rows = df[has_scenario].copy()
    static_rows = df[~has_scenario].copy()

    carriers = atb_rows["pypsa-name"].unique()
    scenario_map = {c: (overrides.get(c) or {}).get("scenario", default_scenario) for c in carriers}
    case_map = {c: (overrides.get(c) or {}).get("model_case", default_case) for c in carriers}

    # An unpublished slice (e.g. the 2024 ATB's "Market") would select no rows, and
    # the carriers would silently drop out of the cost table.
    available = set(zip(atb_rows["atb_scenario"], atb_rows["atb_model_case"]))
    unknown = {(scenario_map[c], case_map[c]) for c in carriers} - available
    if unknown:
        raise ValueError(
            f"costs.atb selects (scenario, model_case) {sorted(unknown)}, which {tech_costs} "
            f"does not carry. Available: {sorted(available)}.",
        )

    selected = atb_rows[
        (atb_rows["atb_scenario"] == atb_rows["pypsa-name"].map(scenario_map))
        & (atb_rows["atb_model_case"] == atb_rows["pypsa-name"].map(case_map))
    ]

    combined = pd.concat(
        [
            selected[["pypsa-name", "parameter", "value"]],
            static_rows[["pypsa-name", "parameter", "value"]],
        ],
        ignore_index=True,
    )
    combined = combined.drop_duplicates(subset=["pypsa-name", "parameter"], keep="first")
    costs = combined.pivot(index="pypsa-name", columns="parameter", values="value").fillna(0)
    if has_tax_credit_overrides(costs_config):
        costs = resolve_tax_credits(costs, costs_config, year)
    return costs


def is_transport_model(transmission_network):
    match transmission_network:
        case "reeds":
            return True
        # 'tamu' and 'hifld' are both line-preserving power-flow models and
        # differ only in where the base grid comes from (BE's synthetic grid
        # vs. one rebuilt from HIFLD in build_hifld_grid)
        case "tamu" | "hifld":
            return False
        case _:
            return ValueError(
                "transmission network not specified correctly. Check config",
            )


def update_p_nom_max(n):
    # if extendable carriers (solar/onwind/...) have capacity >= 0,
    # e.g. existing assets from the OPSD project are included to the network,
    # the installed capacity might exceed the expansion limit.
    # Hence, we update the assumptions.

    n.generators.p_nom_max = n.generators[["p_nom_min", "p_nom_max"]].max(axis=1)


def progress_retrieve(url, file):
    import urllib.request

    from progressbar import ProgressBar

    pbar = ProgressBar(0, 100)

    def dlProgress(count, block_size, total_size):
        # The last block overshoots the file size, which for a small file reads
        # as more than 100%; an unknown size (no Content-Length) is -1.
        if total_size > 0:
            pbar.update(min(100, int(count * block_size * 100 / total_size)))

    urllib.request.urlretrieve(url, file, reporthook=dlProgress)


def export_network_for_gis_mapping(n, output_path):
    # Creating GIS Table for Mapping Lines in QGIS
    lines_gis = n.lines.copy()
    lines_gis["latitude1"] = n.buses.loc[lines_gis.bus0].y.values
    lines_gis["longitude1"] = n.buses.loc[lines_gis.bus0].x.values
    lines_gis["latitude2"] = n.buses.loc[lines_gis.bus1].y.values
    lines_gis["longitude2"] = n.buses.loc[lines_gis.bus1].x.values
    lines_gis["v_nom"] = n.buses.loc[lines_gis.bus0].v_nom.values
    lines_gis["wkt_geom"] = (
        "LINESTRING ("
        + lines_gis.longitude1.astype(str)
        + " "
        + lines_gis.latitude1.astype(str)
        + ", "
        + lines_gis.longitude2.astype(str)
        + " "
        + lines_gis.latitude2.astype(str)
        + ")"
    )

    lines_gis.to_csv(output_path + "_lines_GIS.csv")

    # Creating GIS Table for Mapping Buses in QGIS
    buses_gis = n.buses.copy()
    buses_gis.to_csv(output_path + "_buses_GIS.csv")


def mock_snakemake(rulename, **wildcards):
    """
    Function is expected to be executed from the 'scripts'-directory of '
    the snakemake project. It returns a snakemake.script.Snakemake object,
    based on the Snakefile.

    If a rule has wildcards, you have to specify them in **wildcards.

    Parameters
    ----------
    rulename: str
        name of the rule for which the snakemake object should be generated
    **wildcards:
        keyword arguments fixing the wildcards. Only necessary if wildcards are
        needed.
    """
    import os

    import snakemake as sm
    from packaging.version import Version, parse
    from pypsa.definitions.structures import Dict
    from snakemake.script import Snakemake

    script_dir = Path(__file__).parent.resolve()
    assert Path.cwd().resolve() == script_dir, (
        f"mock_snakemake has to be run from the repository scripts directory {script_dir}"
    )
    os.chdir(script_dir.parent)
    for p in sm.SNAKEFILE_CHOICES:
        if os.path.exists(p):
            snakefile = p
            break
    kwargs = dict(rerun_triggers=[]) if parse(sm.__version__) > Version("7.7.0") else {}
    workflow = sm.Workflow(snakefile, overwrite_configfiles=[], **kwargs)
    workflow.include(snakefile)
    workflow.global_resources = {}
    rule = workflow.get_rule(rulename)
    dag = sm.dag.DAG(workflow, rules=[rule])
    wc = Dict(wildcards)
    job = sm.jobs.Job(rule, dag, wc)

    def make_accessable(*ios):
        for io in ios:
            for i in range(len(io)):
                io[i] = os.path.abspath(io[i])

    make_accessable(job.input, job.output, job.log)
    snakemake = Snakemake(
        job.input,
        job.output,
        job.params,
        job.wildcards,
        job.threads,
        job.resources,
        job.log,
        job.dag.workflow.config,
        job.rule.name,
        None,
    )
    # create log and output dir if not existent
    for path in list(snakemake.log) + list(snakemake.output):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    os.chdir(script_dir)
    return snakemake


def validate_checksum(file_path, zenodo_url=None, checksum=None):
    """
    Validate file checksum against provided or Zenodo-retrieved checksum.
    Calculates the hash of a file using 64KB chunks. Compares it against a
    given checksum or one from a Zenodo URL.

    Parameters
    ----------
    file_path : str
        Path to the file for checksum validation.
    zenodo_url : str, optional
        URL of the file on Zenodo to fetch the checksum.
    checksum : str, optional
        Checksum (format 'hash_type:checksum_value') for validation.

    Raises
    ------
    AssertionError
        If the checksum does not match, or if neither `checksum` nor `zenodo_url` is provided.


    Examples
    --------
    >>> validate_checksum("/path/to/file", checksum="md5:abc123...")
    >>> validate_checksum(
    ...     "/path/to/file",
    ...     zenodo_url="https://zenodo.org/record/12345/files/example.txt",
    ... )

    If the checksum is invalid, an AssertionError will be raised.
    """
    assert checksum or zenodo_url, "Either checksum or zenodo_url must be provided"
    if zenodo_url:
        checksum = get_checksum_from_zenodo(zenodo_url)
    hash_type, checksum = checksum.split(":")
    hasher = hashlib.new(hash_type)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):  # 64kb chunks
            hasher.update(chunk)
    calculated_checksum = hasher.hexdigest()
    assert calculated_checksum == checksum, (
        "Checksum is invalid. This may be due to an incomplete download. Delete the file and re-execute the rule."
    )


def get_checksum_from_zenodo(file_url):
    parts = file_url.split("/")
    record_id = parts[parts.index("record") + 1]
    filename = parts[-1]

    response = requests.get(f"https://zenodo.org/api/records/{record_id}", timeout=30)
    response.raise_for_status()
    data = response.json()

    for file in data["files"]:
        if file["key"] == filename:
            return file["checksum"]
    return None


### Config Related Helpers ###


def set_scenario_config(snakemake):
    scenario = snakemake.config["run"].get("scenarios", {})
    if scenario.get("enable") and "run" in snakemake.wildcards.keys():
        try:
            with open(scenario["file"]) as f:
                scenario_config = yaml.safe_load(f)
        except FileNotFoundError:
            # fallback for mock_snakemake
            script_dir = Path(__file__).parent.resolve()
            root_dir = script_dir.parent
            with open(root_dir / scenario["file"]) as f:
                scenario_config = yaml.safe_load(f)
        update_config(snakemake.config, scenario_config[snakemake.wildcards.run])


def get_opt(opts, expr, flags=None):
    """
    Return the first option matching the regular expression.

    The regular expression is case-insensitive by default.
    """
    if flags is None:
        flags = re.IGNORECASE
    for o in opts:
        match = re.match(expr, o, flags=flags)
        if match:
            return match.group(0)
    return None


def find_opt(opts, expr):
    """Return if available the float after the expression."""
    for o in opts:
        if expr in o:
            m = re.findall(r"m?\d+(?:[\.p]\d+)?", o)
            if len(m) > 0:
                return True, float(m[-1].replace("p", ".").replace("m", "-"))
            else:
                return True, None
    return False, None


def update_config_from_wildcards(config, w, inplace=True):
    """Parses configuration settings from wildcards and updates the config."""
    from packaging.version import parse

    if not inplace:
        config = copy.deepcopy(config)

    if w.get("opts"):
        opts = w.opts.split("-")

        if nhours := get_opt(opts, r"^\d+(h|seg)$"):
            config["clustering"]["temporal"]["resolution_elec"] = nhours

        co2l_enable, co2l_value = find_opt(opts, "Co2L")
        if co2l_enable:
            config["electricity"]["co2limit_enable"] = True
            if "Co2L" in opts:
                # bare token: find_opt would otherwise read the "2" in the
                # token name as the factor
                co2l_value = None
            if co2l_value is not None:
                co2base = config["electricity"].get("co2base")
                if co2base is None:
                    raise ValueError(
                        "`Co2L<x>` scales `electricity: co2base` (tCO2/yr), which is "
                        "not set in any config layer; set it, or set "
                        "`electricity: co2limit` directly and use a bare `Co2L`.",
                    )
                config["electricity"]["co2limit"] = co2l_value * co2base

        gasl_enable, gasl_value = find_opt(opts, "CH4L")
        if gasl_enable:
            config["electricity"]["gaslimit_enable"] = True
            if "CH4L" in opts:
                gasl_value = None  # bare token: the "4" is part of the name
            if gasl_value is not None:
                config["electricity"]["gaslimit"] = gasl_value * 1e6

        if "Ept" in opts:
            config["costs"]["emission_prices"]["co2_monthly_prices"] = True

        ep_enable, ep_value = find_opt(opts, "Ep")
        if ep_enable:
            config["costs"]["emission_prices"]["enable"] = True
            if ep_value is not None:
                config["costs"]["emission_prices"]["co2"] = ep_value

        attr_lookup = {
            "p": "p_nom_max",
            "e": "e_nom_max",
            "c": "capital_cost",
            "m": "marginal_cost",
        }
        for o in opts:
            flags = ["+e", "+p", "+m", "+c"]
            if all(flag not in o for flag in flags):
                continue
            carrier, attr_factor = o.split("+")
            attr = attr_lookup[attr_factor[0]]
            factor = float(attr_factor[1:])
            if not isinstance(config["adjustments"]["electricity"], dict):
                config["adjustments"]["electricity"] = dict()
            update_config(
                config["adjustments"]["electricity"],
                {attr: {carrier: factor}},
            )

    if w.get("sector_opts"):
        opts = w.sector_opts.split("-")

        if "T" in opts:
            config["sector"]["transport"] = True

        if "H" in opts:
            config["sector"]["heating"] = True

        if "B" in opts:
            config["sector"]["biomass"] = True

        if "I" in opts:
            config["sector"]["industry"] = True

        if "A" in opts:
            config["sector"]["agriculture"] = True

        if "TCT" in opts:
            config["solving"]["constraints"]["TCT"] = True

        eq_value = get_opt(opts, r"^EQ+\d*\.?\d+(c|)")
        for o in opts:
            if eq_value is not None:
                config["solving"]["constraints"]["EQ"] = eq_value
            elif "EQ" in o:
                config["solving"]["constraints"]["EQ"] = True
            break

        if "BAU" in opts:
            config["solving"]["constraints"]["BAU"] = True

        if "SAFE" in opts:
            config["solving"]["constraints"]["SAFE"] = True

        if nhours := get_opt(opts, r"^\d+(h|sn|seg)$"):
            config["clustering"]["temporal"]["resolution_sector"] = nhours

        if "decentral" in opts:
            config["sector"]["electricity_transmission_grid"] = False

        if "noH2network" in opts:
            config["sector"]["H2_network"] = False

        if "nowasteheat" in opts:
            config["sector"]["use_fischer_tropsch_waste_heat"] = False
            config["sector"]["use_methanolisation_waste_heat"] = False
            config["sector"]["use_haber_bosch_waste_heat"] = False
            config["sector"]["use_methanation_waste_heat"] = False
            config["sector"]["use_fuel_cell_waste_heat"] = False
            config["sector"]["use_electrolysis_waste_heat"] = False

        if "nodistrict" in opts:
            config["sector"]["district_heating"]["progress"] = 0.0

        dg_enable, dg_factor = find_opt(opts, "dist")
        if dg_enable:
            config["sector"]["electricity_distribution_grid"] = True
            if dg_factor is not None:
                config["sector"]["electricity_distribution_grid_cost_factor"] = dg_factor

        if "biomasstransport" in opts:
            config["sector"]["biomass_transport"] = True

        _, maxext = find_opt(opts, "linemaxext")
        if maxext is not None:
            config["lines"]["max_extension"] = maxext * 1e3
            config["links"]["max_extension"] = maxext * 1e3

        _, co2l_value = find_opt(opts, "Co2L")
        if co2l_value is not None:
            config["co2_budget"] = float(co2l_value)

        if co2_distribution := get_opt(opts, r"^(cb)\d+(\.\d+)?(ex|be)$"):
            config["co2_budget"] = co2_distribution

        if co2_budget := get_opt(opts, r"^(cb)\d+(\.\d+)?$"):
            config["co2_budget"] = float(co2_budget[2:])

        attr_lookup = {
            "p": "p_nom_max",
            "e": "e_nom_max",
            "c": "capital_cost",
            "m": "marginal_cost",
        }
        for o in opts:
            flags = ["+e", "+p", "+m", "+c"]
            if all(flag not in o for flag in flags):
                continue
            carrier, attr_factor = o.split("+")
            attr = attr_lookup[attr_factor[0]]
            factor = float(attr_factor[1:])
            if not isinstance(config["adjustments"]["sector"], dict):
                config["adjustments"]["sector"] = dict()
            update_config(config["adjustments"]["sector"], {attr: {carrier: factor}})

        _, sdr_value = find_opt(opts, "sdr")
        if sdr_value is not None:
            config["costs"]["social_discountrate"] = sdr_value / 100

        _, seq_limit = find_opt(opts, "seq")
        if seq_limit is not None:
            config["sector"]["co2_sequestration_potential"] = seq_limit

        # any config option can be represented in wildcard
        for o in opts:
            if o.startswith("CF+"):
                infix = o.split("+")[1:]
                update_config(config, parse(infix))

    if not inplace:
        return config


def get_scenarios(run):
    scenario_config = run.get("scenarios", {})
    if run["name"] and scenario_config.get("enable"):
        fn = Path(scenario_config["file"])
        if fn.exists():
            scenarios = yaml.safe_load(fn.read_text())
            if run["name"] == "all":
                run["name"] = list(scenarios.keys())
            return scenarios
    return {}


def get_rdir(run):
    scenario_config = run.get("scenarios", {})
    if run["name"] and scenario_config.get("enable"):
        rdir = "{run}/"
    elif run["name"]:
        rdir = run["name"] + "/"
    else:
        rdir = ""

    prefix = run.get("prefix", "")
    if prefix:
        rdir = f"{prefix}/{rdir}"

    return rdir


def get_run_path(fn, dir, rdir, shared_resources):
    """
    Dynamically provide paths based on shared resources and filename.

    Use this function for snakemake rule inputs or outputs that should be
    optionally shared across runs or created individually for each run.

    Parameters
    ----------
    fn : str
        The filename for the path to be generated.
    dir : str
        The base directory.
    rdir : str
        Relative directory for non-shared resources.
    shared_resources : str or bool
        Specifies which resources should be shared.
        - If string is "base", special handling for shared "base" resources (see notes).
        - If random string other than "base", this folder is used instead of the `rdir` keyword.
        - If boolean, directly specifies if the resource is shared.

    Returns
    -------
    str
        Full path where the resource should be stored.

    Notes
    -----
    Special case for "base" allows no wildcards other than "technology", "year"
    and "scope" and excludes filenames starting with "networks/elec" or
    "add_electricity". All other resources are shared.
    """
    if shared_resources == "base":
        pattern = r"\{([^{}]+)\}"
        existing_wildcards = set(re.findall(pattern, fn))
        irrelevant_wildcards = {"technology", "year", "scope", "kind"}
        no_relevant_wildcards = not existing_wildcards - irrelevant_wildcards
        no_elec_rule = not fn.startswith("networks/elec") and not fn.startswith(
            "add_electricity",
        )
        is_shared = no_relevant_wildcards and no_elec_rule
        rdir = "" if is_shared else rdir
    elif isinstance(shared_resources, str):
        rdir = shared_resources + "/"
    elif isinstance(shared_resources, bool):
        rdir = "" if shared_resources else rdir
    else:
        raise ValueError(
            "shared_resources must be a boolean, str, or 'base' for special handling.",
        )

    return f"{dir}{rdir}{fn}"


def path_provider(dir, rdir, shared_resources):
    """
    Returns a partial function that dynamically provides paths based on shared
    resources and the filename.

    Returns
    -------
    partial function
        A partial function that takes a filename as input and
        returns the path to the file based on the shared_resources parameter.
    """
    return partial(get_run_path, dir=dir, rdir=rdir, shared_resources=shared_resources)


def get_snapshots(
    snapshots: dict[str, str],
    drop_leap_day: bool = True,
    freq: str = "h",
    **kwargs,
) -> pd.date_range:
    """
    Returns pandas DateTimeIndex potentially without leap days.

    Taken from PyPSA-Eur implementation
    """
    time = pd.date_range(freq=freq, **snapshots, **kwargs)
    if drop_leap_day and time.is_leap_year.any():
        time = time[~((time.month == 2) & (time.day == 29))]

    return time


def weather_year_hours(sns: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Return the hours of the weather year that the model snapshots ``sns`` read.

    The model calendar has no February 29 (see ``get_snapshots``), so a leap
    weather year is laid onto it by position: hour ``i`` of the model year reads
    hour ``i`` of the weather year. Weather-year February 29 takes the 1 March
    label, every later hour moves one day later, and weather-year 31 December is
    not used. The EER, SERVM and GODEEEP inputs are published this way, so every
    weather-driven input follows it and the same weather hour lands on the same
    snapshot everywhere.

    For a non-leap year this returns ``sns`` unchanged.
    """
    sns = pd.DatetimeIndex(sns)
    if ((sns.month == 2) & (sns.day == 29)).any():
        raise ValueError("Model snapshots carry no February 29; build them with get_snapshots.")
    after_leap_day = sns.is_leap_year & (sns.month > 2)
    return sns - pd.to_timedelta(after_leap_day.astype(int) * 24, unit="h")


def model_calendar_labels(time: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Return the model snapshot that reads each weather-year hour in ``time``.

    The inverse of :func:`weather_year_hours`, for inputs that come on the real
    calendar of their weather year (historical demand, the Breakthrough hydro
    profile). From February 29 of a leap year on, every hour takes the label one
    day later; the hours of 31 December of a leap year, which no snapshot
    reads, are ``NaT``. Hours of a non-leap year keep their label.
    """
    time = pd.DatetimeIndex(time)
    leap = time.is_leap_year
    from_leap_day = leap & ((time.month > 2) | ((time.month == 2) & (time.day == 29)))
    unused = leap & (time.month == 12) & (time.day == 31)
    labels = time + pd.to_timedelta(from_leap_day.astype(int) * 24, unit="h")
    return labels.where(~unused)


def lay_on_model_calendar(df):
    """
    Relabel a pandas object indexed by weather-year hours onto the model calendar.

    Rows are relabelled with :func:`model_calendar_labels`, and the rows of
    31 December of a leap year, which no snapshot reads, are dropped. The index
    name is kept.
    """
    labels = model_calendar_labels(pd.DatetimeIndex(df.index))
    used = labels.notna()
    out = df[used].copy()
    out.index = labels[used].rename(df.index.name)
    return out


def label_with_snapshots(ds, sns: pd.DatetimeIndex):
    """
    Label the ``time`` axis of ``ds`` with the model snapshots ``sns``.

    ``ds`` holds, in order, the weather-year hours that ``sns`` read
    (``ds.sel(time=weather_year_hours(sns))``, or anything computed from it).
    """
    sns = pd.DatetimeIndex(sns)
    return ds.assign_coords(time=sns.to_numpy().astype(ds["time"].dtype))


def select_weather_hours(ds, sns: pd.DatetimeIndex):
    """
    Select the weather-year hours that ``sns`` read from ``ds``, labelled with ``sns``.

    ``ds`` is an xarray object with a ``time`` dimension on the weather-year
    calendar (a cutout, for example). The mapping is the one of
    :func:`weather_year_hours`.

    Anything that depends on the true date of each hour (the sun position
    atlite computes from the time axis, for example) must be derived before the
    relabelling: select with ``ds.sel(time=weather_year_hours(sns))``, compute,
    then call :func:`label_with_snapshots` on the result.
    """
    sns = pd.DatetimeIndex(sns)
    return label_with_snapshots(ds.sel(time=weather_year_hours(sns)), sns)


#: Attribute stamped on every output built from a cutout or a CF file. It names
#: the rule that laid the weather year onto the model snapshots, so a reader can
#: tell a file built on the current rule from one built before it.
WEATHER_CALENDAR_ATTR = "weather_calendar"
#: The rule of :func:`weather_year_hours`.
WEATHER_CALENDAR_RULE = "positional"


def stamp_weather_calendar(ds):
    """Record on ``ds`` that it follows :func:`weather_year_hours` (see ``WEATHER_CALENDAR_ATTR``)."""
    ds.attrs[WEATHER_CALENDAR_ATTR] = WEATHER_CALENDAR_RULE
    return ds


def check_weather_calendar(ds, name: str) -> None:
    """
    Raise if ``ds`` holds a leap weather year laid onto the snapshots by another rule.

    Outputs built before :func:`weather_year_hours` dropped February 29 by
    date, which reads every hour from 1 March on one day later than the current
    rule does. Such a file carries no ``WEATHER_CALENDAR_ATTR`` stamp, and
    Snakemake does not rebuild it when only the script changed and the run uses
    ``--rerun-triggers mtime`` (the default of ``run_slurm.sh``). Mixing it with
    rebuilt inputs would put them a day apart with no error, so it is rejected
    here. The two rules agree for a non-leap year, and those files pass.
    """
    time = pd.DatetimeIndex(ds.indexes["time"])
    if not time.is_leap_year.any():
        return
    if ds.attrs.get(WEATHER_CALENDAR_ATTR) != WEATHER_CALENDAR_RULE:
        raise ValueError(
            f"{name} holds a leap weather year ({sorted(set(time.year[time.is_leap_year]))}) but was built "
            "before leap years were laid onto the model snapshots by position (_helpers.weather_year_hours), "
            "so it is one day off from 1 March on. Delete it and rebuild it "
            "(snakemake --forcerun build_renewable_profiles build_temperature_profiles).",
        )


def weighted_avg(df, values, weights):
    """
    Return the weighted average of a DataFrame column(s) `values` with weights
    `weights`.
    """
    valid = df[values].notna()
    if valid.sum() == 0:
        return np.nan  # Return NaN if no valid entries
    return np.average(df[values][valid], weights=df[weights][valid])


def get_multiindex_snapshots(
    sns_config: dict[str, str],
    invest_periods: list[int],
) -> pd.MultiIndex:
    sns = pd.DatetimeIndex([])
    for year in invest_periods:
        sns = sns.append(
            get_snapshots(sns_config).map(lambda x: x.replace(year=year)),
        )
    return pd.MultiIndex.from_arrays([sns.year, sns], names=["period", "timestep"])


#: Sub-BA labels on the base-network buses (CISO-PGAE, CISO-SCE, ...) collapsed
#: onto the EIA-930 balancing-authority codes that head the GridEmissions demand
#: columns. Used wherever buses are grouped by the BA that EIA reports demand for.
EIA_BA_COLLAPSE = {
    "^CISO.*": "CISO",
    "^ERCO.*": "ERCO",
    "^MISO.*": "MISO",
    "^SPP.*": "SPP",
    "^PJM.*": "PJM",
    "^NYISO.*": "NYIS",
    "^ISONE.*": "ISNE",
}


def collapse_eia_balancing_areas(balancing_area: pd.Series) -> pd.Series:
    """Map bus balancing-area labels onto EIA-930 demand column names."""
    return balancing_area.replace(EIA_BA_COLLAPSE, regex=True)


# carriers of the existing natural gas production, pipelines and storage
GAS_INFRASTRUCTURE = ("gas production", "gas pipeline", "gas storage")


def get_gas_economic_retirement(sector: dict) -> bool:
    """
    Whether the existing natural gas production, pipelines and storage may retire,
    saving their fixed O&M (``sector: natural_gas: economic_retirement``).
    """
    return sector.get("natural_gas", {}).get("economic_retirement", False)


def get_gas_retrofit(sector: dict) -> dict[str, bool]:
    """
    Whether the existing natural gas pipelines and storage may be retrofitted to
    hydrogen (``sector: natural_gas: retrofit``).
    """
    setting = sector.get("natural_gas", {}).get("retrofit", {})
    return {part: setting.get(part, False) for part in ("pipeline", "storage")}
