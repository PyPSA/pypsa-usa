"""Resource-region columns on generators and storage units.

Every generator carries three string columns, and every storage unit the first
two, so a consumer can join a component to the ``{simpl}`` region it sits in and
to the capacity-factor rows its ``p_max_pu`` comes from. The ids are opaque
``{simpl}`` bus ids (e.g. ``p91 1``); never parse them.

``resource_region``
    The ``{simpl}`` bus id of the region the component sits in; ``""`` when it
    has none (a component merged to its cluster bus, a cluster-level candidate,
    anything behind the model boundary).
``region_level``
    ``simpl`` (keeps its ``{simpl}`` region), ``cluster`` (sits on a cluster bus
    with no ``{simpl}`` region: thermal and storage candidates, components
    merged at the ``cluster`` level of ``clustering.resolution``) or
    ``external`` (import generators and
    remote contracted units behind the boundary).
``cf_source``
    Generators only. Key of the CF rows the generator's ``p_max_pu`` comes from:
    its own ``{simpl}`` bus id for a weather carrier, the borrowed ``{simpl}``
    bus id for a remote VRE unit, :data:`CF_SOURCE_MEAN` for a remote VRE unit
    that borrowed the network-mean profile, ``""`` otherwise.

Where each column is set: ``add_electricity`` (``cf_source`` of own-bus VRE and
remote VRE; ``region_level = external`` of remote units),
``cluster_network.assign_pre_clustering_regions`` (everything that exists before
clustering), ``add_extra_components`` (copies onto the ``existing`` rows and the
vintage copies; ``cluster`` for candidates) and ``external_regions`` (import
generators). ``land_region`` is a separate column with its own meaning
(land-use constraint grouping) and is never touched here.
"""

import numpy as np
import pandas as pd

LEVEL_SIMPL = "simpl"
LEVEL_CLUSTER = "cluster"
LEVEL_EXTERNAL = "external"
REGION_LEVELS = (LEVEL_SIMPL, LEVEL_CLUSTER, LEVEL_EXTERNAL)

CF_SOURCE_MEAN = "__mean__"

GENERATOR_REGION_COLUMNS = ("resource_region", "region_level", "cf_source")
STORAGE_REGION_COLUMNS = ("resource_region", "region_level")


def _strings(values, index) -> pd.Series:
    """Object-dtype string column (pypsa's legacy string dtype, netcdf-safe)."""
    return pd.Series(np.asarray(values, dtype=object), index=index, dtype=object)


def assign_pre_clustering_regions(
    n,
    non_aggregated_carriers,
    storage_kept_carriers=frozenset(),
) -> None:
    """Set the region columns on every generator and storage unit before clustering.

    Generators of a non-aggregated carrier (level ``base`` or
    ``resource_region`` in ``clustering.resolution``) keep their own row through
    clustering, so they get ``resource_region = bus`` (the ``{simpl}`` bus) and
    ``region_level = simpl``; ``cf_source`` keeps what ``add_electricity`` set.
    Generators of a carrier at the ``cluster`` level are merged per (cluster
    bus, carrier) and get ``""`` / ``cluster`` / ``""``. Rows that
    ``add_electricity`` already marked ``external`` (remote contracted units in
    ``store`` mode) keep that level and an empty ``resource_region`` unless they
    are merged.

    Storage units of a carrier in ``storage_kept_carriers`` (level ``base`` or
    ``resource_region``) keep their row; the others are merged and get ``""`` /
    ``cluster``.

    Every merged row gets the same values, so PyPSA's ``consense`` strategy for
    custom columns never sees a disagreement and the merged results are
    unchanged.
    """
    gens = n.generators
    keep = gens.carrier.isin(non_aggregated_carriers)
    external = _preset_external(gens)
    in_region = keep & ~external
    gens["resource_region"] = _strings(np.where(in_region, gens.bus, ""), gens.index)
    gens["region_level"] = _strings(
        np.where(keep & external, LEVEL_EXTERNAL, np.where(in_region, LEVEL_SIMPL, LEVEL_CLUSTER)),
        gens.index,
    )
    cf = gens["cf_source"] if "cf_source" in gens.columns else pd.Series("", index=gens.index)
    gens["cf_source"] = _strings(np.where(keep, cf.fillna("").astype(str), ""), gens.index)

    su = n.storage_units
    keep = su.carrier.isin(set(storage_kept_carriers))
    external = _preset_external(su)
    in_region = keep & ~external
    su["resource_region"] = _strings(np.where(in_region, su.bus, ""), su.index)
    su["region_level"] = _strings(
        np.where(keep & external, LEVEL_EXTERNAL, np.where(in_region, LEVEL_SIMPL, LEVEL_CLUSTER)),
        su.index,
    )


def _preset_external(df: pd.DataFrame) -> pd.Series:
    if "region_level" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["region_level"].eq(LEVEL_EXTERNAL)


def region_columns_of(df: pd.DataFrame, columns=GENERATOR_REGION_COLUMNS) -> dict:
    """The region columns ``df`` carries, as ``n.add`` keyword arguments.

    Used to copy them onto the ``existing`` rows and the renewable vintage copies.
    Columns the frame does not carry are left out, so a network built before
    the columns existed still passes through unchanged.
    """
    return {col: df[col] for col in columns if col in df.columns}


def cluster_level_columns(component: str = "Generator") -> dict:
    """``n.add`` keyword arguments of a cluster-level candidate."""
    kwargs = {"resource_region": "", "region_level": LEVEL_CLUSTER}
    if component == "Generator":
        kwargs["cf_source"] = ""
    return kwargs


def external_level_columns(component: str = "Generator") -> dict:
    """``n.add`` keyword arguments of a component behind the model boundary."""
    kwargs = {"resource_region": "", "region_level": LEVEL_EXTERNAL}
    if component == "Generator":
        kwargs["cf_source"] = ""
    return kwargs


def fill_region_columns(n) -> None:
    """Replace missing values of the region columns by ``""``.

    Run last in ``add_extra_components``, so every generator and storage unit
    of the exported network carries a string (components added without the
    columns, e.g. demand response, get ``""``).
    """
    for df, columns in (
        (n.generators, GENERATOR_REGION_COLUMNS),
        (n.storage_units, STORAGE_REGION_COLUMNS),
    ):
        for col in columns:
            if col in df.columns:
                df[col] = _strings(df[col].fillna("").astype(str), df.index)
            elif not df.empty:
                df[col] = _strings([""] * len(df), df.index)
