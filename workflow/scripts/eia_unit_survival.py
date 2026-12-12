"""Regenerate ``repo_data/unit_lifetimes/eia_unit_lifetimes.csv`` from EIA-860 survival evidence.

Not a snakemake rule: the lifetimes table is a checked-in input of
``add_electricity`` and a recorded decision. It is not regenerated
automatically; a newer PUDL release changes it only when the table is
rewritten by hand. The checked-in values were computed from a PUDL
``pudl.sqlite`` dated 2025-02-11 (EIA-860 report year 2024); the command below,
on PUDL v2026.10.0, gives combined cycle 68, combustion turbine 54, steam 62 and
internal combustion engine 55 (see ``docs/source/data-lifetimes.md``). Run from
``workflow/``::

    python scripts/eia_unit_survival.py --pudl s3://pudl.catalyst.coop/v2026.10.0
        --out repo_data/unit_lifetimes/eia_unit_lifetimes.csv --figure eia_unit_survival.png

``--pudl`` is either a PUDL parquet prefix (the ``pudl_path`` of the workflow
config, read with duckdb as ``build_powerplants`` does) or a ``pudl.sqlite`` file.

Method (see ``docs/source/data-lifetimes.md``):

1. PUDL ``out_eia__yearly_generators``, natural-gas technologies only, latest
   report per generator (``plant_id_eia``, ``generator_id``).
2. Capacity-weighted survival ``S(a)``: among units old enough to have reached
   age ``a`` (operating year <= last report year - ``a``), the share of capacity
   that had not retired before age ``a``. Ages with less than 500 MW of eligible
   capacity are skipped.
3. Median survival age: the first age with ``S(a) <= 0.5``.
4. Decision rule: lifetime = US median survival age where the
   survival curve crosses 50 %, else the prior value (55 y).
"""

import argparse
import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PUDL = "s3://pudl.catalyst.coop/v2026.10.0"
TABLE = "out_eia__yearly_generators"
GENERATOR_COLUMNS = [
    "report_date",
    "plant_id_eia",
    "generator_id",
    "state",
    "technology_description",
    "capacity_mw",
    "generator_operating_date",
    "generator_retirement_date",
    "operational_status",
]

# EIA technology_description -> pypsa-usa carrier (as build_powerplants assigns it).
TECHNOLOGIES = {
    "Natural Gas Fired Combined Cycle": "CCGT",
    "Natural Gas Fired Combustion Turbine": "OCGT",
    "Natural Gas Steam Turbine": "OCGT",
    "Natural Gas Internal Combustion Engine": "OCGT",
}
PRIOR_LIFETIME = 55  # value kept where the fleet is too young for the median to be observed
AGES = range(0, 76)
MIN_ELIGIBLE_MW = 500.0

COLUMNS = [
    "technology_description",
    "carrier",
    "lifetime_years",
    "basis",
    "us_median_survival_age",
    "us_surviving_share_40",
    "us_surviving_share_55",
    "us_units",
    "us_capacity_mw",
    "ca_median_survival_age",
    "data_source",
]


def _read_generators(pudl: str, technologies) -> pd.DataFrame:
    """Rows of ``TABLE`` for ``technologies``, from a ``pudl.sqlite`` file or a PUDL parquet prefix."""
    techs = ", ".join("'" + t.replace("'", "''") + "'" for t in technologies)
    if str(pudl).endswith(".sqlite"):
        con = sqlite3.connect(f"file:{pudl}?mode=ro", uri=True)
        try:
            query = f"select {', '.join(GENERATOR_COLUMNS)} from {TABLE} where technology_description in ({techs})"
            return pd.read_sql(query, con)
        finally:
            con.close()
    import duckdb

    con = duckdb.connect(database=":memory:")
    try:
        if str(pudl).startswith(("s3://", "http://", "https://")):
            con.execute("INSTALL httpfs; LOAD httpfs;")
        query = (
            f"select {', '.join(GENERATOR_COLUMNS)} from read_parquet('{pudl}/{TABLE}.parquet') "
            f"where technology_description in ({techs})"
        )
        return con.execute(query).df()
    finally:
        con.close()


def load_generators(pudl: str, technologies=tuple(TECHNOLOGIES)) -> pd.DataFrame:
    """Latest EIA report per generator for ``technologies``, with operating/retirement years."""
    df = _read_generators(pudl, technologies)
    for col in ("report_date", "generator_operating_date", "generator_retirement_date"):
        df[col] = pd.to_datetime(df[col])
    df = df.sort_values("report_date").groupby(["plant_id_eia", "generator_id"]).tail(1)
    df["op_year"] = df.generator_operating_date.dt.year
    df["ret_year"] = df.generator_retirement_date.dt.year
    df["retired"] = df.ret_year.notna() & (
        df.operational_status.astype(str).str.lower().eq("retired") | (df.ret_year <= df.report_date.dt.year)
    )
    return df.dropna(subset=["op_year", "capacity_mw"])


def survival(df: pd.DataFrame, last_year: int, ages=AGES, min_eligible_mw: float = MIN_ELIGIBLE_MW) -> pd.DataFrame:
    """Capacity-weighted survival curve.

    ``df`` needs ``op_year``, ``ret_year``, ``retired`` and ``capacity_mw``. For
    each age ``a`` only units with ``op_year <= last_year - a`` are eligible; a unit
    counts as dead at ``a`` if it retired before reaching that age. Returns
    columns ``age``, ``eligible_mw``, ``surviving_share``, ``n_eligible``.
    """
    rows = []
    for a in ages:
        eligible = df[df.op_year <= last_year - a]
        total = eligible.capacity_mw.sum()
        if total < min_eligible_mw:  # too little capacity old enough to say anything
            continue
        dead = eligible.retired & (eligible.ret_year - eligible.op_year < a)
        rows.append(
            {
                "age": a,
                "eligible_mw": total,
                "surviving_share": 1 - eligible.capacity_mw[dead].sum() / total,
                "n_eligible": len(eligible),
            },
        )
    return pd.DataFrame(rows, columns=["age", "eligible_mw", "surviving_share", "n_eligible"])


def median_survival_age(curve: pd.DataFrame) -> float:
    """First age at which the surviving share is <= 50 %; NaN if the curve never gets there."""
    below = curve[curve.surviving_share <= 0.5]
    return float(below.age.iloc[0]) if len(below) else np.nan


def surviving_share_at(curve: pd.DataFrame, age: int) -> float:
    """Surviving share at ``age``; NaN if the curve does not reach that age."""
    match = curve.loc[curve.age == age, "surviving_share"]
    return float(match.iloc[0]) if len(match) else np.nan


def decide_lifetime(median: float, prior: int = PRIOR_LIFETIME) -> int:
    """The decision rule: the median survival age where observed, else the prior value."""
    return int(median) if np.isfinite(median) else int(prior)


def _pct(share: float) -> str:
    return f"{share * 100:.0f} %"


def basis_text(median: float, share_40: float, share_55: float) -> str:
    if np.isfinite(median):
        return (
            f"US capacity-weighted median survival age ({_pct(share_55)} operating at 55 y, {_pct(share_40)} at 40 y)"
        )
    return (
        f"US median not reached: {_pct(share_55)} of eligible capacity still operating at 55 y "
        f"({_pct(share_40)} at 40 y); prior value kept"
    )


def lifetime_table(
    df: pd.DataFrame,
    last_year: int,
    data_source: str,
    technologies: dict = TECHNOLOGIES,
) -> tuple[pd.DataFrame, dict]:
    """One row per technology in the ``eia_unit_lifetimes.csv`` schema, plus the US/CA curves."""
    rows, curves = [], {}
    for tech, carrier in technologies.items():
        us = df[df.technology_description == tech]
        ca = us[us.state == "CA"]
        us_curve = survival(us, last_year)
        ca_curve = survival(ca, last_year)
        curves[("US", tech)] = us_curve
        curves[("CA", tech)] = ca_curve
        median = median_survival_age(us_curve)
        share_40 = surviving_share_at(us_curve, 40)
        share_55 = surviving_share_at(us_curve, 55)
        rows.append(
            {
                "technology_description": tech,
                "carrier": carrier,
                "lifetime_years": decide_lifetime(median),
                "basis": basis_text(median, share_40, share_55),
                "us_median_survival_age": median,
                "us_surviving_share_40": round(share_40, 4),
                "us_surviving_share_55": round(share_55, 4),
                "us_units": len(us),
                "us_capacity_mw": round(float(us.capacity_mw.sum()), 1),
                "ca_median_survival_age": median_survival_age(ca_curve),
                "data_source": data_source,
            },
        )
    table = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("us_median_survival_age", "ca_median_survival_age"):
        table[col] = table[col].astype("Int64")
    return table, curves


def plot_survival(curves: dict, table: pd.DataFrame, last_year: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#8a8984"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, region in zip(axes, ("US", "CA")):
        for color, tech in zip(colors, table.technology_description):
            curve = curves[(region, tech)]
            if len(curve):
                ax.plot(curve.age, curve.surviving_share * 100, color=color, lw=2, label=tech)
        ax.axhline(50, color="#52514e", lw=0.8, ls=":")
        ax.axvline(PRIOR_LIFETIME, color="#52514e", lw=0.8, ls="--")
        ax.set_xlim(0, max(AGES))
        ax.set_ylim(0, 102)
        ax.set_xlabel("unit age (years)")
        ax.set_title(
            f"{region}: capacity-weighted survival (EIA-860 via PUDL, to {last_year})", loc="left", fontsize=10
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("capacity still operating (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--pudl",
        default=DEFAULT_PUDL,
        help=f"PUDL parquet prefix or pudl.sqlite file (default: {DEFAULT_PUDL})",
    )
    ap.add_argument("--out", type=Path, required=True, help="output CSV (eia_unit_lifetimes.csv schema)")
    ap.add_argument("--figure", type=Path, default=None, help="optional survival-curve PNG")
    args = ap.parse_args(argv)

    df = load_generators(args.pudl)
    last_year = int(df.report_date.dt.year.max())
    if str(args.pudl).endswith(".sqlite"):
        pudl_date = dt.date.fromtimestamp(Path(args.pudl).stat().st_mtime).isoformat()
        release = f"pudl.sqlite {pudl_date}"
    else:
        release = str(args.pudl).rstrip("/").rsplit("/", 1)[-1]
    data_source = f"PUDL {TABLE}, report year {last_year} ({release})"
    table, curves = lifetime_table(df, last_year, data_source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.drop(columns=["data_source"]).to_string(index=False))
    if args.figure is not None:
        plot_survival(curves, table, last_year, args.figure)


if __name__ == "__main__":
    main()
