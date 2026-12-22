"""
Plot national annual energy and peak demand of the electricity demand sources.

Produces the figure of the Electricity Demand docs page
(``docs/source/_static/generated/``) from the raw demand files, read with the
same readers ``build_demand.py`` uses, so every source is on the model's UTC
clock before states or balancing areas are summed:

- ``demand_sources_national.png`` — annual energy and coincident peak of
  every scenario of the national projections (EFS, EER).

Only the files handed in are plotted: an EFS or EER scenario whose file is
missing is left out. Run via ``snakemake docs_figures_demand`` (see
``workflow/Snakefile``).
"""

import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from build_demand import ReadEer, ReadEfs
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)

EER_REFERENCE_WEATHER_YEAR = 2019

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
# one hue per scenario, in a fixed order
EFS_COLORS = {"Reference": "#257de0", "Medium": "#f47230", "High": "#00b894"}
EFS_STYLES = {"Slow": ":", "Moderate": "-", "Rapid": "--"}
EER_COLORS = {"Baseline_AEO2023": "#257de0", "IRAlow": "#f47230", "100by2050": "#00b894"}
EER_LABELS = {"Baseline_AEO2023": "Baseline AEO2023", "IRAlow": "IRA low", "100by2050": "100% by 2050"}


def _summarise(hourly: pd.Series) -> pd.DataFrame:
    """Annual energy (TWh) and peak (GW) of an hourly national MW series."""
    by_year = hourly.groupby(hourly.index.year)
    return pd.DataFrame({"energy_twh": by_year.sum() / 1e6, "peak_gw": by_year.max() / 1e3})


def summarise_efs(path: str) -> pd.DataFrame:
    """EFS demand summed over states, sectors and subsectors, one row per EFS year."""
    case, speed = re.search(r"EFSLoadProfile_(\w+?)_(\w+)\.csv", Path(path).name).groups()
    df = ReadEfs(path).read_demand()
    hourly = df.groupby(level="snapshot").sum().sum(axis=1)
    return _summarise(hourly).rename_axis("year").reset_index().assign(case=case, speed=speed)


def summarise_eer(path: str) -> pd.DataFrame:
    """EER demand summed over states, one row per model year and weather year."""
    scenario = re.search(r"demand_EER2025_(\w+)\.h5", Path(path).name).group(1)
    rows = []
    for weather_year in ReadEer.WEATHER_YEARS:
        df = ReadEer(path, list(ReadEer.MODEL_YEARS), [weather_year]).read_demand()
        hourly = df.droplevel(["sector", "subsector", "fuel"]).sum(axis=1)
        rows.append(_summarise(hourly).rename_axis("year").reset_index().assign(weather_year=weather_year))
    return pd.concat(rows, ignore_index=True).assign(scenario=scenario)


def _style_axis(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, length=0)


def plot_national(efs, eer, out_path):
    """Annual energy (top) and peak (bottom) of EFS (left) and EER (right)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey="row")
    metrics = {"energy_twh": "Annual demand (TWh)", "peak_gw": "Coincident peak (GW)"}

    for row, (metric, ylabel) in enumerate(metrics.items()):
        ax_efs, ax_eer = axes[row]
        for ax in (ax_efs, ax_eer):
            _style_axis(ax, ylabel if ax is ax_efs else "")

        for (case, speed), df in efs.groupby(["case", "speed"]):
            ax_efs.plot(df.year, df[metric], color=EFS_COLORS[case], linestyle=EFS_STYLES[speed], linewidth=2)

        for scenario, df in eer.groupby("scenario"):
            by_year = df.groupby("year")[metric]
            reference = df[df.weather_year == EER_REFERENCE_WEATHER_YEAR].set_index("year")[metric]
            ax_eer.fill_between(
                by_year.min().index,
                by_year.min(),
                by_year.max(),
                color=EER_COLORS[scenario],
                alpha=0.2,
                linewidth=0,
            )
            ax_eer.plot(reference.index, reference, color=EER_COLORS[scenario], linewidth=2)

    axes[0, 0].set_title("NREL EFS (profile: efs)", loc="left", color=INK, fontsize=11)
    axes[0, 1].set_title("EER 2025 (profile: eer)", loc="left", color=INK, fontsize=11)

    efs_cases = efs.case.unique()
    efs_speeds = efs.speed.unique()
    efs_handles = [
        Line2D([], [], color=EFS_COLORS[c], linewidth=2, label=f"{c} electrification")
        for c in EFS_COLORS
        if c in efs_cases
    ]
    if len(efs_speeds) > 1:
        efs_handles += [
            Line2D(
                [], [], color=INK_SECONDARY, linestyle=EFS_STYLES[s], linewidth=2, label=f"{s} technology advancement"
            )
            for s in EFS_STYLES
            if s in efs_speeds
        ]
    eer_scenarios = eer.scenario.unique()
    eer_handles = [
        Line2D([], [], color=EER_COLORS[s], linewidth=2, label=EER_LABELS[s]) for s in EER_COLORS if s in eer_scenarios
    ]
    legend_kw = dict(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
    axes[0, 0].legend(handles=efs_handles, **legend_kw)
    axes[0, 1].legend(handles=eer_handles, **legend_kw)
    axes[1, 1].annotate(
        f"Line: weather year {EER_REFERENCE_WEATHER_YEAR}. Band: range over the "
        f"{len(ReadEer.WEATHER_YEARS)} weather years.",
        xy=(0.02, 0.95),
        xycoords="axes fraction",
        va="top",
        fontsize=8.5,
        color=INK_SECONDARY,
    )

    fig.suptitle(
        "Contiguous-US electricity demand by source and scenario",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Wrote {out_path}")


def build_summaries(efs_paths, eer_paths):
    """Summaries of the files that exist; a missing file is logged and left out."""
    efs = [summarise_efs(p) for p in efs_paths if Path(p).exists()]
    eer = [summarise_eer(p) for p in eer_paths if Path(p).exists()]
    for path in [*efs_paths, *eer_paths]:
        if not Path(path).exists():
            logger.warning(f"{path} not found; scenario left out of the figures.")
    return pd.concat(efs, ignore_index=True), pd.concat(eer, ignore_index=True)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake("docs_figures_demand")

    logging.basicConfig(level=logging.INFO)

    efs, eer = build_summaries(snakemake.input.efs, snakemake.input.eer)
    plot_national(efs, eer, snakemake.output.national)
