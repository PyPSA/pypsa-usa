"""
Build the hourly air temperature of each clustered bus, the area-weighted mean over its region.

Input of the temperature-dependent derate of thermal units (``conventional:
ambient_derate``, see ``ambient_derate.py``). Every cutout grid cell counts with
the share of its area that lies in the bus region; unlike
``build_temperature_profiles`` (population-weighted, for heating demand) this
needs no population layout.
"""

import logging

import atlite
import geopandas as gpd
import numpy as np
import pandas as pd
from _helpers import (
    configure_logging,
    get_snapshots,
    label_with_snapshots,
    stamp_weather_calendar,
    weather_year_hours,
)
from scipy.sparse import csr_matrix, diags

logger = logging.getLogger(__name__)


def weather_hours(sns: pd.DatetimeIndex, weather_year: int) -> pd.DatetimeIndex:
    """
    Return the cutout hours of ``weather_year`` that the model snapshots ``sns`` read.

    The snapshots move to the weather year (a run may lay 2012 weather onto 2019
    snapshots) and then follow :func:`_helpers.weather_year_hours`, so hour ``i``
    of the model year reads hour ``i`` of the weather year, as the renewable
    profiles and the demand do.
    """
    sns = pd.DatetimeIndex(sns)
    shift = weather_year - sns[0].year
    moved = pd.DatetimeIndex([ts.replace(year=ts.year + shift) for ts in sns])
    return weather_year_hours(moved)


def area_weights(indicator) -> csr_matrix:
    """
    Row-normalise an atlite indicator matrix (regions x cells) into area weights.

    ``indicator[i, j]`` is the share of grid cell ``j`` lying in region ``i``; each
    row then sums to one, so aggregating with it gives the area-weighted mean.
    """
    indicator = csr_matrix(indicator)
    total = np.asarray(indicator.sum(axis=1)).ravel()
    if (total <= 0).any():
        raise ValueError(f"{(total <= 0).sum()} bus region(s) do not overlap the weather cutout.")
    return csr_matrix(diags(1.0 / total) @ indicator)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_bus_temperature",
            interconnect="western",
            simpl="70",
            clusters="4m",
        )
    configure_logging(snakemake)

    sns = get_snapshots(snakemake.params.snapshots)
    hours = weather_hours(sns, int(snakemake.params.weather_year))
    cutout = atlite.Cutout(snakemake.input.cutout)
    # select on the true weather-year timestamps, label with the snapshots afterwards
    cutout.data = cutout.data.sel(time=hours)
    regions = gpd.read_file(snakemake.input.regions_onshore).set_index("name").buffer(0)

    temperature = cutout.temperature(
        matrix=area_weights(cutout.indicatormatrix(regions)),
        index=regions.index,
        show_progress=False,
    )
    temperature = label_with_snapshots(temperature, sns)
    # ambient_derate rejects a temperature profile that does not say which rule
    # laid the weather year onto the snapshots
    stamp_weather_calendar(temperature).to_netcdf(snakemake.output.temperature)
