"""Leap weather years in ``fix_godeeep_time``, on the real 8,760-step GODEEEP file layout.

A raw GODEEEP file is the real calendar cut at 8,760 hourly steps. Solar files
are hour-ending, so a leap year runs Jan 1 01:00 -> Dec 31 00:00; wind files
are hour-beginning and a leap year runs Jan 1 00:00 -> Dec 30 23:00. Both hold
the 24 hours of Feb 29.

The rule is the positional one of ``_helpers.weather_year_hours`` (#920): hour
``i`` of the model year reads hour ``i`` of the weather year, so raw Feb 29
takes the 1 March label, every later hour moves one day later and raw Dec 30
lands on the Dec 31 label. ``test_leap_weather_year.py`` checks the same rule
on a full-calendar axis against every other input; this file checks the two
8,760-step layouts the GODEEEP files actually have.

Synthetic axes only (8,760 steps x 2 cells, no ``data/`` access). Each value
encodes the raw hour it was observed in, as hours since Jan 1 00:00 of the
weather year, so a misplaced day shows up as an exact 24 h offset.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from _helpers import get_snapshots, weather_year_hours
from nrel_exclusion.aggregate_godeeep_weighted import fix_godeeep_time

pytestmark = pytest.mark.fast

HOURS = 8760
CELL_OFFSET = np.array([0.0, 0.25])  # second cell distinct from the first


def raw_solar(year: int) -> xr.Dataset:
    """A raw GODEEEP solar file: 8,760 hour-ending steps of the real calendar of ``year``."""
    labels = pd.date_range(pd.Timestamp(f"{year}-01-01 01:00"), periods=HOURS, freq="h")
    real_start = labels - pd.Timedelta(hours=1)
    real_hour = ((real_start - pd.Timestamp(f"{year}-01-01")) / pd.Timedelta(hours=1)).to_numpy()
    values = real_hour[:, None, None] + CELL_OFFSET[None, None, :]
    return xr.Dataset(
        {"capacity_factor": (("Time", "south_north", "west_east"), values.astype(np.float64))},
        coords={
            "Time": labels.to_numpy(),
            "XLONG": (("south_north", "west_east"), np.array([[-120.0, -119.9]])),
            "XLAT": (("south_north", "west_east"), np.array([[37.0, 37.0]])),
        },
    )


def raw_wind(year: int) -> xr.Dataset:
    """A raw GODEEEP wind file: 8,760 hour-beginning steps, ``Time`` stored as int64 nanoseconds."""
    raw = raw_solar(year)
    labels = pd.DatetimeIndex(raw["Time"].values) - pd.Timedelta(hours=1)
    return raw.assign_coords(Time=labels.as_unit("ns").asi8)


LAYOUTS = {"solar_hour_ending": raw_solar, "wind_hour_beginning": raw_wind}


def model_year(year: int) -> pd.DatetimeIndex:
    """The model snapshots of ``year``: 8,760 hours, no Feb 29."""
    return get_snapshots({"start": f"{year}-01-01", "end": f"{year + 1}-01-01", "inclusive": "left"})


def hours_since_jan1(index: pd.DatetimeIndex, year: int) -> np.ndarray:
    return ((index - pd.Timestamp(f"{year}-01-01")) / pd.Timedelta(hours=1)).to_numpy()


def cell0(out: xr.Dataset, day: str) -> np.ndarray:
    return out["capacity_factor"].sel(time=day).isel(south_north=0, west_east=0).values


def raw_day(day: str, year: int) -> np.ndarray:
    """The encoded values of the 24 raw hours of ``day`` (cell 0)."""
    return hours_since_jan1(pd.date_range(day, periods=24, freq="h"), year)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("year", [2012, 2016, 2020])
def test_leap_axis_is_the_model_calendar(layout, year):
    """8,760 unique, monotonic labels, no Feb 29: exactly the model snapshots."""
    out = fix_godeeep_time(LAYOUTS[layout](year), year)
    labels = pd.DatetimeIndex(out["time"].values)
    assert len(labels) == HOURS
    assert not ((labels.month == 2) & (labels.day == 29)).any()
    assert labels.equals(model_year(year))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_leap_feb29_lands_on_mar1(layout):
    out = fix_godeeep_time(LAYOUTS[layout](2012), 2012)
    np.testing.assert_array_equal(cell0(out, "2012-03-01"), raw_day("2012-02-29", 2012))
    np.testing.assert_array_equal(cell0(out, "2012-02-28"), raw_day("2012-02-28", 2012))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_leap_dec30_lands_on_dec31(layout):
    out = fix_godeeep_time(LAYOUTS[layout](2012), 2012)
    np.testing.assert_array_equal(cell0(out, "2012-12-31"), raw_day("2012-12-30", 2012))
    np.testing.assert_array_equal(cell0(out, "2012-12-30"), raw_day("2012-12-29", 2012))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_leap_every_label_reads_weather_year_hours(layout):
    """Label i holds raw hour i, in every cell: the mapping of ``_helpers.weather_year_hours``."""
    out = fix_godeeep_time(LAYOUTS[layout](2012), 2012)
    labels = pd.DatetimeIndex(out["time"].values)
    expected = hours_since_jan1(weather_year_hours(labels), 2012)
    np.testing.assert_array_equal(expected, np.arange(HOURS))
    np.testing.assert_array_equal(out["capacity_factor"].values[:, 0, :], expected[:, None] + CELL_OFFSET[None, :])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("year", [2013, 2019, 2022])
def test_non_leap_is_the_real_calendar(layout, year):
    """A non-leap year keeps every hour on its own date, data untouched."""
    raw = LAYOUTS[layout](year)
    out = fix_godeeep_time(raw, year)
    labels = pd.DatetimeIndex(out["time"].values)
    assert labels.equals(model_year(year))
    expected = hours_since_jan1(labels, year)[:, None] + CELL_OFFSET[None, :]
    np.testing.assert_array_equal(out["capacity_factor"].values[:, 0, :], expected)
    np.testing.assert_array_equal(out["capacity_factor"].values, raw["capacity_factor"].values)
    assert out["capacity_factor"].dtype == raw["capacity_factor"].dtype


def test_leap_keeps_non_time_variables_and_dtype():
    raw = raw_solar(2012)
    out = fix_godeeep_time(raw, 2012)
    for name in ("XLONG", "XLAT"):
        assert out[name].dims == raw[name].dims
        np.testing.assert_array_equal(out[name].values, raw[name].values)
    assert out["capacity_factor"].dtype == raw["capacity_factor"].dtype
    assert out["capacity_factor"].dims == ("time", "south_north", "west_east")
    np.testing.assert_array_equal(out["capacity_factor"].values, raw["capacity_factor"].values)
