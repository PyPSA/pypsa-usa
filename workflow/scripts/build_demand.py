"""Builds the demand data for the PyPSA network."""

# snakemake is not liking this futures import. Removing type hints in context class
# from __future__ import annotations

import calendar
import logging
import re
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import constants as const
import duckdb
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from _helpers import (
    EIA_BA_COLLAPSE,
    configure_logging,
    get_multiindex_snapshots,
    get_snapshots,
    lay_on_model_calendar,
)
from build_servm_load_weights import compose_busmaps
from constants_sector import NAICS, VMT_UNIT_CONVERSION, DemandFuels
from eia import EnergyDemand, TransportationDemand

logger = logging.getLogger(__name__)

STATE_2_CODE = const.STATE_2_CODE
CODE_2_STATE = const.CODE_2_STATE
STATE_TIMEZONE = const.STATE_2_TIMEZONE
TBTU_2_MWH = const.TBTU_2_MWH
UTC_OFFSET_HOURS = const.UTC_OFFSET_HOURS


def _state_utc_offset(state: str) -> int:
    """Hours a state's (abbreviated) local standard time runs behind UTC."""
    timezone = STATE_TIMEZONE[state]
    try:
        return UTC_OFFSET_HOURS[timezone]
    except KeyError:
        raise KeyError(f"Timezone {timezone} not mapped :(") from None


#: Demand-table columns folded into another column before disaggregation, because
#: no bus ever carries the source key (HF-29).
#:
#: No bus can carry a District of Columbia key: ReEDS puts DC in zone p123 with
#: ``st = MD``, and the geographic ``state`` of the DC buses comes out Maryland
#: or Virginia. A demand table that has a DC column therefore loses it in
#: silence while DC's load-allocation mass is spent on its neighbours' demand.
#:
#: Measured 2026-09-17: the NREL EFS load profiles
#: (``data/nrel_efs/EFSLoadProfile_*.csv``) hold **48 state codes and no DC**,
#: so on the EFS path this map is a GUARD, not a correction -- the whole of the
#: +1.85 % over-allocation there is the unnormalised LAF (HF-28), and after that
#: fix DC's real demand is simply absent from the model on both branches. The
#: fold bites for readers whose source does carry DC (EULP per-state files, EER,
#: SERVM). Both the full-name and the two-letter spelling are listed because
#: readers differ in which one they emit (``ReadEfs``/``ReadEer``/``ReadEulp``
#: map through ``CODE_2_STATE``; a reader that does not would leave the code).
DEMAND_KEY_FOLDS = {
    "District of Columbia": "Maryland",
    "DC": "MD",
}

#: Bus balancing areas (GIS shapes) that are published as one area by EIA.
#: Shared with build_base_network, which groups ``LAF_ba`` by the same key.
BA_DEMAND_KEYS = EIA_BA_COLLAPSE

#: EIA balancing areas of the western interconnect that have no GIS shape, so no
#: bus carries them. Their demand is dropped.
UNMAPPED_WESTERN_BAS = {"SCL": "Seattle City Light", "TPWR": "Tacoma Power"}

#: Buses with a load allocation factor below this are dropped from the
#: allocation by ``WriteStrategy._disaggregate_demand_to_buses``.
LAF_DROP_THRESHOLD = 0.000001


class Context:
    """The Context defines the interface of interest to clients."""

    def __init__(self, read_strategy, write_strategy) -> None:
        """(read_strategy: ReadStrategy, write_strategy: WriteStrategy)."""
        self._read_strategy = read_strategy
        self._write_strategy = write_strategy
        self._zonal_demand = None

    @property
    def read_strategy(self):  # returns ReadStrategy:
        """The Context maintains a reference to the Strategy objects."""
        return self._read_strategy

    @property
    def write_strategy(self):  # returns WriteStrategy:
        """The Context maintains a reference to the Strategy objects."""
        return self._write_strategy

    @property
    def zonal_demand(self):
        """
        The zonal (pre-disaggregation) demand read during the last prepare_* call.

        This is the reader's own output: hourly demand indexed by
        (snapshot, sector, subsector, fuel) with one column per source zone.
        It is kept so the rule can persist a component-resolved zonal artifact
        without re-reading the (large) source files. ``None`` until a
        ``prepare_*`` method has run.
        """
        return self._zonal_demand

    def _read(self) -> pd.DataFrame:
        """Delegate reading to the strategy."""
        demand = self._read_strategy.read_demand()
        self._zonal_demand = demand
        return demand

    def _write(self, demand: pd.DataFrame, zone: str, **kwargs) -> pd.DataFrame:
        """Delegate writing to the strategy."""
        return self._write_strategy.dissagregate_demand(demand, zone, **kwargs)

    def _apply_default_subsector(self, kwargs: dict) -> dict:
        """Let a read strategy nominate which subsector is the modeled load.

        Readers that resolve demand into several components (SERVM) keep every
        component on the ``subsector`` index level, but only one of them is the
        load the model should see. Defaulting it here keeps ``main()`` generic;
        an explicit ``subsector=`` argument still wins.
        """
        default_subsector = getattr(self._read_strategy, "default_subsector", None)
        if default_subsector is not None:
            kwargs.setdefault("subsector", default_subsector)
        return kwargs

    def prepare_demand(self, **kwargs) -> pd.DataFrame:
        """Read in and dissagregate demand."""
        demand = self._read()
        kwargs = self._apply_default_subsector(kwargs)
        return self._write(demand, self._read_strategy.zone, **kwargs)

    def prepare_multiple_demands(
        self,
        sector: str,
        fuels: str | list[str],
        **kwargs,
    ) -> dict[str, pd.DataFrame]:
        """Returns demand by end-use energy carrier."""
        if isinstance(fuels, str):
            fuels = [fuels]

        demand = self._read()
        kwargs = self._apply_default_subsector(kwargs)

        data = {}
        for fuel in fuels:
            data[fuel] = self._write(
                demand,
                self._read_strategy.zone,
                sector=sector,
                fuel=fuel,
                **kwargs,
            )

        return data


###
# READ STRATEGIES
###


class ReadStrategy(ABC):
    """
    The Strategy interface declares operations common to all supported versions
    of some algorithm.
    """

    # Subsector holding the modeled load, for readers that resolve demand into
    # several components. ``None`` means the reader emits a single component
    # and the caller should not filter on the subsector level.
    default_subsector: ClassVar[str | None] = None

    def __init__(self, filepath: str | list[str] | None = None) -> None:
        self.filepath = filepath

    @abstractmethod
    def _read_data(self, **kwargs) -> Any:
        """Reads raw data into any arbitraty data structure."""
        pass

    def read_demand(self) -> pd.DataFrame:
        """Public interface to extract data."""
        data = self._read_data()
        df = self._format_data(data)
        self._check_index(df)
        return df

    @abstractmethod
    def _format_data(self, data: Any) -> pd.DataFrame:
        """
        Formats raw data into following datastructure.

        This datastructure MUST be indexed with the following INDEX labels:
        - snapshot (use self._format_snapshot_index() to format this)
        - sector (must be in "all", "industry", "residential", "commercial", "transport")
        - subsector (any value)
        - end use fuel (must be in "all", "electricity", "heat", "cool", "lpg")

        This datastructure MUST be indexed with the following COLUMN labels:
        - Per geography type (ie. dont mix state and ba headers)

        |                     |        |           |               | geo_name_1 | geo_name_2 | ... | geo_name_n |
        | snapshot            | sector | subsector | fuel          |            |            |     |            |
        |---------------------|--------|-----------|---------------|------------|------------|-----|------------|
        | 2019-01-01 00:00:00 | all    | all       | electricity   |    ###     |    ###     |     |    ###     |
        | 2019-01-01 01:00:00 | all    | all       | electricity   |    ###     |    ###     |     |    ###     |
        | 2019-01-01 02:00:00 | all    | all       | electricity   |    ###     |    ###     |     |    ###     |
        | ...                 | ...    | ...       | ...           |            |            |     |    ###     |
        | 2019-12-31 23:00:00 | all    | all       | electricity   |    ###     |    ###     |     |    ###     |
        """
        pass

    def _check_index(self, df: pd.DataFrame) -> None:
        """Enforces dimension labels."""
        assert all(x in ["snapshot", "sector", "subsector", "fuel"] for x in df.index.names)

        assert all(
            x in ["all", "industry", "residential", "commercial", "transport"]
            for x in df.index.get_level_values("sector").unique()
        )

        valid_fuels = [x.value for x in DemandFuels]
        assert all(x in valid_fuels for x in df.index.get_level_values("fuel").unique())

    @staticmethod
    def _format_snapshot_index(df: pd.DataFrame) -> pd.DataFrame:
        """Makes index into datetime."""
        if df.index.nlevels > 1:
            if "snapshot" not in df.index.names:
                logger.warning("Can not format snapshot index level")
                return df
            else:
                df.index = df.index.set_levels(
                    pd.to_datetime(df.index.get_level_values("snapshot")),
                    level="snapshot",
                )
                return df
        else:
            df.index = pd.to_datetime(df.index)
            df.index.name = "snapshot"
            return df


class ReadEia(ReadStrategy):
    """
    Reads data from GridEmissions.

    The source is on the real calendar of each historical year. It is laid onto
    the model calendar with ``_helpers.lay_on_model_calendar``, so a leap year
    (2020) follows the rule of every other weather-driven input: 29 February
    takes the 1 March label and 31 December is not used.
    """

    def __init__(self, filepath: str | None = None) -> None:
        super().__init__(filepath)
        self._zone = "ba"

    @property
    def zone(self):  # noqa: D102
        return self._zone

    def _read_data(self) -> pd.DataFrame:
        """Reads raw data."""
        if not self.filepath:
            logger.error("Must provide filepath for EIA data")
            sys.exit()

        logger.info("Building Load Data using EIA demand")
        return pd.read_csv(self.filepath, engine="pyarrow", index_col="timestamp")

    def _format_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Formats raw data."""
        df = data.copy().fillna(0)
        df = self._correct_balancing_areas(df)
        df = lay_on_model_calendar(self._format_snapshot_index(df))
        df["fuel"] = "electricity"
        df["sector"] = "all"
        df["subsector"] = "all"
        df = df.set_index([df.index, "sector", "subsector", "fuel"])
        return df

    @staticmethod
    def _correct_balancing_areas(df: pd.DataFrame) -> pd.DataFrame:
        """Combine EIA Demand Data to Match GIS Shapes."""
        df["Arizona"] = df.pop("SRP") + df.pop("AZPS") + df.pop("TEPC")
        df["Carolina"] = df.pop("CPLE") + df.pop("CPLW") + df.pop("DUK") + df.pop("SC") + df.pop("SCEG") + df.pop("YAD")
        df["Florida"] = (
            df.pop("FPC")
            + df.pop("FPL")
            + df.pop("GVL")
            + df.pop("JEA")
            + df.pop("NSB")
            + df.pop("SEC")
            + df.pop("TAL")
            + df.pop("TEC")
            + df.pop("HST")
            + df.pop("FMPP")
        )
        df["SPP"] = df.pop("SWPP")
        return df


class ReadFERC714(ReadStrategy):
    """
    Reads data from PuDLs FERC 714 based State historical Demand.

    Like ``ReadEia``, the historical calendar is laid onto the model calendar
    with ``_helpers.lay_on_model_calendar``.
    """

    def __init__(self, filepath: str | None = None) -> None:
        super().__init__(filepath)
        self._zone = "state"

    @property
    def zone(self):  # noqa: D102
        return self._zone

    def _read_data(self) -> pd.DataFrame:
        """Reads raw data."""
        if not self.filepath:
            logger.error("Must provide filepath for FERC714 data")
            sys.exit()

        logger.info("Building Load Data using PUDL FERC 714 demand")
        return pd.read_parquet(self.filepath[0], dtype_backend="pyarrow")

    def _format_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Formats raw data."""
        df = data.copy()

        df["State"] = df.state_id_fips.astype(str).str.zfill(2).map(const.STATE_FIPS_2_CODE)
        df = df.drop(columns=["state_id_fips", "demand_mwh"])
        df = df.groupby(["datetime_utc", "State"]).sum().reset_index()

        df = df.rename(columns={"datetime_utc": "snapshot"}).set_index("snapshot")
        df = lay_on_model_calendar(self._format_snapshot_index(df))
        df["fuel"] = "electricity"
        df["sector"] = "all"
        df["subsector"] = "all"
        df["State"] = df.State.map(CODE_2_STATE)

        df = pd.pivot_table(
            df,
            values="scaled_demand_mwh",
            index=["snapshot", "sector", "subsector", "fuel"],
            columns=["State"],
            aggfunc="sum",
        )

        return df.fillna(0).round(2)


class ReadEfs(ReadStrategy):
    """Reads in electrifications future study demand."""

    # Every EFS year is laid on the same synthetic 8760-hour calendar, whose
    # weekend falls on days 1-2, 8-9, ... of the year: January 1 is a Saturday
    # whatever the year label (commercial load bottoms out on those days in
    # every published year).
    FIRST_WEEKDAY: ClassVar[int] = 5  # Saturday

    def __init__(self, filepath: str | None = None, calendar_year: int | None = None) -> None:
        super().__init__(filepath)
        self._zone = "state"
        # weekdays and weekends follow this year's calendar: the weather year,
        # which the renewable and heat-pump profiles are dated by
        self.calendar_year = calendar_year

    @property
    def zone(self):  # noqa: D102
        return self._zone

    def _read_data(self) -> pd.DataFrame:
        if not self.filepath:
            logger.error("Must provide filepath for EFS data")
            sys.exit()

        logger.info("Building Load Data using EFS demand")
        return pd.read_csv(self.filepath, engine="pyarrow").round(3)

    def _format_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Formats raw data."""
        df = data.copy()
        df = self._build_snapshots(df)
        df = self._format_snapshot_index(df).reset_index()
        df = df.rename(columns={"Sector": "sector", "Subsector": "subsector"})
        df["sector"] = df.sector.map(
            {
                "Commercial": "commercial",
                "Residential": "residential",
                "Industrial": "industry",
                "Transportation": "transport",
            },
        )
        df["fuel"] = "electricity"
        df["LoadMW"] = df.LoadMW.astype(float)
        df["State"] = df.State.map(CODE_2_STATE)
        df = pd.pivot_table(
            df,
            values="LoadMW",
            index=["snapshot", "sector", "subsector", "fuel"],
            columns=["State"],
            aggfunc="sum",
        )
        return df

    def _build_snapshots(self, df: pd.DataFrame) -> pd.DataFrame:
        """Builds snapshots based on UTC time."""
        df = self._align_weekdays(df)
        df = self._apply_timezones(df)
        df = self._build_datetime(df)
        return df.set_index("time").sort_index()

    def weekday_shift_days(self) -> int:
        """Days, within +-3, that move the EFS weekends onto the calendar year's."""
        if not self.calendar_year:
            return 0
        jan_1 = pd.Timestamp(year=self.calendar_year, month=1, day=1).dayofweek
        shift = (self.FIRST_WEEKDAY - jan_1) % 7
        return shift - 7 if shift > 3 else shift

    def _align_weekdays(self, df: pd.DataFrame) -> pd.DataFrame:
        """Roll each year's strip by whole days so its weekends match the calendar year.

        The roll is circular within the year; seasonality moves by at most
        three days and holidays keep their EFS position. As 365 days are not
        whole weeks, the day where the year wraps can carry the wrong day type.
        """
        shift_hours = 24 * self.weekday_shift_days()
        if shift_hours:
            df["LocalHourID"] = (df.LocalHourID - 1 + shift_hours) % const.HOURS_PER_YEAR + 1
        return df

    @staticmethod
    def _apply_timezones(df: pd.DataFrame) -> pd.DataFrame:
        """Changes local time to relative time from UTC."""
        # mapper of {state:0} where value is offset from UTC
        utc_shift = {state: _state_utc_offset(state) for state in STATE_TIMEZONE}

        df["utc_shift"] = df.State.map(utc_shift)
        df["UtcHourID"] = df.LocalHourID + df.utc_shift
        df["UtcHourID"] = df.UtcHourID.map(lambda x: x if x < const.HOURS_PER_YEAR + 1 else x - const.HOURS_PER_YEAR)
        df = df.drop(columns=["utc_shift"])
        return df

    @staticmethod
    def _build_datetime(df: pd.DataFrame) -> pd.DataFrame:
        """Builds snapshot from EFS data."""
        # minus 1 cause indexing starts at 1
        df["hoy"] = pd.to_timedelta(df.UtcHourID - 1, unit="h")
        # assign everything 2018 (non-leap year) then correct just the year
        # EFS does not do leap-years, so we must do this
        df["time"] = pd.to_datetime(2018, format="%Y") + df.hoy
        time = pd.to_datetime(
            {
                "year": df.Year,
                "month": df.time.dt.month,
                "day": df.time.dt.day,
                "hour": df.time.dt.hour,
            },
        )
        df["time"] = time
        return df.drop(columns=["Year", "UtcHourID", "hoy"])


class ReadEer(ReadStrategy):
    """Reads state-level EER electricity demand profiles."""

    MODEL_YEARS: ClassVar[tuple[int, ...]] = (2021, 2025, 2030, 2035, 2040, 2045, 2050)
    WEATHER_YEARS: ClassVar[tuple[int, ...]] = (
        2007,
        2008,
        2009,
        2010,
        2011,
        2012,
        2013,
        2016,
        2017,
        2018,
        2019,
        2020,
        2021,
        2022,
        2023,
    )
    HOURS_PER_YEAR: ClassVar[int] = const.HOURS_PER_YEAR
    CST_TO_UTC_SHIFT: ClassVar[int] = 6

    def __init__(
        self,
        filepath: str | None = None,
        planning_horizons: list[int] | None = None,
        renewable_weather_years: list[int] | None = None,
    ) -> None:
        super().__init__(filepath)
        self._zone = "state"
        self.planning_horizons = self._validate_planning_horizons(planning_horizons)
        self.weather_year = self._validate_weather_year(renewable_weather_years)

    @property
    def zone(self):  # noqa: D102
        return self._zone

    @classmethod
    def _validate_planning_horizons(
        cls,
        planning_horizons: list[int] | None,
    ) -> list[int]:
        if not planning_horizons:
            raise ValueError("EER demand requires scenario.planning_horizons.")

        years = [int(year) for year in planning_horizons]
        invalid_years = sorted(set(years) - set(cls.MODEL_YEARS))
        if invalid_years:
            raise ValueError(
                f"EER demand supports planning_horizons {cls.MODEL_YEARS}; "
                f"received unsupported year(s): {invalid_years}.",
            )
        return years

    @classmethod
    def _validate_weather_year(cls, renewable_weather_years: list[int] | None) -> int:
        if not renewable_weather_years:
            raise ValueError(
                "EER demand requires renewable_weather_years with exactly one weather year.",
            )

        years = [int(year) for year in renewable_weather_years]
        if len(years) != 1:
            raise ValueError(
                "EER demand requires exactly one renewable_weather_years entry "
                "because the electrical demand output path is not weather-year specific; "
                f"received {years}.",
            )

        weather_year = years[0]
        if weather_year not in cls.WEATHER_YEARS:
            raise ValueError(
                f"EER demand supports weather years {cls.WEATHER_YEARS}; received {weather_year}.",
            )
        return weather_year

    def _read_data(self) -> dict[int, pd.DataFrame]:
        """Reads EER profiles for each requested model year."""
        if not self.filepath:
            logger.error("Must provide filepath for EER data")
            sys.exit()

        logger.info(f"Building Load Data using EER demand for weather year {self.weather_year}")
        return {year: self._read_model_year(year) for year in self.planning_horizons}

    def _read_model_year(self, model_year: int) -> pd.DataFrame:
        """Read one model year and select the configured weather-year segment."""
        import tables

        start = self.WEATHER_YEARS.index(self.weather_year) * self.HOURS_PER_YEAR
        stop = start + self.HOURS_PER_YEAR

        with tables.open_file(self.filepath, "r") as h5:
            try:
                group = h5.get_node(f"/{model_year}")
            except tables.NoSuchNodeError as exc:
                raise ValueError(
                    f"EER demand file does not contain model year {model_year}.",
                ) from exc

            state_codes = [
                self._decode_hdf_string(column)
                for column in group.columns[:]
                if self._decode_hdf_string(column) != "datetime"
            ]
            data = {
                CODE_2_STATE[state]: np.roll(
                    getattr(group, state)[start:stop],
                    self.CST_TO_UTC_SHIFT,
                )
                for state in state_codes
            }

        return pd.DataFrame(data, index=self._model_year_snapshots(model_year))

    @classmethod
    def _model_year_snapshots(cls, model_year: int) -> pd.DatetimeIndex:
        """Calendar the ``HOURS_PER_YEAR`` strip is laid on for one planning horizon.

        Built with ``get_snapshots`` so it is the network's own calendar:
        February 29 is dropped from leap horizons (2040), which then run
        through December 31. A plain ``date_range(periods=HOURS_PER_YEAR)``
        would instead keep February 29 and stop at December 30, so after
        filtering on the network snapshots the period would be missing 24 hours.
        """
        snapshots = get_snapshots(
            {
                "start": f"{model_year}-01-01",
                "end": f"{model_year + 1}-01-01",
                "inclusive": "left",
            },
        )
        if len(snapshots) != cls.HOURS_PER_YEAR:
            raise ValueError(
                f"EER calendar for {model_year} has {len(snapshots)} hours; expected {cls.HOURS_PER_YEAR}.",
            )
        return snapshots

    @staticmethod
    def _decode_hdf_string(value) -> str:
        if isinstance(value, bytes):
            return value.decode()
        return str(value)

    def _format_data(self, data: dict[int, pd.DataFrame]) -> pd.DataFrame:
        """Formats raw EER data to the demand strategy contract."""
        df = pd.concat(data.values()).sort_index()
        df = self._format_snapshot_index(df)
        df["fuel"] = "electricity"
        df["sector"] = "all"
        df["subsector"] = "all"
        df = df.set_index([df.index, "sector", "subsector", "fuel"])
        return df


class ReadServm(ReadStrategy):
    """Reads CPUC SERVM hourly load for the six California load regions.

    The CPUC publishes one CSV per forecast year
    (``HourlyLoad_CA_Regions_V2025E_2224_Mon_{year}.csv``). Each file stacks 25
    weather years (2000-2024) of a full year of hourly values for every
    (region, component) pair, in fixed Pacific Standard Time with no DST.

    Only ``Net Load`` is the load the model dispatches against, but every
    published component (``Load``, ``BTMPV``, ``EV``, ``DATA_CEN``, ...) is
    carried through on the ``subsector`` index level so the zonal artifact
    stays component-resolved. ``default_subsector`` selects ``Net Load`` at
    disaggregation time.
    """

    MODEL_YEARS: ClassVar[tuple[int, ...]] = (
        2026,
        2028,
        2030,
        2032,
        2035,
        2037,
        2040,
        2042,
        2045,
    )
    WEATHER_YEARS: ClassVar[tuple[int, ...]] = tuple(range(2000, 2025))
    REGIONS: ClassVar[tuple[str, ...]] = ("IID", "LADWP", "NCNC", "PGE", "SCE", "SDGE")

    # First seven columns are the (Weather Year, Season, Month, Day,
    # Day of Month, Hour, Hour of Day) calendar block. They must be selected
    # positionally: "Hour of Day" carries the stray upper-level labels
    # ('Region', 'Unit Type'), so testing the upper levels for blankness
    # misses it.
    INDEX_COLUMNS: ClassVar[int] = 7
    INDEX_NAMES: ClassVar[tuple[str, ...]] = (
        "Weather Year",
        "Season",
        "Month",
        "Day",
        "Day of Month",
        "Hour",
        "Hour of Day",
    )
    WEATHER_YEAR_COLUMN: ClassVar[str] = "Weather Year"
    LOAD_COMPONENT: ClassVar[str] = "Net Load"
    default_subsector: ClassVar[str | None] = "Net Load"

    HOURS_PER_YEAR: ClassVar[int] = const.HOURS_PER_YEAR
    # SERVM strips are fixed PST (UTC-8) with no daylight-saving transition.
    # Verified empirically against the BTMPV solar-noon centroid, which sits at
    # hour 12.5 in December and 12.7 in July - a DST-observing series would move
    # by a full hour between the two.
    PST_TO_UTC_SHIFT: ClassVar[int] = 8

    # The forecast year is the trailing "_YYYY" of the basename. Anchoring on
    # the extension keeps the vintage tag ("V2025E") out of the match.
    FILENAME_YEAR: ClassVar[str] = r"_(\d{4})\.csv$"

    def __init__(
        self,
        filepath: str | list[str] | None = None,
        planning_horizons: list[int] | None = None,
        servm_weather_years: list[int] | None = None,
        renewable_weather_years: list[int] | None = None,
        snapshots: pd.MultiIndex | pd.DatetimeIndex | None = None,
    ) -> None:
        super().__init__(filepath)
        self._zone = "servm"
        self.planning_horizons = self._validate_planning_horizons(planning_horizons)
        self.weather_year = self._validate_weather_years(
            servm_weather_years,
            renewable_weather_years,
        )
        self.period_snapshots = self._validate_snapshots(snapshots)
        self.files = self._index_files_by_year(filepath)

    @property
    def zone(self):  # noqa: D102
        return self._zone

    @classmethod
    def _validate_planning_horizons(
        cls,
        planning_horizons: list[int] | None,
    ) -> list[int]:
        if not planning_horizons:
            raise ValueError("SERVM demand requires scenario.planning_horizons.")

        years = [int(year) for year in planning_horizons]
        invalid_years = sorted(set(years) - set(cls.MODEL_YEARS))
        if invalid_years:
            raise ValueError(
                f"SERVM demand supports planning_horizons {cls.MODEL_YEARS}; "
                f"received unsupported year(s): {invalid_years}.",
            )
        return years

    @classmethod
    def _validate_weather_years(
        cls,
        servm_weather_years: list[int] | None,
        renewable_weather_years: list[int] | None = None,
    ) -> int:
        if not servm_weather_years:
            raise ValueError(
                "SERVM demand requires electricity.demand.scenario.servm_weather_years with exactly one weather year.",
            )

        years = [int(year) for year in servm_weather_years]
        if len(years) > 1:
            raise NotImplementedError(
                "multiple electricity.demand.scenario.servm_weather_years requires "
                "stochastic scenarios (phase 3); the electrical demand output path is "
                f"not weather-year specific, so only one entry can be built. Received {years}.",
            )

        weather_year = years[0]
        if weather_year not in cls.WEATHER_YEARS:
            raise ValueError(
                f"SERVM demand supports weather years {cls.WEATHER_YEARS}; received {weather_year}.",
            )

        if renewable_weather_years:
            renewable = {int(year) for year in renewable_weather_years}
            if renewable != {weather_year}:
                logger.warning(
                    "SERVM weather year %s does not match renewable_weather_years %s. "
                    "Load and renewable profiles will be drawn from different weather "
                    "years; set them equal unless the mismatch is intentional.",
                    weather_year,
                    sorted(renewable),
                )

        return weather_year

    def _validate_snapshots(
        self,
        snapshots: pd.MultiIndex | pd.DatetimeIndex | None,
    ) -> dict[int, pd.DatetimeIndex]:
        """Group the network snapshots by investment period.

        SERVM strips carry no usable absolute calendar of their own (see
        :meth:`_assign_snapshots`), so the model's own snapshots are the only
        source of timestamps and are therefore required.
        """
        if snapshots is None or len(snapshots) == 0:
            raise ValueError(
                "SERVM demand requires the network snapshots to map its hourly strips onto; none were provided.",
            )

        if isinstance(snapshots, pd.MultiIndex):
            periods = np.asarray(snapshots.get_level_values(0))
            stamps = pd.DatetimeIndex(snapshots.get_level_values(-1))
        else:
            stamps = pd.DatetimeIndex(snapshots)
            periods = np.asarray(stamps.year)

        by_period = {}
        for period in pd.unique(periods):
            by_period[int(period)] = stamps[periods == period]

        missing = sorted(set(self.planning_horizons) - set(by_period))
        if missing:
            raise ValueError(
                f"Network snapshots contain no timesteps for planning horizon(s) {missing}; "
                f"found periods {sorted(by_period)}.",
            )
        return by_period

    def _index_files_by_year(self, filepath: str | list[str] | None) -> dict[int, str]:
        """Map each input file to the forecast year parsed out of its basename.

        Indexing on the parsed year rather than on list order keeps the reader
        correct however snakemake happens to order ``demand_files``.
        """
        if not filepath:
            raise ValueError("Must provide filepath(s) for SERVM data.")

        files = [filepath] if isinstance(filepath, str) else list(filepath)

        indexed: dict[int, str] = {}
        for f in files:
            match = re.search(self.FILENAME_YEAR, Path(f).name)
            if not match:
                raise ValueError(
                    f"Cannot parse a forecast year out of SERVM filename '{Path(f).name}'; "
                    "expected it to end in '_YYYY.csv'.",
                )
            year = int(match.group(1))
            if year in indexed and indexed[year] != f:
                raise ValueError(
                    f"Two SERVM files claim forecast year {year}: {indexed[year]} and {f}.",
                )
            indexed[year] = f

        missing = sorted(set(self.planning_horizons) - set(indexed))
        if missing:
            raise ValueError(
                f"No SERVM load file provided for planning horizon(s) {missing}; "
                f"the supplied files cover {sorted(indexed)}.",
            )
        return indexed

    def _read_data(self) -> dict[int, pd.DataFrame]:
        """Reads SERVM profiles for each requested model year."""
        logger.info(
            f"Building Load Data using CPUC SERVM demand for weather year {self.weather_year}",
        )
        return {year: self._read_model_year(year) for year in self.planning_horizons}

    @staticmethod
    def _normalize_column(column: tuple) -> tuple[str, str, str]:
        """Blank out pandas' placeholder labels for empty header cells."""
        return tuple("" if str(level).startswith("Unnamed:") else str(level).strip() for level in column)

    def _split_header(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split the three-row header into the calendar block and the data block."""
        index_block = raw.iloc[:, : self.INDEX_COLUMNS].copy()
        index_names = [str(column[-1]).strip() for column in index_block.columns]
        if tuple(index_names) != self.INDEX_NAMES:
            raise ValueError(
                f"SERVM index columns changed: expected {self.INDEX_NAMES}, found {tuple(index_names)}.",
            )
        index_block.columns = index_names

        data_block = raw.iloc[:, self.INDEX_COLUMNS :].copy()
        data_block.columns = pd.MultiIndex.from_tuples(
            [self._normalize_column(column) for column in data_block.columns],
            names=["region", "unit_type", "component"],
        )
        return index_block, data_block

    def _validate_components(self, columns: pd.MultiIndex, filepath: str) -> None:
        """Every modeled region must publish the modeled load component."""
        available = set(zip(columns.get_level_values("region"), columns.get_level_values("component"), strict=True))
        missing = [
            (region, self.LOAD_COMPONENT) for region in self.REGIONS if (region, self.LOAD_COMPONENT) not in available
        ]
        if missing:
            raise ValueError(
                f"SERVM file '{filepath}' is missing the '{self.LOAD_COMPONENT}' column for "
                f"region(s) {[region for region, _ in missing]}. The published column layout "
                "has changed; the reader must be updated before these results can be trusted.",
            )

    def _read_model_year(self, model_year: int) -> pd.DataFrame:
        """Read one forecast year and cut out the configured weather year."""
        filepath = self.files[model_year]
        raw = pd.read_csv(filepath, header=[0, 1, 2], low_memory=False)
        index_block, data_block = self._split_header(raw)
        self._validate_components(data_block.columns, filepath)

        weather_years = pd.to_numeric(
            index_block[self.WEATHER_YEAR_COLUMN],
            errors="coerce",
        )
        block = data_block.loc[(weather_years == self.weather_year).to_numpy()]
        if len(block) != self.HOURS_PER_YEAR:
            raise ValueError(
                f"SERVM file '{filepath}' holds {len(block)} rows for weather year "
                f"{self.weather_year}; expected {self.HOURS_PER_YEAR}.",
            )

        block = block.astype(float)
        rolled = pd.DataFrame(
            np.roll(block.to_numpy(), self.PST_TO_UTC_SHIFT, axis=0),
            columns=block.columns,
        )
        rolled.index = self._assign_snapshots(model_year)
        return self._to_long_format(rolled)

    def _assign_snapshots(self, model_year: int) -> pd.DatetimeIndex:
        """Map the hourly strip positionally onto this period's snapshots.

        The strip is assigned by position rather than by rebuilding a calendar,
        because neither calendar is the model's. ``get_snapshots`` drops
        February 29 from leap planning horizons, so a synthesised
        ``date_range(f"{year}-01-01", periods=HOURS_PER_YEAR)`` would run one day
        short of the network's own December 31 for 2028/2032/2040. Two calendar
        misalignments are accepted as a consequence, and are immaterial for an
        hourly capacity-expansion model:

        1. SERVM lays its hours on a synthetic Monday-start calendar, so
           weekday-versus-weekend hours do not line up with the real weekdays of
           the planning horizon.
        2. For a leap *weather* year the strip contains February 29 and omits
           December 31, while the model snapshots do the opposite. Every hour
           from February 29 on therefore lands one calendar day later than it
           sat in the source file (February 29 takes the 1 March label). This
           is the rule of ``_helpers.weather_year_hours``, which every
           weather-driven input follows.
        """
        snapshots = self.period_snapshots[model_year]
        if len(snapshots) != self.HOURS_PER_YEAR:
            raise ValueError(
                f"Planning horizon {model_year} has {len(snapshots)} snapshots; SERVM "
                f"demand needs a full {self.HOURS_PER_YEAR}-hour year to map onto.",
            )
        return pd.DatetimeIndex(snapshots, name="snapshot")

    def _to_long_format(self, df: pd.DataFrame) -> pd.DataFrame:
        """Move the component level onto the index, keeping regions as columns."""
        components = list(dict.fromkeys(df.columns.get_level_values("component")))

        frames = {}
        for component in components:
            subset = df.loc[:, df.columns.get_level_values("component") == component]
            subset.columns = pd.Index(subset.columns.get_level_values("region"), name=None)
            if subset.columns.has_duplicates:
                duplicates = sorted(subset.columns[subset.columns.duplicated()].unique())
                raise ValueError(
                    f"SERVM component '{component}' appears more than once for region(s) {duplicates}.",
                )
            frames[component] = subset

        # Components missing for a region (EV and friends exist only for
        # PGE/SCE/SDGE) align to NaN, which is the honest reading of "not
        # published" and never reaches the model: only LOAD_COMPONENT, present
        # everywhere, is disaggregated.
        long = pd.concat(frames, names=["subsector"])
        return long.reorder_levels(["snapshot", "subsector"]).sort_index()

    def _format_data(self, data: dict[int, pd.DataFrame]) -> pd.DataFrame:
        """Formats raw SERVM data to the demand strategy contract."""
        df = pd.concat(data.values()).reset_index()
        # snapshots are taken from the network, so they are datetimes already;
        # _format_snapshot_index() cannot be used here because MultiIndex
        # set_levels() requires unique level values.
        df["snapshot"] = pd.to_datetime(df["snapshot"])
        df["sector"] = "all"
        df["fuel"] = "electricity"
        return df.set_index(["snapshot", "sector", "subsector", "fuel"]).sort_index()


class ReadEulp(ReadStrategy):
    """Reads in End Use Load Profile data."""

    # ResStock/ComStock aggregates stamp every state in EST (UTC-5), not local
    # time: the residential night-time minimum sits at hour 6 for CA/WA, 5 for
    # CO and 4 for TX, i.e. local 03:00 read on a single Eastern clock.
    EST_TO_UTC_SHIFT: ClassVar[int] = 5

    def __init__(self, filepath: str | list[str], stock: str) -> None:
        super().__init__(filepath)
        assert stock in ("res", "com")
        self._stock = stock
        self._zone = "state"

    @property
    def zone(self):  # noqa: D102
        return self._zone

    @property
    def stock(self):
        """Data is from ResStock or ComStock."""
        if self._stock == "res":
            return "residential"
        elif self._stock == "com":
            return "commercial"
        else:
            raise NotImplementedError

    def _read_data(self) -> dict[str, pd.DataFrame]:
        files = [self.filepath] if isinstance(self.filepath, str) else self.filepath
        data = {}
        for f in files:
            state = self._extract_state(f)
            data[state] = pd.read_csv(f, index_col="timestamp", parse_dates=True)
        return data

    def _format_data(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        data = self._apply_timeshift(data)
        df = self._collapse_data(data)
        df["fuel"] = df.fuel.map(
            {
                "electricity": "electricity",
                "cooling": "cool",
                "heating": "heat",
                "water_heating": "water_heat",
                "space_heating": "space_heat",
                "gas_other": "gas_other",
            },
        )
        assert not df.fuel.isna().any()
        df["sector"] = self.stock
        df["subsector"] = "all"
        df = df.pivot_table(
            index=["snapshot", "sector", "subsector", "fuel"],
            values="value",
            columns="state",
            aggfunc="sum",
        )
        df = df.rename(columns=CODE_2_STATE)
        assert len(df.index.get_level_values("snapshot").unique()) == const.HOURS_PER_YEAR
        assert not df.empty
        return df

    @staticmethod
    def _extract_state(filepath: str) -> str:
        return Path(filepath).stem

    @classmethod
    def _apply_timeshift(cls, data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Roll each state's EST strip forward onto the UTC snapshots.

        The roll is circular, as for EER and SERVM: the last hours of December
        31 wrap to the start of January 1 of the same profile year.
        """
        return {
            state: pd.DataFrame(
                np.roll(df.to_numpy(), cls.EST_TO_UTC_SHIFT, axis=0),
                index=df.index,
                columns=df.columns,
            )
            for state, df in data.items()
        }

    @staticmethod
    def _collapse_data(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        dfs = []
        for state, state_df in data.items():
            df = (
                state_df.melt(
                    var_name="fuel",
                    value_name="value",
                    ignore_index=False,
                )
                .reset_index()
                .rename(columns={"timestamp": "snapshot"})
            )
            df["state"] = state
            dfs.append(df)
        return pd.concat(dfs)


class ReadCliu(ReadStrategy):
    """
    Reads in county level industry data.

    Data is taken from:
    - County level industrual use to get annual energy breakdown by fuel
    - EPRI load profile to get hourly load profiles
    - MECS is used to scale county level data

    Sources:
    - https://data.nrel.gov/submissions/97
    - https://www.eia.gov/consumption/manufacturing/data/2014/#r3 (Table 3.2)
    - https://loadshape.epri.com/enduse
    - https://github.com/NREL/Industry-Energy-Tool/
    """

    # EPRI shapes are given for the pre-2006 NERC regions and WSCC sub-regions.
    # Each contiguous state is assigned to exactly one region; a state split
    # between regions goes to the one holding most of its load: MI (UP in MAIN),
    # PA (west in ECAR), MO (west in SPP), MT (east in MAPP), NM (east in SPP),
    # WY (west in NWP), NV (south in RA), TX (panhandle in SPP).
    EPRI_NERC_2_STATE: ClassVar[dict[str, list[str]]] = {
        "ECAR": ["IN", "KY", "MI", "OH", "WV"],
        "ERCOT": ["TX"],
        "MAAC": ["DE", "MD", "NJ", "PA"],
        "MAIN": ["IL", "MO", "WI"],
        "MAPP": ["IA", "MN", "ND", "NE", "SD"],
        "NYPCC_NY": ["NY"],
        "NPCC_NE": ["CT", "MA", "ME", "NH", "RI", "VT"],
        "SERC_STV": ["AL", "GA", "MS", "NC", "SC", "TN", "VA"],
        "SERC_FL": ["FL"],
        "SPP": ["AR", "KS", "LA", "OK"],
        "WSCC_NWP": ["ID", "MT", "OR", "UT", "WA"],
        "WSCC_RA": ["AZ", "CO", "NM", "WY"],
        "WSCC_CNV": ["CA", "NV"],
    }

    #: EPRI day type used for weekdays and for weekend days.
    EPRI_WEEKDAY = "AverageWeekday"
    EPRI_WEEKEND = "AverageWeekend"

    # https://www.epri.com/research/products/000000003002018167
    EPRI_SEASON_2_MONTH: ClassVar[dict[str, list[int]]] = {
        "Peak": [5, 6, 7, 8, 9],  # may -> sept
        "OffPeak": [1, 2, 3, 4, 10, 11, 12],  # oct -> april
    }

    EPRI_ENDUSE: ClassVar[dict[str, str]] = {
        "HVAC": "electricity",
        "Lighting": "electricity",
        "MachineDrives": "electricity",
        "ProcessHeating": "heat",
    }

    YEAR = 2014  # default year for CLIU

    def __init__(
        self,
        filepath: str | list[str],
        epri_filepath: str | None = None,
        mecs_filepath: str | None = None,
        fips_filepath: str | None = None,
        calendar_year: int | None = None,
    ) -> None:
        super().__init__(filepath)
        self._epri_filepath = epri_filepath
        self._mecs_filepath = mecs_filepath
        self._fips_filepath = fips_filepath
        # weekdays and weekends follow this year's calendar: the weather year,
        # which the renewable and heat-pump profiles are dated by
        self._calendar_year = calendar_year if calendar_year else self.YEAR
        self._zone = "state"

    @property
    def zone(self):  # noqa: D102
        return self._zone

    def _read_data(self) -> Any:
        """Unzipped 'County_industry_energy_use.gz' csv file."""
        df = pd.read_csv(
            self.filepath,
            dtype={
                "fips_matching": int,
                "naics": int,
                "Coal": float,
                "Coke_and_breeze": float,
                "Diesel": float,
                "LPG_NGL": float,
                "MECS_NAICS": float,
                "MECS_Region": str,
                "Natural_gas": float,
                "Net_electricity": float,
                "Other": float,
                "Residual_fuel_oil": float,
                "Total": float,
                "fipscty": int,
                "fipstate": int,
                "subsector": int,
            },
        )
        df["fipstate"] = df.fipstate.map(lambda x: const.FIPS_2_STATE[f"{x:02d}"].title())
        return df

    def _format_data(self, county_demand: Any, scale_mecs: bool = True) -> pd.DataFrame:
        annual_demand = self._group_by_naics(county_demand, group_by_subsector=False)
        if scale_mecs:
            assert self._mecs_filepath, "Must provide MECS data"
            assert self._fips_filepath, "Must provide FIPS data"
            mecs = self._read_mecs_data()
            fips = self._read_fips_data()
            annual_demand = self._apply_mecs(annual_demand, mecs, fips)
        annual_demand = self._group_by_fuels(annual_demand) * TBTU_2_MWH
        profiles = self.get_demand_profiles(add_lpg=True)
        return self._apply_profiles(annual_demand, profiles)

    def get_demand_profiles(self, add_lpg: bool = True):
        """Public method to extract EPRI data."""
        if not self._epri_filepath:
            logger.warning("No EPRI profiles provided")
            return
        df = self._read_epri_data(profile_only=False)
        df = self._format_epri_data(df, abrv=False)
        df = self._add_epri_snapshots(df)
        if add_lpg:
            df = self._add_lpg_epri(df)
        return self._norm_epri_data(df)

    def _apply_profiles(
        self,
        annual_demand: pd.DataFrame,
        profiles: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Applies profile data to annual demand data.

        This is quite a heavy operation, as it can be up to a full year of hourly records,
        3000+ counties, 50+ subsectors and 4 fuels.
        """

        def profile_2_xarray(df: pd.DataFrame) -> xr.Dataset:
            """Converts EPRI profiles to dataset."""
            assert all(x in ("snapshot", "state") for x in df.index.names)
            assert all(x in ("electricity", "cool", "heat", "lpg") for x in df.columns)
            return xr.Dataset.from_dataframe(df)

        def annual_demand_2_xarray(df: pd.DataFrame) -> xr.Dataset:
            """Converts CLIU profiles to dataset."""
            assert all(x in ("state", "sector", "subsector", "end_use", "county") for x in df.index.names)
            assert all(x in ("electricity", "cool", "heat", "lpg") for x in df.columns)
            return xr.Dataset.from_dataframe(df)

        def remove_counties(df: pd.DataFrame) -> pd.DataFrame:
            """Removes counties to reduce data."""
            indices = df.index.names
            df.index = df.index.droplevel("county")
            return df.reset_index().groupby([x for x in indices if x != "county"]).sum()

        def check_variables(ds: xr.Dataset) -> xr.Dataset:
            """Confirms all data variables are present."""
            assert "electricity" in ds.data_vars

            for fuel in ("heat", "cool", "lpg"):
                if fuel not in ds.data_vars:
                    var = {fuel: ds["electricity"] * 0}
                    ds = ds.assign(var)

            return ds

        annual_demand = remove_counties(annual_demand)  # TODO: retain county data
        annual_demand = annual_demand_2_xarray(annual_demand)
        profiles = profile_2_xarray(profiles)

        annual_demand = check_variables(annual_demand)
        profiles = check_variables(profiles)

        demand = profiles * annual_demand
        dims = [x for x in demand.sizes]

        # TODO: add county arregation
        if "county" in dims:
            indices = dims.remove("state")
            columns = "county"
        else:
            indices = dims
            columns = "state"

        demand = (
            demand.to_dataframe()
            .reset_index()
            .melt(id_vars=indices, var_name="fuel")
            .pivot(index=["snapshot", "sector", "subsector", "fuel"], columns=columns)
        )
        demand.columns = demand.columns.droplevel(level=None)

        return demand

    @staticmethod
    def _group_by_naics(
        data: pd.DataFrame,
        group_by_subsector: bool = True,
    ) -> pd.DataFrame:
        """
        Groups by naics level 2 values (subsector) in TBtu.

        If group_by_subsector, all subsectors are collapsed into each
        other
        """
        df = data.rename(columns={"fips_matching": "county", "fipstate": "state"})
        df = df.drop(
            columns=["naics", "MECS_NAICS", "MECS_Region", "fipscty"],
        )

        if group_by_subsector:
            df["subsector"] = df.subsector.map(NAICS)
        else:
            df["subsector"] = "all"

        df["sector"] = "industry"

        return df.groupby(["county", "state", "sector", "subsector"]).sum()

    @staticmethod
    def _group_by_fuels(data: pd.DataFrame) -> pd.DataFrame:
        """Groups in electricity, heat, cool, and lpg."""
        df = data.copy()
        df["electricity"] = df["Net_electricity"] + df["Other"].div(3)
        df["heat"] = df["Coal"] + df["Coke_and_breeze"] + df["Natural_gas"] + df["Other"].div(3)
        df["cool"] = 0
        df["lpg"] = df["LPG_NGL"] + df["Residual_fuel_oil"] + df["Other"].div(3)
        return df[["electricity", "heat", "cool", "lpg"]]

    def _read_epri_data(self, profile_only=True) -> pd.DataFrame:
        """
        Reads EPRI shapes.

        If profile only, daily normalized data is provided, without
        magnitudes
        """
        dtypes = {f"HR{x}": float for x in range(1, 25)}
        dtypes.update(
            {
                "Region": str,
                "Season": str,
                "Day Type": str,
                "Sector": str,
                "End Use": str,
                "Scale Multiplier": float,
            },
        )
        df = pd.read_csv(self._epri_filepath, dtype=dtypes)

        if not profile_only:
            cols_2_scale = [f"HR{x}" for x in range(1, 25)]
            df[cols_2_scale] = df[cols_2_scale].mul(df["Scale Multiplier"], axis=0)

        return df.drop(columns="Scale Multiplier")

    def _format_epri_data(self, data: pd.DataFrame, abrv: bool = True) -> pd.DataFrame:
        """
        Formats EPRI into following dataframe.

        abrv: bool = True
            Keep abreviated state name, else replace with full name

        |       |       |                |      | electricity | heat    |
        | state | month | day_type       | hour |             |         |
        |-------|-------|----------------|------|-------------|---------|
        | AL    |   1   | AverageWeekday |   0  | 0.70        |  0.80   |
        | AL    |   1   | AverageWeekday |   1  | 0.75        |  0.82   |
        | ...   |       |                |      |             |         |
        | WY    |   12  | AverageWeekend |  23  | 0.40        |  0.45   |

        Weekend shapes are scaled against the weekday peak, so their lower
        level is kept. Hours are UTC. EPRI shapes are in local time (every NERC region, Pacific
        to Eastern, bottoms out at HR5 and peaks at HR13), so each state's
        typical day is rotated forward by its UTC offset. The rotation wraps
        within the day; as every day of a season repeats the same shape, this
        only differs from a true roll in the few hours that straddle the
        Peak/OffPeak season change.
        """
        day_types = [self.EPRI_WEEKDAY, self.EPRI_WEEKEND]
        missing = set(day_types) - set(data["Day Type"])
        if missing:
            raise ValueError(
                f"EPRI load shapes lack day type(s) {sorted(missing)}; re-run the retrieve_epri_load_shapes rule.",
            )
        df = data[data["Day Type"].isin(day_types)].copy()
        df["end_use"] = df["End Use"].map(self.EPRI_ENDUSE)
        df["state"] = df.Region.map(self.EPRI_NERC_2_STATE)
        df["month"] = df.Season.map(self.EPRI_SEASON_2_MONTH)
        df = (
            df.rename(columns={"Day Type": "day_type"})
            .explode("state")
            .explode("month")
            .drop(
                columns=[
                    "Sector",
                    "End Use",
                    "Region",
                    "Season",
                ],
            )
            .groupby(["state", "month", "day_type", "end_use"])
            .mean()
        )
        df = (
            df.rename(
                columns={x: int(x.replace("HR", "")) - 1 for x in df.columns},
            )  # start hour is zero
            .reset_index()
            .melt(id_vars=["state", "month", "day_type", "end_use"], var_name="hour")
            .assign(hour=lambda x: (x.hour.astype(int) + x.state.map(_state_utc_offset)) % 24)
            .pivot(index=["state", "month", "day_type", "hour"], columns=["end_use"])
        )
        df.columns = df.columns.droplevel(0)  # drops name "value"
        df.columns.name = ""
        if abrv:
            return df
        else:
            return df.rename(index=CODE_2_STATE, level="state")

    def _add_epri_snapshots(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Sets up epri data with snapshots.

        |       |                     | electricity | heat    |
        | state | snapshot            |             |         |
        |-------|---------------------|-------------|---------|
        | AL    | 2014-01-01 00:00:00 | 0.70        |  0.80   |
        | AL    | 2014-01-01 01:00:00 | 0.75        |  0.82   |
        | ...   |                     |             |         |
        | WY    | 2014-12-31 23:00:00 | 0.80        |  0.85   |

        A day takes the weekend shape when its date falls on a Saturday or
        Sunday in the calendar year (the weather year), so industrial weekends
        line up with the weekends of the weather the renewable profiles come
        from. Snapshots are labelled in ``YEAR`` and later moved to each
        planning horizon by month and day.
        """

        def get_days_in_month(year: int, month: int) -> list[int]:
            return [x for x in range(1, calendar.monthrange(year, month)[1] + 1)]

        df = data.copy().reset_index()
        df["day"] = 1
        df["year"] = self.YEAR
        df["day"] = df.month.map(lambda x: get_days_in_month(self.YEAR, x))
        df = df.explode("day")
        weekday = pd.to_datetime(
            pd.DataFrame({"year": self._calendar_year, "month": df.month.astype(int), "day": df.day.astype(int)}),
        ).dt.dayofweek
        df = df[df.day_type == np.where(weekday >= 5, self.EPRI_WEEKEND, self.EPRI_WEEKDAY)]
        df["snapshot"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
        return df.set_index(["state", "snapshot"]).drop(
            columns=["year", "month", "day", "hour", "day_type"],
        )

    @staticmethod
    def _norm_epri_data(data: pd.DataFrame) -> pd.DataFrame:
        normed = []
        for state in data.index.get_level_values("state").unique():
            df = data.xs(state, level="state", drop_level=False)
            normed.append(df.apply(lambda x: x / x.sum()))
        return pd.concat(normed)

    @staticmethod
    def _add_lpg_epri(df: pd.DataFrame) -> pd.DataFrame:
        """Adds an LPG column of data as an average."""
        df["lpg"] = df.mean(axis=1)
        return df

    def _read_mecs_data(self) -> pd.DataFrame:
        """
        Reads MECS data; units of TBTU.

        Adapted from:
        https://github.com/NREL/Industry-Energy-Tool/blob/master/data_foundation/data_comparison/compare_mecs.py
        """
        cols_renamed = {
            "Code(a)": "NAICS",
            "Electricity(b)": "Net_electricity",
            "Fuel Oil": "Residual_fuel_oil",
            "Fuel Oil(c)": "Diesel",
            "Gas(d)": "Natural_gas",
            "natural gasoline)(e)": "LPG_NGL",
            "and Breeze": "Coke_and_breeze",
            "Other(f)": "Other",
        }

        mecs = (
            pd.read_excel(self._mecs_filepath, sheet_name="table 3.2", header=10)
            .rename(columns=cols_renamed)
            .dropna(axis=0, how="all")
        )
        # >7 filters out all naics codes
        mecs["Region"] = mecs[mecs.Total.apply(lambda x: len(str(x)) > 7)].Total
        mecs["Region"] = mecs.Region.ffill()
        mecs = mecs.dropna(axis=0).drop("Subsector and Industry", axis=1)
        mecs["NAICS"] = mecs.NAICS.astype(int)
        mecs = mecs.set_index(["Region", "NAICS"], drop=True).replace({"*": "0", "Q": "0", "W": "0"}).astype(float)
        assert not mecs.isna().any().any()
        return mecs

    def _apply_mecs(
        self,
        cliu: pd.DataFrame,
        mecs: pd.DataFrame,
        fips: pd.DataFrame,
    ) -> pd.DataFrame:
        """Scales CLIU data by MECS data."""

        def assign_mecs_regions(cliu: pd.DataFrame, fips: pd.DataFrame) -> pd.DataFrame:
            """Adds a mecs column to the cliu df with associated fips region."""
            df = cliu.copy()
            df["Region"] = df.index.get_level_values("state").map(
                fips.set_index("state")["mecs"].to_dict(),
            )
            return df

        def get_cliu_totals(cliu: pd.DataFrame, fips: pd.DataFrame) -> pd.DataFrame:
            """
            Gets regional energy totals for the year per fuel from CLIU.

            |           | Coal | Coke_and_breeze | Diesel | LPG_NGL | Natural_gas | Net_electricity | Other | Residual_fuel_oil | Total |
            |-----------|------|-----------------|--------|---------|-------------|-----------------|-------|-------------------|-------|
            | Midwest   | 462  | 23              | 377    | 97      | 2249        | 1188            | 806   | 15                | 5220  |
            | Northeast | 72   | 5               | 162    | 20      | 609         | 308             | 325   | 32                | 1536  |
            | South     | 406  | 7               | 511    | 55      | 4376        | 1502            | 2823  | 66                | 9749  |
            | West      | 167  | 1               | 321    | 26      | 1567        | 582             | 619   | 33                | 3320  |
            """
            df = cliu.copy()
            df = assign_mecs_regions(df, fips)
            return df.reset_index(drop=True).groupby("Region").sum()

        def get_mecs_totals(mecs: pd.DataFrame) -> pd.DataFrame:
            """Gets regional energy totals for the year per fuel from MECS."""
            df = mecs.copy()
            df = df.reset_index().drop(columns=["NAICS"])
            df["Region"] = df.Region.map(lambda x: x.split(" ")[0])
            df = df[df.Region != "Total"].copy()
            return df.groupby("Region").sum()

        def get_scaling_factors(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
            """Gets factor to multiply df1 by to become df2."""
            assert all([x in df2.columns for x in df1.columns])
            assert all([x in df2.index for x in df1.index.unique()])
            return df2.div(df1)

        def scale_industrial_demand(
            cliu: pd.DataFrame,
            factor: pd.DataFrame,
        ) -> pd.DataFrame:
            fuels = cliu.columns
            cliu = assign_mecs_regions(cliu, fips)
            for fuel in fuels:
                cliu["scale"] = cliu.Region.map(factor[fuel])
                cliu[fuel] *= cliu.scale
            return cliu.drop(columns=["Region", "scale"])

        cliu_totals = get_cliu_totals(cliu, fips)
        mecs_total = get_mecs_totals(mecs)
        scaling_factors = get_scaling_factors(cliu_totals, mecs_total)
        return scale_industrial_demand(cliu, scaling_factors)

    def _read_fips_data(self) -> pd.DataFrame:
        """Reads FIPS data."""
        return (
            pd.read_csv(self._fips_filepath)
            .drop(columns=["FIPS_County", "FIPS State"])
            .rename(
                columns={
                    "State": "state",
                    "County_Name": "county",
                    "COUNTY_FIPS": "county_code",
                    "MECS_Region": "mecs",
                },
            )
        )


class ReadTransportEfsAeo(ReadStrategy):
    """EFS and AEO data for transportation.

    This will take EFS charging profiles and apply state level VMT
    statistics to calculate 100% electrified profiles.

    Operational requirements to meet this load curve from both LPG and EVs are
    applied in 'add_sectors.py' via 'build_transportation.py'

    - filepath: str
        path to a user defined file that has breakdown of state level VMT by
        vehicle type.
        Default data is based on transportation emissions at:
        https://www.eia.gov/state/seds/data.php?incfile=/state/seds/sep_fuel/html/fuel_te.html&sid=US
        Alternatively, can use VMT values from:
        https://www.fhwa.dot.gov/policyinformation/travel_monitoring/tvt.cfm
    - api: str
        EIA API to extract national level VMT data
    - efs_path: str
        path to efs file to extract load profiles at a state level
    - calendar_year: int
        year whose weekdays the EFS charging profiles are aligned to
    """

    # TODO: extract this out directly from EFS
    efs_years: ClassVar[list[int]] = [2018, 2020, 2022, 2024, 2030, 2040, 2050]

    def __init__(self, filepath: str, api: str, efs_path: str, calendar_year: int | None = None) -> None:
        """Filepath is state level breakdown of VMT by vehicle type."""
        super().__init__(filepath)
        self._zone = "state"
        # self.units = "VMT"
        self.efs_path = efs_path
        self.api = api
        self.calendar_year = calendar_year

        # read in annual demand and profiles
        self.aeo_demand = self._read_demand_aeo()
        self.efs_profile = self._read_efs_data()

    @property
    def zone(self):  # noqa: D102
        return self._zone

    @staticmethod
    def _assign_vehicle_type(vehicle: str) -> str:
        """Coordinates vehicle names."""
        match vehicle:
            case v if v.startswith(("light_duty", "light-duty vehicles", "Light-Duty")):
                return "light_duty"
            case v if v.startswith(
                ("med_duty", "medium-duty trucks", "Commercial Light"),
            ):
                return "med_duty"
            case v if v.startswith(
                ("heavy_duty", "heavy-duty trucks", "Freight Trucks"),
            ):
                return "heavy_duty"
            case v if v.startswith(("buses", "other", "Bus")):
                return "bus"
            case _:
                # logger.warning(f"Can not match {v}")
                return v

    def _read_data(self) -> pd.DataFrame:
        """
        Will return VMT by state and vehicle type. The sum of each vehicle type
        over all states will be 100%.

        |                     |            | Percent |
        |---------------------|------------|---------|
        | Vehicle             | State      |         |
        |---------------------|------------|---------|
        | light-duty vehicles | Alabama    | 2.5     |
        | medium-duty trucks  | Oregon     | 5       |
        | heavy-duty trucks   | Washington | 2       |
        | ...                 | ...        | ...     |
        | other               | Texas      | 1.5     |
        """
        df = pd.read_csv(self.filepath, index_col=0, header=0)

        # check as these are user defined
        totals = df.sum()
        assert all(totals > 99.99) and all(totals < 100.01)

        df = df.T
        df.index.name = "vehicle"
        df.index = df.index.map(self._assign_vehicle_type)
        df = (
            df.reset_index()
            .melt(id_vars="vehicle", var_name="state", value_name="percent")
            .set_index(["vehicle", "state"])
        )

        return df

    @staticmethod
    def _uniform_if_empty(df: pd.DataFrame) -> pd.DataFrame:
        """Uniform distribution if all values are 0 per year.

        Checks at a per year and per vehicle class level.
        """
        years = df.index.get_level_values("snapshot").year.unique()
        vehicles = df.index.get_level_values("subsector").unique()
        dfs = []
        for year in years:
            yearly_dfs = []
            for vehicle in vehicles:
                temp = df[
                    (df.index.get_level_values("snapshot").year == year)
                    & (df.index.get_level_values("subsector") == vehicle)
                ].copy()
                for state in temp.columns:
                    if temp[state].sum() < 0.999:
                        temp[state] = round(1 / len(temp), 8)
                yearly_dfs.append(temp)
            yearly_df = pd.concat(yearly_dfs)
            dfs.append(yearly_df)

        adjusted = pd.concat(dfs)
        assert df.shape == adjusted.shape  # no data should be lost

        return adjusted.reindex_like(df)

    def _read_efs_data(self):
        """
        Extracts profile data.

        For each hour, vehicle, and state, the sum of these values over
        the year will equal **ONE THOUSAND** Its scaled from 1 to 1000
        just to avoid numerical issues.
        """
        efs = ReadEfs(self.efs_path, calendar_year=self.calendar_year).read_demand()
        transport = efs[efs.index.get_level_values("sector") == "transport"].droplevel(
            ["sector", "fuel"],
        )

        dfs = []
        for year in set(transport.index.get_level_values("snapshot").year):
            for subsector in set(transport.index.get_level_values("subsector")):
                df = transport[
                    (transport.index.get_level_values("snapshot").year == year)
                    & (transport.index.get_level_values("subsector") == subsector)
                ]
                dfs.append(self._get_yearly_energy_efs(df))
        yearly_demand = pd.concat(dfs).reindex_like(transport)

        # profile of each vehicle per state will sum to 1000 over the year
        transport = transport.div(yearly_demand).fillna(0)

        # rename subsector names
        index_order = transport.index.names
        transport = transport.reset_index(level="subsector")
        transport["subsector"] = transport.subsector.map(self._assign_vehicle_type)
        transport = transport.set_index([transport.index, "subsector"]).reorder_levels(
            index_order,
        )

        # if a vehicle does not have a charging profile, swap to uniform distribution
        transport = self._uniform_if_empty(transport)

        return transport

    @staticmethod
    def _get_yearly_energy_efs(df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates yearly energy per state, per vehicle type to create the
        profile.
        """
        totals = pd.DataFrame(df.sum()).T
        totals = totals.set_index(
            pd.MultiIndex.from_tuples([df.index[0]], names=df.index.names),
        )
        return totals.reindex_like(df).ffill()

    def _read_demand_aeo(self) -> pd.DataFrame:
        """Gets yearly national level VMT data."""
        demand = []
        for vehicle in ("light_duty", "med_duty", "heavy_duty", "bus"):
            demand.append(TransportationDemand(vehicle, 2050, self.api).get_data())
            for year in (2018, 2020, 2022):  # histroical efs years
                # historical will only return one year at a time
                demand.append(TransportationDemand(vehicle, year, self.api).get_data())
        vmt_demand = pd.concat(demand).sort_index()
        vmt_demand["vehicle"] = vmt_demand["series-description"].map(
            self._assign_vehicle_type,
        )
        vmt_demand = vmt_demand.reset_index().rename(columns={"period": "year"})
        vmt_demand = vmt_demand[vmt_demand.year.isin(self.efs_years)].copy()
        vmt_demand = vmt_demand[["vehicle", "year", "value", "units"]].set_index(
            ["vehicle", "year"],
        )
        vmt_demand["value"] = vmt_demand.value.mul(1000000)  # billion VMT to kVMT
        vmt_demand["units"] = vmt_demand.units.map(
            lambda x: x.replace("billion", "thousand"),
        )

        return vmt_demand

    def _format_data(self, vmt_per_state: pd.DataFrame) -> pd.DataFrame:
        """
        Merges national VMT data (self.aeo_demand), proportions of VMT
        travelled per state (vmt_per_state), and electric charging profiles
        (self.efs_profile).
        """
        aeo = self.aeo_demand.drop(columns="units")
        aeo = xr.DataArray.from_series(aeo.squeeze())

        ds = xr.Dataset.from_dataframe(vmt_per_state)  # (vehicle, state)
        ds = ds.sel(vehicle=aeo.vehicle.values)

        ds["yearly_demand"] = aeo  # (vehicle, year)
        ds["yearly_demand_per_state"] = ds.percent * ds.yearly_demand * (1 / 100)  # (vehicle, year, state)

        efs_profile = (
            self.efs_profile.reset_index()
            .melt(
                id_vars=["snapshot", "subsector"],
                var_name="state",
                value_name="profile",
            )
            .rename(columns={"subsector": "vehicle"})
            .set_index(["snapshot", "vehicle", "state"])
            .squeeze()
        )

        ds["profile"] = xr.DataArray.from_series(
            efs_profile,
        )  # (snapshot, vehicle, state)

        # I think there is probably a more efficienct way to do this, I just couldnt figure out
        # how to multiply one year into another and not get pointless indices.
        # (ie. not having snapshots in 2018 indexed over years other than 2018)
        dfs = []
        for year in self.efs_years:
            demand = ds.yearly_demand_per_state.sel(
                year=year,
            ) * ds.profile.sel(
                snapshot=f"{year}",
            )
            demand = pd.DataFrame(
                demand.dropna(dim="state").to_series(),
                columns=["value"],
            ).reset_index()
            demand = demand.rename(columns={"vehicle": "fuel"})
            demand["sector"] = "transport"
            demand["subsector"] = "all"
            demand = demand.pivot(
                columns="state",
                index=["snapshot", "sector", "subsector", "fuel"],
                values="value",
            )
            dfs.append(demand)

        return pd.concat(dfs)


class ReadTransportAeo(ReadStrategy):
    """
    Calculates uniform lpg demand for non-road vehicle types.

    Vehicles include:
    - air (units of thousand seat miles)
    - shipping (units of throusand ton miles)
    - rail_shipping (units of throusand ton miles)
    - rail_passenger (units of throusand passenger miles)

    - filepath: str
        path to a user defined file that has breakdown of state level demand
        Default data is based on transportation emissions at:
        https://www.eia.gov/state/seds/data.php?incfile=/state/seds/sep_fuel/html/fuel_te.html&sid=US
    - api: str
        EIA API to extract national level VMT data
    """

    # scales units so demand magnitudes are consistent
    unit_scaler: ClassVar[dict[str, int | float]] = {
        "air": 1000000,
        "boat_shipping": 1000000,
        "rail_shipping": 1000000,
        "rail_passenger": 1000000,
    }
    unit_scaler_name: ClassVar[dict[str, list[str]]] = {
        "air": ["billion", "thousand"],
        "boat_shipping": ["billion", "thousand"],
        "rail_shipping": ["billion", "thousand"],
        "rail_passenger": ["billion", "thousand"],
    }

    def __init__(
        self,
        filepath: str,
        vehicle: str,
        years: int | list[int],
        api: str,
    ) -> None:
        super().__init__(filepath)
        self._zone = "state"
        self.api = api
        self.vehicle = vehicle
        if isinstance(years, int):
            years = [years]
        self.years = years

        # read in annual demand
        self.aeo_demand = self._read_demand_aeo()

    @property
    def zone(self):  # noqa: D102
        return self._zone

    @staticmethod
    def _assign_vehicle_type(vehicle: str) -> str:
        """Coordinates vehicle names."""
        match vehicle:
            case v if v.startswith(("Air", "air")):
                return "air"
            case "Domestic Shipping":
                return "boat_shipping"
            case "Rail":
                return "rail_shipping"
            case "Passenger Rail":
                return "rail_passenger"
            case _:
                # logger.warning(f"Can not match {v}")
                return v

    def _read_data(self) -> pd.DataFrame:
        """
        Will return how to allocate national vehicle demand by state. The sum
        of each vehicle type over all states will be 100%.

        |                     |            | Percent |
        |---------------------|------------|---------|
        | Vehicle             | State      |         |
        |---------------------|------------|---------|
        | air                 | Alabama    | 2.5     |
        | shipping            | Oregon     | 5       |
        | rail_shipping       | Washington | 2       |
        | ...                 | ...        | ...     |
        | other               | Texas      | 1.5     |
        """
        df = pd.read_csv(self.filepath, index_col=0, header=0)

        # check as these are user defined
        totals = df.sum()
        assert all(totals > 99.99) and all(totals < 100.01)

        df = df.T
        df.index.name = "vehicle"
        df = (
            df.reset_index()
            .melt(id_vars="vehicle", var_name="state", value_name="percent")
            .set_index(["vehicle", "state"])
        )

        return df

    def _read_demand_aeo(self) -> pd.DataFrame:
        """Gets yearly national level demand."""
        demand = []
        demand.append(TransportationDemand(self.vehicle, 2050, self.api).get_data())
        for year in self.years:
            if year < 2024:
                demand.append(
                    TransportationDemand(self.vehicle, year, self.api).get_data(),
                )

        aeo = pd.concat(demand).sort_index()
        aeo["vehicle"] = aeo["series-description"].map(
            self._assign_vehicle_type,
        )
        aeo = aeo.reset_index().rename(columns={"period": "year"})
        aeo = aeo[aeo.year.isin(self.years)].copy()
        aeo = aeo[["vehicle", "year", "value", "units"]].set_index(
            ["vehicle", "year"],
        )

        scale_value = self.unit_scaler[self.vehicle]
        scale_name = self.unit_scaler_name[self.vehicle]
        aeo["value"] = aeo.value.mul(scale_value)
        aeo["units"] = aeo.units.map(
            lambda x: x.replace(scale_name[0], scale_name[1]),
        )

        return aeo

    def _format_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Merges national VMT data (self.aeo_demand) and proportions of demand
        travelled per state (data) to ceate uniform demand profiles.
        """
        demand_by_state = data.copy()  # given as a percentage
        demand_national = self.aeo_demand.drop(columns="units")

        dfs = []

        for year in self.years:
            df = pd.DataFrame(
                index=pd.date_range(
                    f"{year}-01-01",
                    f"{year + 1}-01-01",
                    freq="h",
                    inclusive="left",
                ),
            )
            df.index.name = "snapshot"
            df["sector"] = "transport"
            df["subsector"] = "all"
            df["fuel"] = self.vehicle

            df = df.set_index([df.index, "sector", "subsector", "fuel"])

            for state in demand_by_state.index.get_level_values("state").unique():
                df[state] = demand_by_state.loc[(self.vehicle, state), "percent"]

            df = df.div(100)  # convert from percentage to decimal
            df = df.mul(demand_national.loc[(self.vehicle, year), "value"])
            df = df.mul(1 / const.HOURS_PER_YEAR)  # uniform load over the year

            dfs.append(df)

        return pd.concat(dfs)


###
# WRITE STRATEGIES
###


class WriteStrategy(ABC):
    """Disaggregates demand based on a specified method."""

    def __init__(self, n: pypsa.Network) -> None:
        self.n = n

    @abstractmethod
    def _get_load_allocation_factor(
        self,
        df: pd.Series | None = None,
        **kwargs,
    ) -> pd.Series:
        """
        Load allocation set on population density.

        df: pd.Series
            Load zone mapping from self._get_load_dissagregation_zones(...)

        returns pd.Series
            Format is a bus index, with the laf for the value
        """
        pass

    def dissagregate_demand(
        self,
        df: pd.DataFrame,
        zone: str,
        sector: str | list[str] | None = None,
        subsector: str | list[str] | None = None,
        fuel: str | list[str] | None = None,
        sns: pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """
        Public load dissagregation method.

        df: pd.DataFrame
            Demand dataframe
        zone: str
            Zones of demand ('ba', 'state', 'reeds', 'servm')
        sector: Optional[str | List[str]] = None,
            Sectors to group
        subsector: Optional[str | List[str]] = None,
            Subsectors to group
        fuel: Optional[str | List[str]] = None,
            End use fules to group
        sns: Optional[pd.DatetimeIndex] = None
            Filter data over this period. If not provided, use network snapshots

        Data is returned in the format of:

        |                     | BusName_1 | BusName_2 | ... | BusName_n |
        |---------------------|-----------|-----------|-----|-----------|
        | 2019-01-01 00:00:00 |    ###    |    ###    |     |    ###    |
        | 2019-01-01 01:00:00 |    ###    |    ###    |     |    ###    |
        | 2019-01-01 02:00:00 |    ###    |    ###    |     |    ###    |
        | ...                 |           |           |     |    ###    |
        | 2019-12-31 23:00:00 |    ###    |    ###    |     |    ###    |
        """
        # 'state' is states based on power regions
        # 'full_state' is actual geographic boundaries
        assert zone in ("ba", "state", "reeds", "servm")
        self._check_datastructure(df)

        # get zone area demand for specific sector and fuel
        demand = self._filter_demand(df, sector, subsector, fuel, sns)
        demand = self._group_demand(demand)
        if demand.empty:
            demand = self._make_empty_demand(columns=df.columns)

        # assign buses to dissagregation zone
        dissagregation_zones = self._get_load_dissagregation_zones(zone)

        # fold demand keys that no bus carries (HF-29); a key some bus DOES
        # carry is left alone, so the fold cannot defeat a future DC key
        demand = self._fold_demand_keys(demand, zone, bus_keys=dissagregation_zones)

        # get implementation specific dissgregation factors
        laf = self._get_load_allocation_factor(df=dissagregation_zones, zone=zone)

        # disaggregate load to buses
        zone_data = dissagregation_zones.to_frame(name="zone").join(
            laf.to_frame(name="laf"),
        )
        # HF-28: the factors are normalised upstream over a DIFFERENT column
        # than the one demand is keyed on, so renormalise them here.
        zone_data = self._normalize_laf_within_zone(
            zone_data,
            demand,
            self._network_share(dissagregation_zones, zone),
        )
        self._log_unallocated_demand(demand, zone_data)
        return self._disaggregate_demand_to_buses(demand, zone_data)

    @staticmethod
    def _fold_demand_keys(
        demand: pd.DataFrame,
        zone: str,
        bus_keys: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Merge demand columns that no bus key carries (HF-29).

        ``bus_keys`` is the per-bus disaggregation key; a source column that
        any bus carries is NOT folded (the guard must never override a real
        key). The EFS demand tables carry a ``District of Columbia`` column, but no
        bus carries that key: ReEDS files DC inside zone p123 with ``st = MD``,
        and the geographic ``state`` of the DC buses resolves to Maryland or
        Virginia. Left alone the column is silently dropped -- a GW of real
        demand that never reaches the model, while DC's load-allocation mass is
        billed against its neighbours' demand. Folding it into Maryland before
        disaggregation keeps the energy in the system. Interim measure: the
        real fix is for DC to keep its own key end to end.
        """
        if zone != "state":
            return demand

        carried = set() if bus_keys is None else set(pd.Series(bus_keys).dropna().astype(str))
        folded = demand
        for source, target in DEMAND_KEY_FOLDS.items():
            if source not in folded.columns:
                continue
            if source in carried:
                logger.info(
                    "Demand key '%s' is carried by %d buses; not folding it into '%s'.",
                    source,
                    int((pd.Series(bus_keys).astype(str) == source).sum()),
                    target,
                )
                continue
            if folded is demand:
                folded = demand.copy()
            moved = folded[source].astype(float)
            folded[target] = folded[target].astype(float) + moved if target in folded.columns else moved
            folded = folded.drop(columns=[source])
            logger.info(
                "Folding demand key '%s' into '%s': %.1f MW mean, %.1f MW peak. "
                "No bus carries '%s' under the '%s' disaggregation key.",
                source,
                target,
                float(moved.mean()),
                float(moved.max()),
                source,
                zone,
            )
        return folded

    def _network_share(self, zones: pd.Series, zone: str) -> pd.Series | None:
        """Share of each demand key's demand that this network holds, at most 1.

        Only a state can be split across interconnects, and only ``LAF_state``
        measures the split: ``build_base_network`` normalises it on the national
        bus set over the state key used here, so its total inside a state is the
        network's share of that state (0.03 of Texas in ``western``). Every other
        key, and a network without ``LAF_state``, holds all of its demand (None).

        The writer's own factors only spread that share over the key's buses.
        Their total is not a share: the industrial factors fall short of 1 for a
        county without a load bus, and state factors inside a balancing area sum
        to anything.
        """
        if zone != "state" or "LAF_state" not in self.n.buses:
            return None
        state_laf = pd.to_numeric(self.n.buses.LAF_state, errors="coerce").fillna(0.0)
        return state_laf.groupby(zones).sum().clip(upper=1.0)

    @staticmethod
    def _normalize_laf_within_zone(
        zone_data: pd.DataFrame,
        demand: pd.DataFrame,
        network_share: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Rescale load allocation factors to the network's share of each demand key (HF-28).

        ``network_share`` is the total each key's factors must sum to (see
        ``_network_share``): 1 for a key inside the network, less for a state
        split across interconnects, so a split state gets only its share. Without
        it every key sums to 1.

        The factors themselves are normalised upstream over another column than
        the one demand is keyed on, so their total inside a key is not that
        share (USA 2026-09-15: Maryland's summed to 2.008, +1.85 % on develop).
        Rescaling them to it conserves the key's demand whatever the key is.

        A key with no factor mass, or whose every bus falls under
        ``LAF_DROP_THRESHOLD``, gets 0, never NaN, and is logged with the demand
        it cannot place.

        The rescale runs twice. ``_disaggregate_demand_to_buses`` drops every
        bus below ``LAF_DROP_THRESHOLD``, so the first pass is followed by
        zeroing those buses and rescaling the survivors back to the key's
        total; the second pass can only raise a factor, so nothing new falls
        under the threshold and the downstream drop cannot leak demand.
        """
        normalized = zone_data.copy()
        laf = pd.to_numeric(normalized["laf"], errors="coerce").fillna(0.0)
        zones = normalized["zone"]

        if network_share is None:
            target = pd.Series(1.0, index=zones.index)
        else:
            target = pd.to_numeric(zones.map(network_share), errors="coerce").fillna(0.0)

        def rescale(values: pd.Series) -> pd.Series:
            per_bus = pd.to_numeric(zones.map(values.groupby(zones).sum()), errors="coerce")
            return values.div(per_bus).mul(target).where(per_bus > 0, 0.0).astype(float)

        shares = rescale(laf)
        shares = rescale(shares.where(shares >= LAF_DROP_THRESHOLD, 0.0))
        normalized["laf"] = shares

        # read after the drop, so a key whose buses all fell under the threshold is reported too
        placed = shares.groupby(zones).sum()
        empty_zones = [z for z, total in placed.items() if not total > 0]
        if empty_zones:
            unplaced = {str(z): float(demand[z].mean()) for z in empty_zones if z in demand.columns}
            logger.warning(
                "No load allocation factor at or above %g in zone(s) %s; their allocation is set to 0. "
                "Unplaced demand: %s (%.1f MW mean in total).",
                LAF_DROP_THRESHOLD,
                sorted(str(z) for z in empty_zones),
                {k: round(v, 1) for k, v in sorted(unplaced.items())},
                sum(unplaced.values()),
            )
        return normalized

    @staticmethod
    def _log_unallocated_demand(demand: pd.DataFrame, zone_data: pd.DataFrame) -> None:
        """Warn loudly about demand columns that no bus carries.

        Demand for a key absent from the bus mapping is silently discarded by
        ``_disaggregate_demand_to_buses`` (it only warns the other way round,
        about buses whose key has no demand). That is how the District of
        Columbia's load went missing unnoticed, so say it out loud with the MW.
        """
        keys = set(zone_data["zone"].dropna().unique())
        orphans = {str(column): float(demand[column].mean()) for column in demand.columns if column not in keys}
        if not orphans:
            return
        logger.warning(
            "No bus carries demand key(s) %s; %.1f MW of mean demand is DROPPED. Per key: %s.",
            sorted(orphans),
            sum(orphans.values()),
            {k: round(v, 1) for k, v in sorted(orphans.items())},
        )

    def _get_load_dissagregation_zones(self, zone: str) -> pd.Series:
        """Map each bus to the load dissagregation zone (states, reeds, ...)."""
        if zone == "state":
            return self._get_state_zones()
        elif zone == "reeds":
            return self._get_reeds_zones()
        else:
            raise NotImplementedError

    @staticmethod
    def _check_datastructure(df: pd.DataFrame) -> None:
        """Confirms formatting of input datastructure."""
        assert all(x in ["snapshot", "sector", "subsector", "fuel"] for x in df.index.names)
        assert not df.empty

    def _filter_on_snapshots(
        self,
        df: pd.DataFrame,
        sns: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Filters demand on network snapshots."""
        filtered = df[df.index.get_level_values("snapshot").isin(sns)].copy()
        filtered = filtered[~filtered.index.duplicated(keep="last")]  # issue-272
        return filtered

    @staticmethod
    def _filter_on_use(df: pd.DataFrame, level: str, values: list[str]):
        return df[df.index.get_level_values(level).isin(values)].copy()

    @staticmethod
    def _group_demand(df: pd.DataFrame, agg_strategy: str = "sum") -> pd.DataFrame:
        grouped = df.droplevel(level=["sector", "subsector", "fuel"])
        grouped = grouped.groupby(level="snapshot")
        if agg_strategy == "sum":
            return grouped.sum()
        elif agg_strategy == "mean":
            return grouped.mean()
        else:
            raise NotImplementedError

    def _filter_demand(
        self,
        df: pd.DataFrame,
        sectors: str | list[str] | None = None,
        subsectors: str | list[str] | None = None,
        fuels: str | list[str] | None = None,
        sns: pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """Filters on snapshots, sector, and fuel."""
        if isinstance(sns, pd.DatetimeIndex):
            filtered = self._filter_on_snapshots(df, sns)
            df = filtered.reset_index()
            df = df.groupby(["snapshot", "sector", "subsector", "fuel"]).sum()
            assert filtered.shape == df.shape  # no data should have changed

        if sectors:
            if isinstance(sectors, str):
                sectors = [sectors]
            df = self._filter_on_use(df, "sector", sectors)
        if subsectors:
            if isinstance(subsectors, str):
                subsectors = [subsectors]
            df = self._filter_on_use(df, "subsector", subsectors)
        if fuels:
            if isinstance(fuels, str):
                fuels = [fuels]
            df = self._filter_on_use(df, "fuel", fuels)

        return df

    def _disaggregate_demand_to_buses(
        self,
        demand: pd.DataFrame,
        laf: pd.DataFrame,
    ) -> pd.DataFrame:
        """Zone power demand is disaggregated to buses proportional to laf."""
        all_load = []

        for load_zone in laf.zone.unique():
            load = laf[laf.zone == load_zone]
            load = load[~(load.laf < LAF_DROP_THRESHOLD)].copy()  # drop any buses that have zero load
            if load_zone not in demand:
                # occurs if laf overlaps with a neighbouring interconnect
                # to replicate, run only 'AR' and 'Texas' will be a Key Error
                logger.warning(f"No demand found for {load_zone}")
                continue
            load_per_bus = pd.DataFrame(
                data=([demand[load_zone]] * len(load.index)),
                index=load.index,
            )
            dissag_load = load_per_bus.mul(laf.laf, axis=0).dropna()
            if dissag_load.empty and load_per_bus.empty:
                # occurs for empty loads in neighbouring states
                # to replicate run only 'IL'
                continue
            assert dissag_load.shape == load_per_bus.shape  # ensure no data is lost
            dissag_load = dissag_load.T  # set snapshot as index
            all_load.append(dissag_load)

        load = pd.concat(all_load, axis=1)
        assert not load.isna().any().any()  # no data should be added during concat
        return load

    def _get_state_zones(self) -> pd.Series:
        n = self.n
        return n.buses.reeds_state.map(CODE_2_STATE)

    def _get_reeds_zones(self) -> pd.Series:
        n = self.n
        return n.buses.reeds_zone

    def _make_empty_demand(self, columns: list[str]) -> pd.DataFrame:
        """Make a demand dataframe with zeros."""
        n = self.n
        return pd.DataFrame(columns=columns, index=n.snapshots.get_level_values(1)).infer_objects().fillna(0)


class WritePopulation(WriteStrategy):
    """
    Based on the per-bus demand-allocation weight from build_base_network.

    ``n.buses.load_weight`` is census county population or legacy Breakthrough
    Energy nominal demand, per ``electricity.demand.bus_allocation``.
    """

    def __init__(self, n: pypsa.Network) -> None:
        super().__init__(n)

    def _get_load_allocation_factor(
        self,
        df: pd.Series,
        zone: str,
        **kwargs,
    ) -> pd.Series:
        """Pulls weighting from 'build_base_network'."""
        logger.info("Setting load allocation factors based on bus load_weight")
        n = self.n
        if zone == "state":
            return n.buses.LAF_state.fillna(0)
        else:
            n.buses.load_weight = n.buses.load_weight.fillna(0)
            bus_load = n.buses.load_weight.to_frame(name="load_weight").join(
                df.to_frame(name="zone"),
            )
            zone_loads = bus_load.groupby("zone")["load_weight"].transform("sum")
            return bus_load.load_weight / zone_loads


class WriteServm(WritePopulation):
    """
    Disaggregates SERVM regional demand with the precomputed allocation weights.

    ``build_servm_load_weights`` writes a long table of (bus, servm_region, laf)
    shares that already sum to 1.0 within every region. Because a cluster bus can
    straddle two SERVM regions, a bus may appear under more than one region, so
    the allocation cannot be expressed as the one-zone-per-bus mapping the base
    class builds. Pivoting the table to a (region x bus) matrix and taking the
    matrix product against the (snapshot x region) demand handles straddling
    buses exactly: each bus receives the sum of its share of every region it
    overlaps.
    """

    def __init__(self, n: pypsa.Network, filepath: str) -> None:
        super().__init__(n)
        self.filepath = filepath
        self.weights = self._read_weights(filepath)

    def _read_weights(self, filepath: str) -> pd.DataFrame:
        """Read the weights table and pivot it to a (region x bus) matrix."""
        if isinstance(filepath, list | tuple):
            if len(filepath) != 1:
                raise ValueError(
                    f"SERVM disaggregation needs exactly one weights file; received {list(filepath)}.",
                )
            filepath = filepath[0]

        df = pd.read_csv(filepath)
        missing_columns = {"bus", "servm_region", "laf"}.difference(df.columns)
        if missing_columns:
            raise ValueError(
                f"SERVM weights file '{filepath}' is missing column(s) {sorted(missing_columns)}.",
            )

        df["bus"] = df.bus.astype(str)
        unknown = sorted(set(df.bus) - set(self.n.buses.index.astype(str)))
        if unknown:
            raise ValueError(
                f"SERVM weights file '{filepath}' allocates demand to {len(unknown)} bus(es) that "
                f"are not in the network: {unknown[:10]}. The weights were built against a "
                "different network than the one demand is being attached to.",
            )

        weights = df.pivot_table(
            index="servm_region",
            columns="bus",
            values="laf",
            aggfunc="sum",
            fill_value=0.0,
        )
        logger.info(
            "Allocating SERVM demand over %d buses from %d regions.",
            weights.shape[1],
            weights.shape[0],
        )
        return weights.astype(float)

    def dissagregate_demand(
        self,
        df: pd.DataFrame,
        zone: str,
        sector: str | list[str] | None = None,
        subsector: str | list[str] | None = None,
        fuel: str | list[str] | None = None,
        sns: pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """Allocate regional demand to buses via the weights matrix product."""
        assert zone == "servm"
        self._check_datastructure(df)

        demand = self._filter_demand(df, sector, subsector, fuel, sns)
        demand = self._group_demand(demand)
        if demand.empty:
            demand = self._make_empty_demand(columns=df.columns)
        demand = demand.astype(float)

        weights = self.weights.reindex(index=demand.columns, fill_value=0.0)
        unweighted = weights.index[~weights.index.isin(self.weights.index)]
        if len(unweighted):
            logger.warning(
                "No bus weights found for SERVM region(s) %s; their demand is dropped.",
                sorted(unweighted),
            )

        return demand.dot(weights)


class WriteBalancingArea(WritePopulation):
    """
    Disaggregates balancing area demand with base-network load weights.

    A cluster bus can span several balancing areas, so the areas are read from
    the base-network buses (``base_buses``, see :func:`load_base_buses`). Each
    cluster bus receives its share of every balancing area it overlaps.

    Where the base buses carry ``LAF_ba`` (set by ``build_base_network`` over the
    buses of the interconnect, before the model footprint is cut out), the share
    is that one, so a balancing area only partly inside the footprint brings in
    only that part of its demand. Without the column the weights are normalised
    over the buses of the network, which gives a cut area all of its demand.
    """

    def __init__(self, n: pypsa.Network, base_buses: pd.DataFrame) -> None:
        super().__init__(n)
        self.weights = self._build_weights(base_buses)

    def _build_weights(self, base_buses: pd.DataFrame) -> pd.DataFrame:
        """
        Build the (balancing area x cluster bus) matrix.

        A row sums to the share of the balancing area inside the network: one
        without ``LAF_ba``, at most one with it.
        """
        national = "LAF_ba" in base_buses
        if not national:
            logger.warning(
                "The base network has no LAF_ba column (built before it was added): balancing-area "
                "weights are normalised over the network, so an area the footprint cuts brings in all "
                "of its demand. Rebuild elec_base_network.nc to use the areas' shares.",
            )
        load_weight = pd.to_numeric(base_buses.load_weight, errors="coerce").fillna(0.0)
        df = pd.DataFrame(
            {
                "bus": base_buses.bus,
                "ba": base_buses.balancing_area.fillna("").astype(str).str.strip().replace(BA_DEMAND_KEYS, regex=True),
                "weight": pd.to_numeric(base_buses.LAF_ba, errors="coerce").fillna(0.0) if national else load_weight,
            },
        )

        blank = (df.ba == "") & (load_weight > 0)
        if blank.any():
            logger.warning(
                "%d buses have demand weight but no balancing area; they receive no demand.",
                int(blank.sum()),
            )
        df = df[(df.ba != "") & (df.weight > 0)]

        unknown = ~df.bus.isin(self.n.buses.index)
        if unknown.any():
            raise ValueError(
                f"{int(unknown.sum())} base buses with demand weight do not map to a bus of the "
                f"clustered network: {list(df.index[unknown][:10])}",
            )

        weights = df.pivot_table(
            index="ba",
            columns="bus",
            values="weight",
            aggfunc="sum",
            fill_value=0.0,
        )
        if not national:
            return weights.div(weights.sum(axis=1), axis=0)

        inside = weights.sum(axis=1)
        over = inside[inside > 1.0 + 1e-6]
        if len(over):
            raise ValueError(f"LAF_ba sums to more than one for balancing areas {over.to_dict()}")
        partial = inside[inside < 1.0 - 1e-6]
        if len(partial):
            logger.info(
                "Balancing areas only partly inside the network take that share of their demand: %s",
                {ba: round(float(share), 4) for ba, share in partial.items()},
            )
        return weights

    def _drop_unmapped_western_bas(self, demand: pd.DataFrame) -> pd.DataFrame:
        """Drop, with a warning, western balancing areas that no bus carries."""
        unmapped = [ba for ba in UNMAPPED_WESTERN_BAS if ba in demand.columns and ba not in self.weights.index]
        if unmapped and self.n.buses.interconnect.str.lower().eq("western").any():
            logger.warning(
                "Dropping the demand of balancing areas without a GIS shape: %s.",
                ", ".join(f"{ba} ({UNMAPPED_WESTERN_BAS[ba]}, {demand[ba].mean():.1f} MW mean)" for ba in unmapped),
            )
        return demand.drop(columns=unmapped)

    def dissagregate_demand(
        self,
        df: pd.DataFrame,
        zone: str,
        sector: str | list[str] | None = None,
        subsector: str | list[str] | None = None,
        fuel: str | list[str] | None = None,
        sns: pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """Allocate balancing area demand to buses via the weights matrix product."""
        assert zone == "ba"
        self._check_datastructure(df)

        demand = self._filter_demand(df, sector, subsector, fuel, sns)
        demand = self._group_demand(demand)
        if demand.empty:
            demand = self._make_empty_demand(columns=df.columns)
        demand = self._drop_unmapped_western_bas(demand.astype(float))

        self._log_unallocated_demand(demand, pd.DataFrame({"zone": self.weights.index}))
        missing = self.weights.index.difference(demand.columns)
        if len(missing):
            logger.warning("No demand found for balancing areas %s", list(missing))

        common = self.weights.index.intersection(demand.columns)
        return demand[common].dot(self.weights.loc[common])


def load_base_buses(network: str, busmap_b: str, busmap_s: str) -> pd.DataFrame:
    """
    County, balancing area and demand weight of every base-network bus, plus its cluster bus.

    ``aggregate_to_substations`` drops ``county`` and ``balancing_area`` from the
    buses, and a cluster bus spans several of them anyway, so they are read from
    ``elec_base_network.nc`` and the two busmaps are composed to find the
    cluster bus (column ``bus``) each base bus ends up in.
    """
    buses = pypsa.Network(network).buses
    # LAF_ba is absent from base networks built before it was added
    columns = ["county", "balancing_area", "load_weight"] + [c for c in ["LAF_ba"] if c in buses]
    buses = buses[columns].copy()
    busmap = compose_busmaps(
        pd.read_csv(busmap_b, index_col=0, dtype=str).iloc[:, 0],
        pd.read_csv(busmap_s, index_col=0, dtype=str).iloc[:, 0],
    )
    buses["bus"] = buses.index.astype(str).map(busmap)
    return buses


class WriteIndustrial(WriteStrategy):
    """
    Based on county level energy use from 2014.

    https://data.nrel.gov/submissions/97

    Counties are matched to the base-network buses (``base_buses``, see
    :func:`load_base_buses`), and the factors are summed onto the cluster buses.
    """

    def __init__(self, n: pypsa.Network, filepath: str, base_buses: pd.DataFrame) -> None:
        super().__init__(n)
        self.data = self._read_data(filepath)
        self.base_buses = base_buses

    def _get_load_allocation_factor(self, zone: str, **kwargs) -> pd.Series:
        logger.info("Setting load allocation factors based on industrial demand")
        if zone == "state":
            return self._dissagregate_on_state()
        elif zone == "reeds":
            return self._dissagregate_on_reeds()
        elif zone == "ba":
            # BA-level industrial LAFs are not implemented; state-level is used as a proxy
            return self._dissagregate_on_state()
        else:
            raise NotImplementedError

    def _dissagregate_on_state(self) -> pd.Series:
        laf_per_county = self.data.copy()
        totals = {}
        for state in laf_per_county.state.unique():
            df = self.data[self.data.state == state]
            totals[state] = df.demand_TBtu.sum().round(6)

        laf_per_county["laf"] = laf_per_county.apply(
            lambda x: x.demand_TBtu / totals[x.state],
            axis=1,
        )
        laf_per_county = laf_per_county.set_index("county")

        # need to account for multiple buses being in a single county
        dfs = []
        load_buses = self.get_load_buses_per_county()
        for county, buses in load_buses.items():
            dfs.append(self.get_laf_per_bus(laf_per_county, county, buses))

        laf_load_buses = pd.concat(dfs)

        # sum the base-bus factors onto the cluster bus each base bus maps to
        cluster_bus = self.base_buses.bus.reindex(laf_load_buses.index)
        if cluster_bus.isna().any():
            logger.warning(
                "%d industrial load buses have no cluster bus; their allocation factors are dropped.",
                int(cluster_bus.isna().sum()),
            )
        laf_load_buses = laf_load_buses.groupby(cluster_bus).sum()

        laf_all_buses = pd.Series(index=self.n.buses.index).fillna(0)
        laf_all_buses[laf_load_buses.index] = laf_load_buses

        return laf_all_buses

    def _dissagregate_on_reeds(self) -> pd.Series:
        raise NotImplementedError

    @staticmethod
    def _read_data(filepath: str) -> pd.DataFrame:
        """Unzipped 'County_industry_energy_use.gz' csv file."""
        df = pd.read_csv(
            filepath,
            dtype={
                "fips_matching": int,
                "naics": int,
                "Coal": float,
                "Coke_and_breeze": float,
                "Diesel": float,
                "LPG_NGL": float,
                "MECS_NAICS": float,
                "MECS_Region": str,
                "Natural_gas": float,
                "Net_electricity": float,
                "Other": float,
                "Residual_fuel_oil": float,
                "Total": float,
                "fipscty": int,
                "fipstate": int,
                "subsector": int,
            },
        )
        df = (
            df[["fips_matching", "fipstate", "Total"]]
            .rename(
                columns={
                    "fips_matching": "county",
                    "fipstate": "state",
                    "Total": "demand_TBtu",
                },
            )
            .groupby(["county", "state"])
            .sum()
            .reset_index()
        )

        # 'p' added to match reeds naming
        df["county"] = "p" + df.county.astype(str).str.zfill(5)

        df["state"] = df.state.map(lambda x: const.FIPS_2_STATE[f"{x:02d}"].title())
        return df

    def get_load_buses_per_county(self) -> dict[str, list[str]]:
        """
        Gets a list of load buses, indexed by county.

        Note, load buses are the base-network buses carrying demand-allocation
        weight (``load_weight``).
        """
        buses_per_county = self.base_buses[["load_weight", "county"]].fillna(0)
        buses_per_county = buses_per_county[buses_per_county.load_weight != 0]

        mapper = {}

        for county in buses_per_county.county.unique():
            df = buses_per_county[buses_per_county.county == county]
            mapper[county] = df.index.to_list()

        return mapper

    @staticmethod
    def get_laf_per_bus(
        df: pd.DataFrame,
        county: str | int,
        buses: list[str],
    ) -> pd.Series:
        """Evenly distributes laf to buses within a county."""
        county_laf = df.at[county, "laf"]
        num_buses = len(buses)
        bus_laf = county_laf / num_buses

        return pd.Series(index=buses).fillna(bus_laf).round(6)


###
# Formatters and Scalers
###


class DemandFormatter:
    """
    Scales and formats demand to pass into PyPSA Network.

    Nomenclature used is:
    - demand_period is the year of actual input demnad
    - investment_period is the investment period in the pypsa network
    - For example, if you plan to use 2020 EIA demand data for a 2030 study,
    then the demand_period is 2020 and the invesment_period is 2030
    - Or if you plan to use 2040 EFS data for a 2045 study, the demand period
    is 2040 and the investment period is 2045
    """

    def __init__(
        self,
        n: pypsa.Network,
        scaling_method: str | None = None,
        filepath: str | None = None,
        api: str | None = None,
    ):
        self.n = n
        self.sns = n.snapshots
        self.investment_periods = n.investment_periods.to_list()
        self.scaling_method = scaling_method
        self.filepath = filepath
        self.api = api
        if scaling_method:
            logger.info(f"Assigning {self.scaling_method} demand scaling method")
            self.scaler = self.assign_scaler()
        else:
            self.scaler = None

    def format_demand(self, df: pd.DataFrame, sector: str, **kwargs) -> pd.DataFrame:
        """Public method to format demand ready to be ingested into the model."""
        if self.need_scaling(df):
            assert isinstance(self.scaler, DemandScaler)

        demand_periods = df.index.year.unique().to_list()
        if demand_periods == self.investment_periods:
            self._check_covers_snapshots(df)
            logger.info("No demand formatting required")
            return df

        # need a starting reference year for scaling
        assert min(demand_periods) <= min(self.investment_periods)
        demand_per_period = []
        for investment_year in self.investment_periods:
            formatted_demand = df[df.index.year == investment_year]
            if not formatted_demand.empty:
                demand_per_period.append(formatted_demand)
            else:
                nearest_year = max([x for x in demand_periods if x <= investment_year])
                formatted_demand = df[df.index.year == nearest_year]
                demand_per_period.append(
                    self.scaler.scale(
                        formatted_demand,
                        nearest_year,
                        investment_year,
                        sector,
                    ),
                )
        demand = pd.concat(demand_per_period)
        assert len(demand) == len(self.sns)
        return demand

    def _check_covers_snapshots(self, df: pd.DataFrame) -> None:
        """Raise if demand that needs no formatting does not cover the network snapshots.

        The years match the investment periods, so the frame goes to the network
        as it is; a reader that lost hours (a period laid on the wrong calendar,
        for example) would otherwise pass through unnoticed.
        """
        timesteps = self.sns.get_level_values(-1) if self.sns.nlevels > 1 else self.sns
        missing = timesteps.difference(df.index)
        if len(df) != len(self.sns) or len(missing):
            raise ValueError(
                f"Demand has {len(df)} rows for {len(self.sns)} network snapshots; "
                f"{len(missing)} snapshot(s) carry no demand"
                + (f", the first at {missing[0]}." if len(missing) else "."),
            )

    def need_scaling(self, df: pd.DataFrame) -> bool:
        """Checks if any demand needs to be scaled."""
        if len(df.index) != len(self.sns):
            return True
        return False

    def assign_scaler(self):  # type DemandScaler
        """Assign logic to scale demand with."""
        if self.scaling_method == "aeo_energy":
            assert self.api, "Must provide eia api key"
            return AeoEnergyScaler(self.api)
        elif self.scaling_method == "aeo_electricity":
            assert self.filepath.startswith(
                "s3://pudl.catalyst.coop/",
            ), "Must provide pudl S3 URL (s3://pudl.catalyst.coop/...)"
            return AeoElectricityScaler(self.filepath)
        elif self.scaling_method == "efs":
            assert self.filepath.endswith(".csv"), "Must provide EFS.csv data"
            return EfsElectricityScalar(self.filepath)
        elif self.scaling_method == "aeo_vmt":
            assert self.api, "Must provide eia api key"
            return AeoVmtScaler(self.api)
        else:
            raise NotImplementedError


class DemandScaler(ABC):
    """Allow the scaling of input data bases on different energy projections."""

    def __init__(self):
        self.projection = self.get_projections()

    @abstractmethod
    def get_projections(self) -> pd.DataFrame:
        """Get implementation specific energy projections."""
        pass

    def get_growth(self, start_year: int, end_year: int, sector: str) -> float:
        """Returns decimal change between two years."""
        min_year = self.projection.index.min()
        max_year = self.projection.index.max()

        if start_year < min_year:
            logger.warning(f"Setting base demand scaling year to {min_year}")
            start_year = min_year
        if end_year > max_year:
            logger.warning(f"Setting final demand scaling year to {max_year}")
            end_year = max_year

        start = self.projection.at[start_year, sector]
        end = self.projection.at[end_year, sector]

        return end / start

    def scale(
        self,
        df: pd.DataFrame,
        start_year: int,
        end_year: int,
        sector: str,
    ) -> pd.DataFrame:
        """Scales data."""
        growth = self.get_growth(start_year, end_year, sector)
        new = df.mul(growth)
        return self.reindex(new, end_year)

    @staticmethod
    def reindex(df: pd.DataFrame, year: int) -> pd.DataFrame:
        """
        Reindex a dataframe for a different planning horizon.

        Input dataframe will be...

        |                     | BusName_1 | BusName_2 | ... | BusName_n |
        |---------------------|-----------|-----------|-----|-----------|
        | 2019-01-01 00:00:00 |    aaa    |    ddd    |     |    ggg    |
        | 2019-01-01 01:00:00 |    bbb    |    eee    |     |    hhh    |
        | ...                 |    ...    |    ...    |     |    ...    |
        | 2019-02-28 23:00:00 |    ccc    |    fff    |     |    iii    |

        Output dataframe will be...

        |                     | BusName_1 | BusName_2 | ... | BusName_n |
        |---------------------|-----------|-----------|-----|-----------|
        | 2030-01-01 00:00:00 |    aaa    |    ddd    |     |    ggg    |
        | 2030-01-01 01:00:00 |    bbb    |    eee    |     |    hhh    |
        | ...                 |    ...    |    ...    |     |    ...    |
        | 2030-02-28 23:00:00 |    ccc    |    fff    |     |    iii    |
        """
        new = df.copy()
        new.index = new.index.map(lambda x: x.replace(year=year))
        return new


class AeoElectricityScaler(DemandScaler):
    """
    Scales against EIA Annual Energy Outlook electricity projections.

    PUDL stores several AEO editions in one table, and their projection years
    overlap, so a single edition (``report_year``) has to be selected. AEO2023 is
    used rather than the newer AEO2025 because the demand being scaled is
    historical (2018-2023): AEO2023 starts in 2022, AEO2025 only in 2024.
    Scaling with AEO2025 would treat the historical demand as 2024 demand and
    leave out the growth before 2024. Mixing editions (an AEO2023 base year and
    an AEO2025 projection) would count the differences between the two outlooks
    as growth.
    """

    report_year: int = 2023

    def __init__(self, pudl_path: str, scenario: str = "reference"):
        self.pudl_path = pudl_path
        self.scenario = scenario
        self.region = "united_states"
        super().__init__()

    def get_projections(self) -> pd.DataFrame:
        """
        Get sector yearly END-USE ELECTRICITY growth rates from AEO using parquet files.

        |      | power | units |
        |----- |-------|-------|
        | 2021 |  ###  |  ###  |
        | 2022 |  ###  |  ###  |
        | 2023 |  ###  |  ###  |
        | ...  |       |       |
        | 2049 |  ###  |  ###  |
        | 2050 |  ###  |  ###  |
        """
        duckdb.connect(database=":memory:", read_only=False)
        duckdb.query("INSTALL httpfs;")

        query = f"""
        SELECT
            projection_year,
            gross_generation_mwh
        FROM read_parquet('{self.pudl_path}/core_eiaaeo__yearly_projected_generation_in_electric_sector_by_technology.parquet')
        WHERE electricity_market_module_region_eiaaeo = '{self.region}'
        AND model_case_eiaaeo = '{self.scenario}'
        AND report_year = {self.report_year}
        """

        df = duckdb.query(query).to_df()

        df = (
            df.rename(
                columns={"projection_year": "year", "gross_generation_mwh": "power"},
            )
            .groupby("year")
            .sum()
        )

        df["units"] = "mwh"
        return df


class AeoEnergyScaler(DemandScaler):
    """Scales against EIA Annual Energy Outlook energy projections."""

    def __init__(self, api: str, scenario: str = "reference"):
        self.api = api
        self.scenario = scenario
        self.region = "united_states"
        super().__init__()

    def get_sector_data(self, years: list[int], sector: str) -> pd.DataFrame:
        """Function to piece togehter historical and projected values."""
        start_year = min(years)
        end_year = max(years)

        data = []

        if start_year < 2024:
            data.append(
                EnergyDemand(sector=sector, year=start_year, api=self.api).get_data(),
            )
        if end_year >= 2024:
            data.append(
                EnergyDemand(sector=sector, year=end_year, api=self.api).get_data(),
            )
        return pd.concat(data)

    def get_projections(self) -> pd.DataFrame:
        """
        Get sector yearly END-USE ENERGY growth rates from AEO at a NATIONAL
        level.

        |      | residential | commercial  | industrial  | transport  | units |
        |----- |-------------|-------------|-------------|------------|-------|
        | 2018 |     ###     |     ###     |     ###     |     ###    |  ###  |
        | 2019 |     ###     |     ###     |     ###     |     ###    |  ###  |
        | 2020 |     ###     |     ###     |     ###     |     ###    |  ###  |
        | ...  |             |             |             |            |       |
        | 2049 |     ###     |     ###     |     ###     |     ###    |  ###  |
        | 2050 |     ###     |     ###     |     ###     |     ###    |  ###  |
        """
        years = range(2017, 2051)

        # sectors = ("residential", "commercial", "industry", "transport")
        sectors = ("residential", "commercial", "industry")

        df = pd.DataFrame(
            index=years,
        )

        for sector in sectors:
            sector_data = self.get_sector_data(years, sector).sort_index()
            df[sector] = sector_data.value

        df["units"] = "quads"
        return df


class AeoVmtScaler(DemandScaler):
    """Scales against EIA Annual Energy Outlook vehicle mile traveled projections."""

    def __init__(self, api: str, scenario: str = "reference"):
        self.api = api
        self.scenario = scenario
        self.region = "united_states"
        super().__init__()

    def get_historical_value(self, year: int, sector: str) -> float:
        """Returns single year value at a time."""
        return TransportationDemand(vehicle=sector, year=year, api=self.api).get_data(pivot=True).values[0][0]

    def get_future_values(
        self,
        year: int,
        sector: str,
    ) -> pd.DataFrame:
        """Returns all values from 2024 onwards."""
        return TransportationDemand(
            vehicle=sector,
            year=year,
            api=self.api,
            scenario=self.scenario,
        ).get_data()

    def get_projections(self) -> pd.DataFrame:
        """
        Get sector yearly END-USE ENERGY growth rates from AEO at a NATIONAL
        level.

        |      | light_duty | med_duty  | heavy_duty  | bus  | units |
        |----- |------------|-----------|-------------|------|-------|
        | 2018 |     ###    |    ###    |     ###     | ###  |  ###  |
        | 2019 |     ###    |    ###    |     ###     | ###  |  ###  |
        | 2020 |     ###    |    ###    |     ###     | ###  |  ###  |
        | ...  |            |           |             |      |       |
        | 2049 |     ###    |    ###    |     ###     | ###  |  ###  |
        | 2050 |     ###    |    ###    |     ###     | ###  |  ###  |
        """
        years = range(2017, 2051)

        vehicles = ("light_duty", "med_duty", "heavy_duty", "bus")

        df = pd.DataFrame(
            columns=["light_duty", "med_duty", "heavy_duty", "bus"],
            index=years,
        )

        for year in sorted(years):
            if year < 2024:
                for vehicle in vehicles:
                    df.at[year, vehicle] = self.get_historical_value(
                        year,
                        vehicle,
                    )

        for vehicle in vehicles:
            aeo = self.get_future_values(max(years), vehicle)
            for year in years:
                if year < 2024:
                    continue
                df.at[year, vehicle] = aeo.at[year, "value"]

        df["units"] = "thousand VMT"
        return df


class EfsElectricityScalar(DemandScaler):
    """Scales against NREL Electrification Futures Study electricity projections."""

    def __init__(self, filepath: str):
        self.efs = filepath
        self.region = "united_states"
        super().__init__()

    def read(self) -> pd.DataFrame:
        """Read in raw EFS data."""
        df = pd.read_csv(self.efs, engine="pyarrow")
        return (
            df.drop(
                columns=[
                    "Electrification",
                    "TechnologyAdvancement",
                    "LocalHourID",
                    "Sector",
                    "Subsector",
                ],
            )
            .groupby(["Year", "State"])
            .sum()
        )

    def interpolate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Function interpolates between provided demand data years."""
        efs_years = df.index
        new_years = range(min(efs_years), max(efs_years) + 1)
        df = df.reindex(new_years)
        return df.interpolate()

    def get_projections(self) -> pd.DataFrame:
        """
        Get sector yearly END-USE ELECTRICITY growth rates from EFS. Linear
        interpolates missing values.

        |      | power | units |
        |----- |-------|-------|
        | 2018 |  ###  |  ###  |
        | 2019 |  ###  |  ###  |
        | 2020 |  ###  |  ###  |
        | ...  |       |       |
        | 2049 |  ###  |  ###  |
        | 2050 |  ###  |  ###  |
        """
        df = self.read().reset_index()
        if self.region == "united_states":
            df = df.drop(columns="State").groupby("Year").sum()
        else:
            raise NotImplementedError
        df = self.interpolate(df)
        df = df.rename(columns={"LoadMW": "power"})
        df["units"] = "MWh"
        return df


###
# helpers
###


def get_demand_params(
    end_use: str,
    demand_params: dict[str, str] | None = None,
    **kwargs,
) -> tuple:
    """Gets hard coded demand options."""
    match end_use:
        case "power":  # electricity only study
            demand_profile = demand_params["profile"]
            demand_disaggregation = "pop"
            if demand_profile == "efs":
                scaling_method = "efs"
            elif demand_profile == "eia":
                demand_disaggregation = "ba"  # balancing areas are read from base buses
                scaling_method = "aeo_electricity"
            elif demand_profile == "ferc":
                scaling_method = "aeo_electricity"
            elif demand_profile == "eer":
                scaling_method = None
            elif demand_profile == "servm":
                # SERVM publishes one file per forecast year, so no scaling is
                # needed; its regions are their own disaggregation zone.
                demand_disaggregation = "servm"
                scaling_method = None
            else:
                logger.warning(
                    f"No scaling method available for {demand_profile} profile. Setting to 'aeo_electricity'",
                )
                scaling_method = "aeo_electricity"
        case "residential" | "commercial":
            demand_profile = "eulp"
            demand_disaggregation = "pop"
            scaling_method = "aeo_energy"
        case "industry":
            demand_profile = "cliu"
            demand_disaggregation = "cliu"
            scaling_method = "aeo_energy"
        case "transport":
            vehicle = kwargs.get("vehicle", None)
            if not vehicle:  # road transport
                demand_profile = "transport_efs_aeo"
                demand_disaggregation = "pop"
                scaling_method = "aeo_vmt"
            elif vehicle.startswith(("air", "rail", "boat")):
                demand_profile = "transport_aeo"
                demand_disaggregation = "pop"
                scaling_method = None  # will extract data for any year
            else:
                raise NotImplementedError
        case _:
            raise NotImplementedError

    return demand_profile, demand_disaggregation, scaling_method


###
# helpers
###


def _get_calendar_year(renewable_weather_years: list[int] | None) -> int | None:
    """Year whose weekdays activity-driven demand profiles are aligned to.

    This is the weather year: the renewable and heat-pump profiles are dated by
    it, and so are the weekdays a weather-year demand series carries.
    """
    if not renewable_weather_years:
        return None
    years = [int(year) for year in renewable_weather_years]
    if len(set(years)) > 1:
        logger.info(f"Several renewable weather years {years}; aligning demand weekdays to {years[0]}.")
    return years[0]


def _warn_profile_year_mismatch(profile_year: int, calendar_year: int | None) -> None:
    """Historical demand carries the weather and weekdays of its own year."""
    if calendar_year and profile_year != calendar_year:
        logger.warning(
            f"Demand profile year {profile_year} differs from renewable weather year {calendar_year}: "
            "demand and renewable profiles come from different weather and their weekends do not line up.",
        )


def _get_closest_efs_year(efs_years, investment_period):
    filtered_values = [y for y in efs_years if y <= investment_period]
    if not filtered_values:
        return None
    return max(filtered_values)


def _get_sector_fuels(end_use: str, vehicle: str | None = None) -> list[str]:
    """Get sector fuels.

    The trasportation makes this pretty ugly. But works for the time being.
    """
    demand = DemandFuels
    match end_use:
        case "residential" | "commercial":
            fuels = [
                demand.ELECTRICITY,
                demand.SPACE_HEATING,
                demand.SPACE_COOLING,
                demand.WATER_HEATING,
                demand.GAS_OTHER,
            ]
        case "industry":
            fuels = [demand.ELECTRICITY, demand.HEATING]
        case "transport":
            if not vehicle:
                fuels = [demand.LIGHT, demand.MEDIUM, demand.HEAVY, demand.BUS]
            else:  # non-road transport generated one at a time
                match vehicle:
                    case "air":
                        fuels = [demand.AIR_PSG]
                    case "boat-shipping":
                        fuels = [demand.BOAT_SHIP]
                    case "rail-passenger":
                        fuels = [demand.RAIL_PSG]
                    case "rail-shipping":
                        fuels = [demand.RAIL_SHIP]
                    case _:
                        raise NotImplementedError
        case _:
            raise NotImplementedError
    return [x.value for x in fuels]


###
# main entry point
###

if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        # snakemake = mock_snakemake(
        #     "build_electrical_demand",
        #     interconnect="texas",
        #     end_use="power",
        # )
        # snakemake = mock_snakemake(
        #     "build_transport_other_demand",
        #     interconnect="western",
        #     end_use="transport",
        #     vehicle="boat-shipping",
        # )
        snakemake = mock_snakemake(
            "build_service_demand",
            interconnect="eastern",
            end_use="residential",
        )
        # snakemake = mock_snakemake(
        #     "build_transport_road_demand",
        #     interconnect="western",
        #     end_use="transport",
        # )
        # snakemake = mock_snakemake(
        #     "build_sector_demand",
        #     interconnect="western",
        #     end_use="residential",
        # )
        # snakemake = mock_snakemake(
        #     "build_sector_demand",
        #     interconnect="western",
        #     end_use="residential",
        # )
    configure_logging(snakemake)

    n = pypsa.Network(snakemake.input.network)

    # add snapshots
    sns_config = snakemake.params.snapshots
    planning_horizons = snakemake.params.planning_horizons

    n.snapshots = get_multiindex_snapshots(sns_config, planning_horizons)
    n.set_investment_periods(periods=planning_horizons)

    # extract user demand configuration parameters

    demand_params = snakemake.params.get("demand_params", None)
    end_use = snakemake.wildcards.end_use
    eia_api = snakemake.params.eia_api

    vehicle = snakemake.wildcards.get("vehicle", None)

    planning_horizons = n.investment_periods.to_list()
    profile_year = snakemake.params.get("profile_year", None)
    calendar_year = _get_calendar_year(snakemake.params.get("renewable_weather_years", None))

    demand_profile, demand_disaggregation, scaling_method = get_demand_params(
        end_use,
        demand_params,
        vehicle=vehicle,
    )

    # set reading and writitng strategies

    demand_files = snakemake.input.demand_files

    sns = n.snapshots

    if demand_profile == "efs":
        # Find closest available EFS year (rounding down) for base year
        efs_years = (2018, 2020, 2024, 2030, 2040, 2050)
        base_year = _get_closest_efs_year(efs_years, min(planning_horizons))
        if base_year is None:
            logger.error(
                f"Planning horizon {min(planning_horizons)} is before earliest EFS year {min(efs_years)}. "
                "Cannot find base year for EFS data.",
            )
            sys.exit()
        if base_year != min(planning_horizons):
            logger.warning(
                f"Planning horizon {min(planning_horizons)} not in EFS years. "
                f"Using base year {base_year} for EFS data, will scale to planning horizon.",
            )
        reader = ReadEfs(demand_files)  # electricity-only EFS keeps its own calendar
        sns = n.snapshots.get_level_values(1).map(
            lambda x: x.replace(year=base_year),
        )

    elif demand_profile == "eia":
        assert profile_year in range(2018, 2024)
        _warn_profile_year_mismatch(profile_year, calendar_year)

        reader = ReadEia(demand_files)
        sns = n.snapshots.get_level_values(1).map(
            lambda x: x.replace(year=profile_year),
        )

    elif demand_profile == "eer":
        reader = ReadEer(
            demand_files,
            planning_horizons=planning_horizons,
            renewable_weather_years=snakemake.params.renewable_weather_years,
        )
        sns = n.snapshots.get_level_values(1)

    elif demand_profile == "servm":
        reader = ReadServm(
            demand_files,
            planning_horizons=planning_horizons,
            servm_weather_years=snakemake.params.get("servm_weather_years", None),
            renewable_weather_years=snakemake.params.get("renewable_weather_years", None),
            snapshots=n.snapshots,
        )
        sns = n.snapshots.get_level_values(1)

    elif demand_profile == "ferc":
        assert profile_year in range(2018, 2024)
        _warn_profile_year_mismatch(profile_year, calendar_year)

        reader = ReadFERC714(demand_files)
        sns = n.snapshots.get_level_values(1).map(
            lambda x: x.replace(year=profile_year),
        )

    elif demand_profile == "eulp":
        stock = {"residential": "res", "commercial": "com"}
        reader = ReadEulp(demand_files, stock[end_use])  # 'res' or 'com'
        sns = n.snapshots.get_level_values(1).map(
            lambda x: x.replace(year=2018),
        )
    elif demand_profile == "cliu":
        cliu_file = demand_files[0]
        epri_file = demand_files[1]
        mecs_file = demand_files[2]
        fips_file = demand_files[3]
        sns = n.snapshots.get_level_values(1).map(
            lambda x: x.replace(year=2014),
        )
        reader = ReadCliu(
            cliu_file,
            epri_filepath=epri_file,
            mecs_filepath=mecs_file,
            fips_filepath=fips_file,
            calendar_year=calendar_year,
        )
    elif demand_profile == "transport_efs_aeo":  # road vehicle transport
        efs_file = demand_files[0]
        vmt_ratios_file = demand_files[1]
        efs_years = (2018, 2020, 2024, 2030, 2040, 2050)
        replacement_year = _get_closest_efs_year(efs_years, profile_year)
        sns = n.snapshots.get_level_values(1).map(
            lambda x: x.replace(year=replacement_year),
        )
        reader = ReadTransportEfsAeo(
            vmt_ratios_file,
            efs_path=efs_file,
            api=eia_api,
            calendar_year=calendar_year,
        )
    elif demand_profile == "transport_aeo":  # non-road vehicle transport
        vmt_ratios_file = demand_files[0]
        sns = n.snapshots.get_level_values(1)
        investment_periods = planning_horizons
        v = vehicle.replace("-", "_")
        reader = ReadTransportAeo(
            vmt_ratios_file,
            vehicle=v,
            years=investment_periods,
            api=eia_api,
        )
    else:
        raise NotImplementedError

    if demand_disaggregation == "pop":
        writer = WritePopulation(n)
    elif demand_disaggregation == "cliu":
        cliu_file = snakemake.input.dissagregate_files
        base_buses = load_base_buses(
            snakemake.input.base_network,
            snakemake.input.busmap_b,
            snakemake.input.busmap_s,
        )
        writer = WriteIndustrial(n, cliu_file, base_buses)
    elif demand_disaggregation == "servm":
        writer = WriteServm(n, snakemake.input.dissagregate_files)
    elif demand_disaggregation == "ba":
        base_buses = load_base_buses(
            snakemake.input.base_network,
            snakemake.input.busmap_b,
            snakemake.input.busmap_s,
        )
        writer = WriteBalancingArea(n, base_buses)
    else:
        raise NotImplementedError

    demand_converter = Context(reader, writer)

    # extract demand based on strategies
    # this is raw demand, not scaled or garunteed to align to network snapshots

    if end_use == "power":  # only one demand for electricity only studies
        demand = demand_converter.prepare_demand(sns=sns)  # pd.DataFrame
        demands = {"electricity": demand}
    else:
        fuels = _get_sector_fuels(end_use, vehicle)
        demands = demand_converter.prepare_multiple_demands(
            end_use,  # residential, commercial, industry, transport
            fuels,
            sns=sns,
        )  # dict[str, pd.DataFrame]

    # persist the reader's own zonal, component-resolved demand before it is
    # disaggregated onto buses. For single-component profiles (efs, eer, ...)
    # this is simply the subsector='all' slice, so no profile needs special
    # casing here.
    zonal_output = snakemake.output.get("zonal_components", None)
    if zonal_output:
        zonal_demand = demand_converter.zonal_demand
        assert zonal_demand is not None, "no zonal demand captured during read"
        zonal_demand.astype(float).round(4).to_parquet(zonal_output)

    # scale demand and align snapshots. this is outside the main read/write
    # strategy as extra arguments are required to fill in data
    if scaling_method == "aeo_electricity":
        demand_scale_file = snakemake.params.pudl_path
    else:
        demand_scale_file = snakemake.input.get("demand_scaling_file", None)

    demand_formatter = DemandFormatter(
        n=n,
        scaling_method=scaling_method,
        filepath=demand_scale_file,
        api=eia_api,
    )

    formatted_demand = {}
    if end_use == "transport":  # transport fuel is actually vehicle types
        for fuel, demand in demands.items():
            vmt_conversion = VMT_UNIT_CONVERSION.get(fuel, 1)  # for buses
            formatted_demand[fuel] = demand_formatter.format_demand(demand, fuel).mul(vmt_conversion)
    else:
        for fuel, demand in demands.items():
            formatted_demand[fuel] = demand_formatter.format_demand(demand, end_use)

    # electricity sector study
    if end_use == "power":
        formatted_demand["electricity"].round(4).to_csv(
            snakemake.output.elec_demand,
            index=True,
        )
    else:
        for fuel in fuels:
            try:
                out_f = snakemake.output[fuel]
            except AttributeError as e:  # non-road transport is not indexed by fuel
                if len(snakemake.output) == 1:
                    out_f = snakemake.output[0]
                else:
                    raise KeyError(e)
            formatted_demand[fuel].round(4).to_pickle(
                out_f,
            )
