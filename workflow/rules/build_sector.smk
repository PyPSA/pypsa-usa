"""Rules for building sector coupling network"""


def sector_input_files(wildcards):
    input_files = {
        "network": NETWORKS
        + "{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}.nc",
        "tech_costs": RESOURCES
        + f"costs/sector_costs_{config['scenario']['planning_horizons'][0]}.csv",
    }
    if sector_on(wildcards.sector):
        input_files["county"] = DATA + "counties/cb_2020_us_county_500k.shp"
        # each investment period's costs, for fuel prices and hydrogen
        input_files["tech_costs_by_year"] = expand(
            COSTS + "costs_{year}.csv",
            year=config["scenario"]["planning_horizons"],
        )
    if gas_sector_on(wildcards.sector):
        ng_files = {
            "pipeline_capacity": DATA
            + "natural_gas/EIA-StatetoStateCapacity_Feb2024.xlsx",
            "pipeline_shape": DATA + "natural_gas/pipelines.geojson",
            "eia_757": DATA + "natural_gas/EIA-757.csv",
            "cop_soil_total": HEATING_COP
            + "{interconnect}/cop_soil_total_elec_s{simpl}_c{clusters}.nc",
            "cop_soil_rural": HEATING_COP
            + "{interconnect}/cop_soil_rural_elec_s{simpl}_c{clusters}.nc",
            "cop_soil_urban": HEATING_COP
            + "{interconnect}/cop_soil_urban_elec_s{simpl}_c{clusters}.nc",
            "cop_air_total": HEATING_COP
            + "{interconnect}/cop_air_total_elec_s{simpl}_c{clusters}.nc",
            "cop_air_rural": HEATING_COP
            + "{interconnect}/cop_air_rural_elec_s{simpl}_c{clusters}.nc",
            "cop_air_urban": HEATING_COP
            + "{interconnect}/cop_air_urban_elec_s{simpl}_c{clusters}.nc",
            "clustered_pop_layout": POPULATION
            + "{interconnect}/pop_layout_elec_s{simpl}_c{clusters}.csv",
            "ev_policy": config["sector"]["transport_sector"]["ev_policy"],
            "residential_stock": "repo_data/sectors/residential_stock",
            "commercial_stock": "repo_data/sectors/commercial_stock",
            "industrial_stock": "repo_data/sectors/industrial_stock/Table5_6.xlsx",
        }
        input_files.update(ng_files)

    if hydrogen_sector_on(wildcards.sector):
        input_files.update(
            {
                "h2_demand": "repo_data/hydrogen/adp2024_h2_demand.csv",
                "h2_storage_sites": "repo_data/hydrogen/h2_storage_sites.gpkg",
                # hydrogen pipelines may follow the natural gas pipelines
                "pipeline_capacity": DATA
                + "natural_gas/EIA-StatetoStateCapacity_Feb2024.xlsx",
            }
        )

    if config["co2"]["storage"] is True:
        input_files.update(
            {"co2_storage": CO2 + "{interconnect}/co2_storage_s{simpl}_{clusters}.csv"}
        )

    return input_files


rule add_sectors:
    params:
        snapshots=config["snapshots"],
        api=config["api"],
        sector=config["sector"],
        pudl_path=config_provider("pudl_path"),
        costs=config_provider("costs"),
        planning_horizons=config_provider("scenario", "planning_horizons"),
    input:
        unpack(sector_input_files),
    output:
        network=NETWORKS
        + "{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}.nc",
    log:
        "logs/add_sectors/{interconnect}/elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}.log",
    benchmark:
        BENCHMARKS
        +"{interconnect}/add_sectors_elec_s{simpl}_c{clusters}_ec_l{ll}_{opts}_{sector}"
    group:
        "prepare"
    threads: 1
    resources:
        mem_mb=4000,
        # grouped with add_extra_components and prepare_network: the three must
        # ask for the same walltime, or Snakemake refuses the group
        walltime=config_provider("walltime", "add_sectors", default="02:00:00"),
    script:
        "../scripts/add_sectors.py"


rule build_population_layouts:
    input:
        county_shapes=DATA + "counties/cb_2020_us_county_500k.shp",
        urban_percent=DATA + "urbanization/DECENNIALDHC2020.H2-Data.csv",
        population=DATA + "population/DECENNIALDHC2020.P1-Data.csv",
        cutout=lambda wildcards: expand(
            "cutouts/" + CDIR + "usa_era5_" + "{renewable_weather_year}" + ".nc",
            renewable_weather_year=config["renewable_weather_years"],
        ),
    output:
        pop_layout_total=POPULATION + "{interconnect}/pop_layout_total.nc",
        pop_layout_urban=POPULATION + "{interconnect}/pop_layout_urban.nc",
        pop_layout_rural=POPULATION + "{interconnect}/pop_layout_rural.nc",
    log:
        LOGS + "{interconnect}/build_population_layouts.log",
    resources:
        mem_mb=20000,
    benchmark:
        BENCHMARKS + "{interconnect}/build_population_layouts"
    threads: 8
    conda:
        "../envs/environment.yaml"
    script:
        "../scripts/build_population_layouts.py"


rule build_temperature_profiles:
    wildcard_constraints:
        scope="urban|rural|total",
    params:
        snapshots=config["snapshots"],
    input:
        pop_layout=POPULATION + "{interconnect}/pop_layout_{scope}.nc",
        regions_onshore=GEOSPATIAL
        + "{interconnect}/regions_onshore_s{simpl}_{clusters}.geojson",
        cutout=lambda wildcards: expand(
            "cutouts/" + CDIR + "usa_era5_" + "{renewable_weather_year}" + ".nc",
            renewable_weather_year=config["renewable_weather_years"],
        ),
    output:
        temp_soil=TEMPERATURE
        + "{interconnect}/temp_soil_{scope}_elec_s{simpl}_c{clusters}.nc",
        temp_air=TEMPERATURE
        + "{interconnect}/temp_air_{scope}_elec_s{simpl}_c{clusters}.nc",
    resources:
        mem_mb=20000,
    threads: 8
    log:
        LOGS
        + "{interconnect}/build_temperature_profiles_{scope}_{simpl}_{clusters}.log",
    benchmark:
        (
            BENCHMARKS
            + "{interconnect}/build_temperature_profiles/{scope}_s{simpl}_c{clusters}"
        )
    conda:
        "../envs/environment.yaml"
    script:
        "../scripts/build_temperature_profiles.py"


rule build_clustered_population_layouts:
    input:
        pop_layout_total=POPULATION + "{interconnect}/pop_layout_total.nc",
        pop_layout_urban=POPULATION + "{interconnect}/pop_layout_urban.nc",
        pop_layout_rural=POPULATION + "{interconnect}/pop_layout_rural.nc",
        regions_onshore=GEOSPATIAL
        + "{interconnect}/regions_onshore_s{simpl}_{clusters}.geojson",
        cutout=lambda wildcards: expand(
            "cutouts/" + CDIR + "usa_era5_" + "{renewable_weather_year}" + ".nc",
            renewable_weather_year=config["renewable_weather_years"],
        ),
    output:
        clustered_pop_layout=POPULATION
        + "{interconnect}/pop_layout_elec_s{simpl}_c{clusters}.csv",
    log:
        LOGS
        + "{interconnect}/build_clustered_population_layouts_{simpl}_{clusters}.log",
    resources:
        mem_mb=50000,
    benchmark:
        (
            BENCHMARKS
            + "{interconnect}/build_clustered_population_layouts/s{simpl}_c{clusters}"
        )
    conda:
        "../envs/environment.yaml"
    script:
        "../scripts/build_clustered_population_layouts.py"


rule build_cop_profiles:
    params:
        heat_pump_sink_T=config["sector"]["heating"]["heat_pump_sink_T"],
    input:
        temp_soil_total=TEMPERATURE
        + "{interconnect}/temp_soil_total_elec_s{simpl}_c{clusters}.nc",
        temp_soil_rural=TEMPERATURE
        + "{interconnect}/temp_soil_rural_elec_s{simpl}_c{clusters}.nc",
        temp_soil_urban=TEMPERATURE
        + "{interconnect}/temp_soil_urban_elec_s{simpl}_c{clusters}.nc",
        temp_air_total=TEMPERATURE
        + "{interconnect}/temp_air_total_elec_s{simpl}_c{clusters}.nc",
        temp_air_rural=TEMPERATURE
        + "{interconnect}/temp_air_rural_elec_s{simpl}_c{clusters}.nc",
        temp_air_urban=TEMPERATURE
        + "{interconnect}/temp_air_urban_elec_s{simpl}_c{clusters}.nc",
    output:
        cop_soil_total=HEATING_COP
        + "{interconnect}/cop_soil_total_elec_s{simpl}_c{clusters}.nc",
        cop_soil_rural=HEATING_COP
        + "{interconnect}/cop_soil_rural_elec_s{simpl}_c{clusters}.nc",
        cop_soil_urban=HEATING_COP
        + "{interconnect}/cop_soil_urban_elec_s{simpl}_c{clusters}.nc",
        cop_air_total=HEATING_COP
        + "{interconnect}/cop_air_total_elec_s{simpl}_c{clusters}.nc",
        cop_air_rural=HEATING_COP
        + "{interconnect}/cop_air_rural_elec_s{simpl}_c{clusters}.nc",
        cop_air_urban=HEATING_COP
        + "{interconnect}/cop_air_urban_elec_s{simpl}_c{clusters}.nc",
    resources:
        mem_mb=20000,
    log:
        LOGS + "{interconnect}/build_cop_profiles_s{simpl}_c{clusters}.log",
    benchmark:
        BENCHMARKS + "{interconnect}/build_cop_profiles/s{simpl}_c{clusters}"
    conda:
        "../envs/environment.yaml"
    script:
        "../scripts/build_cop_profiles.py"


rule build_co2_storage:
    input:
        regions_onshore=GEOSPATIAL
        + "{interconnect}/regions_onshore_s{simpl}_{clusters}.geojson",
        co2_storage="repo_data/geospatial/co2_storage/co2_storage.geojson",
    output:
        co2_storage=CO2 + "{interconnect}/co2_storage_s{simpl}_{clusters}.csv",
    log:
        LOGS + "{interconnect}/build_co2_storage_s{simpl}_{clusters}.log",
    resources:
        mem_mb=5000,
    conda:
        "../envs/environment.yaml"
    script:
        "../scripts/build_co2_storage.py"
