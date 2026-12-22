# Pumped hydro storage inputs

## Existing plants

- `cap_existing_psh.csv`: operational capacity [MW], pump capacity [MW] and maximum energy [MWh] of the existing pumped hydro fleet by county, from ORNL HydroSource. Verbatim copy of [ReEDS](https://github.com/ReEDS-Model/ReEDS) `inputs/storage/cap_existing_psh.csv`, release `2026.09.21` (git blob `998fb29006129d445a6e9db4d76f3db424d99b20`, unchanged on `main` as of 2026-11-30).
- `existing_psh_reeds_county.csv`: the ReEDS county (`r`) of each EIA-860 pumped storage plant (prime mover `PS`). Most plants lie in their county by EIA latitude/longitude. The exceptions are dams on county lines, where ReEDS uses the other bank (Jocassee, Smith Mountain, Raccoon Mountain, Grand Coulee, Richard B. Russell), and Rocky River, which ReEDS keys by Connecticut's planning region `09190`.

`add_electricity` gives each existing pumped hydro unit the storage duration of its county, `max_energy_MWh / operational_capacity_MW` (ReEDS `GSw_HydroPSHDurData`). Plants in neither file keep a 24 h duration.

## New-build supply curves

`40-100-dam-height-{8,10,12}hr-no-croplands-no-ephemeral-no-highways.gpkg`: closed-loop sites from the [NREL PSH supply curves](https://www.nrel.gov/gis/psh-supply-curves).
