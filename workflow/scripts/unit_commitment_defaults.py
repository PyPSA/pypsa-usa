"""Per-carrier unit-commitment defaults and bounds (stdlib only).

Shared by ``build_powerplants`` (clamping and filling the UC columns of the
existing fleet) and ``add_extra_components`` (UC parameters of the generic
thermal candidates, which take the carrier defaults below times a reference
unit size from ``repo_data/unit_commitment/candidate_units.csv``).
"""

# ======================================================================
# Unit-commitment parameter bounds
# ======================================================================
# The UC columns written to powerplants.csv come from the WECC ADS merge and,
# where ADS has no match, from `impute_missing_plant_data` group means. Both
# paths produce values that are physically impossible for the unit they land
# on:
#   * absolute ($, not $/MW) start-up costs imputed onto sub-MW units, giving
#     start costs up to 1e6 $/MW,
#   * baseload min-up/min-down times imputed onto aircraft-derivative peakers,
#   * EIA-860 `minimum_load_mw` reported at plant level but joined to a single
#     sub-unit, giving minimum_load_mw > p_nom (p_min_pu > 1),
#   * NaNs, which `add_electricity` otherwise fills with the PyPSA defaults
#     (min_up_time=0, min_down_time=0, start_up_cost=0) — i.e. a unit that is
#     infinitely flexible and free to cycle.
# With `conventional.unit_commitment: true` every one of those either distorts
# the dispatch or makes the MILP infeasible, so they are clamped in
# build_powerplants.sanitize_uc_parameters, at the source, rather than in each
# consumer.
#
# Bounds are per carrier and deliberately wide: the intent is to remove the
# impossible, not to overwrite plausible unit-specific data.
#
# Keys, all applied only to the committable (conventional thermal) carriers:
#   up_h / down_h : (min, max, default) minimum up / down time, in HOURS.
#                   `add_electricity` hands these to PyPSA's `min_up_time` /
#                   `min_down_time`, whose unit is SNAPSHOTS — the hours->
#                   snapshots rescale happens in prepare_network when the
#                   `{opts}` string reduces the temporal resolution.
#   ramp          : (min, max, default) ramp limit, per-unit of p_nom per HOUR.
#   start_usd_mw  : (min, max, default) start-up cost in $ per MW of p_nom.
#   p_min_pu      : (max, default) minimum stable level as a fraction of p_nom.
UC_CARRIERS = ("nuclear", "coal", "CCGT", "OCGT", "oil", "biomass", "geothermal", "waste")

UC_BOUNDS = {
    # Nuclear cycles on refueling timescales; NRC/EPRI load-follow studies put
    # min up/down at ~1 day, ramp at ~5-25 %/h, start cost ~100 $/MW, and a
    # minimum stable level of 40-60 % (French load-follow practice).
    "nuclear": {
        "up_h": (8.0, 168.0, 24.0),
        "down_h": (8.0, 168.0, 24.0),
        "ramp": (0.05, 1.0, 0.25),
        "start_usd_mw": (20.0, 500.0, 100.0),
        "p_min_pu": (0.90, 0.50),
    },
    # Coal steam: NREL/Intertek cycling study — warm start 4-12 h, min load
    # 25-50 % of rating, ramp 20-60 %/h, warm-start cost 100-300 $/MW.
    "coal": {
        "up_h": (2.0, 48.0, 8.0),
        "down_h": (2.0, 48.0, 8.0),
        "ramp": (0.10, 1.0, 0.40),
        "start_usd_mw": (30.0, 600.0, 200.0),
        "p_min_pu": (0.80, 0.40),
    },
    # Combined cycle: CAISO/WECC ADS typical min up 2-6 h, min down 4-8 h,
    # min load 30-50 % (1x1 mode), ramp 40-100 %/h, warm start 50-100 $/MW.
    "CCGT": {
        "up_h": (1.0, 24.0, 4.0),
        "down_h": (1.0, 24.0, 6.0),
        "ramp": (0.20, 1.0, 0.60),
        "start_usd_mw": (20.0, 300.0, 75.0),
        "p_min_pu": (0.80, 0.40),
    },
    # Simple-cycle CT: designed to start in <1 h; min up/down 1 h, full-range
    # ramp, min load 20-50 %, start cost 80-120 $/MW (NREL cycling study).
    "OCGT": {
        "up_h": (1.0, 8.0, 1.0),
        "down_h": (1.0, 8.0, 1.0),
        "ramp": (0.20, 1.0, 1.0),
        "start_usd_mw": (20.0, 300.0, 100.0),
        "p_min_pu": (0.70, 0.30),
    },
    # Oil-fired units in the fleet are overwhelmingly small recip/CT peakers;
    # treat them like OCGT but allow a slightly wider start-cost band because
    # distillate start fuel is expensive.
    "oil": {
        "up_h": (1.0, 8.0, 1.0),
        "down_h": (1.0, 8.0, 1.0),
        "ramp": (0.20, 1.0, 1.0),
        "start_usd_mw": (20.0, 400.0, 100.0),
        "p_min_pu": (0.70, 0.30),
    },
    # Biomass steam: small stoker/BFB boilers, cycled rarely; min up/down of a
    # few hours, slow ramp, min load ~40 %.
    "biomass": {
        "up_h": (1.0, 24.0, 4.0),
        "down_h": (1.0, 24.0, 4.0),
        "ramp": (0.05, 1.0, 0.30),
        "start_usd_mw": (10.0, 300.0, 60.0),
        "p_min_pu": (0.80, 0.40),
    },
    # Geothermal binary/flash plants run baseload; ADS reports zero start cost
    # for every unit, which under UC makes cycling free. Floor it so the model
    # does not use geothermal as a zero-cost switching resource.
    "geothermal": {
        "up_h": (1.0, 24.0, 8.0),
        "down_h": (1.0, 24.0, 6.0),
        "ramp": (0.05, 1.0, 0.20),
        "start_usd_mw": (5.0, 200.0, 30.0),
        "p_min_pu": (0.90, 0.50),
    },
    # MSW/landfill-gas steam: baseload-ish, must keep burning feedstock; same
    # envelope as biomass.
    "waste": {
        "up_h": (1.0, 24.0, 6.0),
        "down_h": (1.0, 24.0, 4.0),
        "ramp": (0.05, 1.0, 0.30),
        "start_usd_mw": (5.0, 200.0, 30.0),
        "p_min_pu": (0.80, 0.40),
    },
}
