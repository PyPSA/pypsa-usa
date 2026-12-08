import sys

import pypsa

n = pypsa.Network(sys.argv[1])

ny_buses = n.buses.index[n.buses.reeds_state == "NY"]
print("NY buses found:", len(ny_buses))

carriers = ["CCGT", "OCGT", "coal-95CCS", "coal", "oil"]
mask = n.generators.carrier.isin(carriers) & n.generators.bus.isin(ny_buses)
cols = ["bus", "carrier", "p_nom", "p_nom_extendable", "p_nom_min", "p_nom_max", "p_min_pu", "build_year"]
sub = n.generators.loc[mask, cols]
print(sub.to_string())
print()
print("p_min_pu > 0 count:", (sub["p_min_pu"] > 0).sum())
print("retirable (extendable, p_nom>0) count:", ((sub["p_nom_extendable"]) & (sub["p_nom"] > 0)).sum())
