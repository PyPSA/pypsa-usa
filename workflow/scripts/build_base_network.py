"""Builds base pypsa network with lines, buses, transformers."""

# BY PyPSA-USA Authors
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
from _helpers import collapse_eia_balancing_areas, configure_logging, log_network_schema
from build_bus_population import assign_load_weight, load_county_population
from build_shapes import load_na_shapes
from constants import EARTH_RADIUS_KM, FWD_SUFFIX, REC_TRADING_ZONE_MAPPER, REV_SUFFIX, STATE_2_CODE
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
from sklearn.neighbors import BallTree

logger = logging.getLogger(__name__)

# Breakthrough Energy numbers its offshore substations from this id upwards; they
# are used to locate the offshore points of interconnection and then removed. A
# grid rebuilt from HIFLD (build_hifld_grid) has no offshore substations at all,
# and its substation ids start at 100000, so the test must not be applied to it.
BE_OFFSHORE_SUB_ID_MIN = 41012

# BE substations taken as Texas offshore wind points of interconnection (BE has
# no Texas offshore lines to find them from).
TEXAS_POI_SUB_IDS = [40893, 40894, 40729, 40908, 40854, 40760, 40776]


def add_buses_from_file(
    n: pypsa.Network,
    buses: gpd.GeoDataFrame,
    interconnect: str,
    offshore_sub_id_min: int | None = BE_OFFSHORE_SUB_ID_MIN,
) -> pypsa.Network:
    if interconnect != "usa":
        buses = buses.query(
            "interconnect == @interconnect",
        )

    logger.info(f"Adding {len(buses)} buses to the network.")

    n.add(
        "Bus",
        buses.index,
        Pd=buses.Pd,  # BE nominal demand, kept for reference
        load_weight=buses.load_weight,  # used to decompose zone demand to bus demand
        v_nom=buses.baseKV,
        balancing_area=buses.balancing_area,
        state=buses.state,
        country=buses.country,
        county=buses.county,
        reeds_zone=buses.reeds_zone,
        reeds_ba=buses.reeds_ba,
        interconnect=buses.interconnect,
        x=buses.lon,
        y=buses.lat,
        sub_id=buses.sub_id.astype(int),
        substation_off=False,
        poi=False,
    )

    if offshore_sub_id_min is not None:
        n.buses.loc[n.buses.sub_id.astype(int) >= offshore_sub_id_min, "substation_off"] = True  # mark offshore buses
    return n


#: System base of the per-unit branch impedances in the TAMU/Breakthrough grid (MVA)
TAMU_S_BASE = 100


def add_branches_from_file(n: pypsa.Network, fn_branches: str) -> pypsa.Network:
    branches = pd.read_csv(
        fn_branches,
        dtype={"from_bus_id": str, "to_bus_id": str},
        index_col=0,
    ).query("from_bus_id in @n.buses.index and to_bus_id in @n.buses.index")
    branches.loc[branches.rateA == 0, "rateA"] = 0.01

    for tech in ["Line", "Transformer"]:
        tech_branches = branches.query("branch_device_type == @tech")
        logger.info(f"Adding {len(tech_branches)} branches as {tech}s to the network.")

        # The file gives r, x and b in per unit of S_base = 100 MVA
        if tech == "Line":
            # pypsa takes line impedances in Ohm and Siemens
            v_nom_sq = n.buses.loc[tech_branches.from_bus_id]["v_nom"].values ** 2
            impedance = {
                "r": tech_branches.r * v_nom_sq / TAMU_S_BASE,
                "x": tech_branches.x * v_nom_sq / TAMU_S_BASE,
                "b": tech_branches.b / v_nom_sq,
                "type": "temp",  # temporarily then over ridden by assign_line_types
            }
        else:
            # pypsa takes transformer impedances in per unit of the transformer's s_nom;
            # the file follows MATPOWER, whose branches are PI models
            rating = tech_branches.rateA / TAMU_S_BASE
            impedance = {
                "r": tech_branches.r * rating,
                "x": tech_branches.x * rating,
                "b": tech_branches.b / rating,
                "model": "pi",
            }

        n.add(
            tech,
            tech_branches.index,
            bus0=tech_branches.from_bus_id,
            bus1=tech_branches.to_bus_id,
            s_nom=tech_branches.rateA,
            v_nom=tech_branches.from_bus_id.map(n.buses.v_nom),
            interconnect=tech_branches.interconnect,
            carrier="AC",
            underwater_fraction=0.0,
            **impedance,
        )
    return n


def add_custom_line_type(n: pypsa.Network):
    n.line_types.loc["temp"] = pd.Series(
        [60, 0.0683, 0.335, 15, 1.01],
        index=["f_nom", "r_per_length", "x_per_length", "c_per_length", "i_nom"],
    )


def assign_line_types(n: pypsa.Network, line_types: dict):
    n.lines.type = n.lines.v_nom.map(line_types)


def add_dclines_from_file(n: pypsa.Network, fn_dclines: str) -> pypsa.Network:
    dclines = pd.read_csv(
        fn_dclines,
        dtype={"from_bus_id": str, "to_bus_id": str},
        index_col=0,
    ).query("from_bus_id in @n.buses.index and to_bus_id in @n.buses.index")

    logger.info(f"Adding {len(dclines)} dc-lines as Links to the network.")

    n.add(
        "Link",
        dclines.index,
        suffix=FWD_SUFFIX,
        bus0=dclines.from_bus_id,
        bus1=dclines.to_bus_id,
        p_nom=dclines.Pt,
        carrier="DC",
        underwater_fraction=0.0,  # DC line in bay is underwater, but does network have this line?
    )

    n.add(
        "Link",
        dclines.index,
        suffix=REV_SUFFIX,
        bus0=dclines.to_bus_id,
        bus1=dclines.from_bus_id,
        p_nom=dclines.Pt,
        carrier="DC",
        underwater_fraction=0.0,  # DC line in bay is underwater, but does network have this line?
    )

    return n


def assign_sub_id(buses: pd.DataFrame, bus_locs: pd.DataFrame) -> pd.DataFrame:
    """Adds sub id to dataframe as a new column."""
    buses["sub_id"] = bus_locs.sub_id
    return buses


def assign_bus_location(buses: pd.DataFrame, buslocs: pd.DataFrame) -> gpd.GeoDataFrame:
    """Attaches coordinates and sub ids to each bus."""
    gdf_bus = pd.merge(
        buses,
        buslocs[["lat", "lon"]],
        left_index=True,
        right_index=True,
        how="left",
    )
    gdf_bus["geometry"] = gpd.points_from_xy(gdf_bus["lon"], gdf_bus["lat"])
    return gpd.GeoDataFrame(gdf_bus, crs=4326)


def map_bus_to_region(
    buses: gpd.GeoDataFrame,
    shape: gpd.GeoDataFrame,
    names: str,
) -> gpd.GeoDataFrame:
    """
    Maps a bus to a geographic region.

    A bus inside two overlapping polygons (the balancing-area and ReEDS shapes
    overlap along a few borders, e.g. NYISO/PJM/ISONE) matches both. Only the
    first match is kept, so the result has exactly one row per bus.

    Args:
        buses: gpd.GeoDataFrame,
        shape: gpd.GeoDataFrame,
        name: str
            column name in shape to merge
    """
    names.append("geometry")
    shape_filtered = shape[names]
    joined = gpd.sjoin(buses, shape_filtered, how="left").drop(columns=["index_right"])
    duplicated = joined.index.duplicated(keep="first")
    if duplicated.any():
        logger.info(
            "%d bus(es) lie in more than one %s polygon; keeping the first match.",
            joined.index[duplicated].nunique(),
            "/".join(names[:-1]),
        )
    return joined[~duplicated]


def assign_line_length(n: pypsa.Network):
    """Assigns line length to each line in the network using Haversine distance."""
    bus_df = n.buses[["x", "y"]]
    n.lines["length"] = pypsa.geo.haversine_pts(bus_df.loc[n.lines.bus0], bus_df.loc[n.lines.bus1])


def assign_link_length_and_efficiency(n: pypsa.Network, length_factor: float):
    """Assigns link length and efficiency to each link (DC transmission line) in the network using Haversine distance."""
    bus_df = n.buses[["x", "y"]]
    distances = pypsa.geo.haversine_pts(bus_df.loc[n.links.bus0], bus_df.loc[n.links.bus1])
    n.links["length"] = distances
    # 2% loss for inverters, 3%/1000km loss for DC lines, https://www.nature.com/articles/s41560-025-01752-6#Sec14
    n.links["efficiency"] = 1 - 0.02 - 0.03 * distances * length_factor / 1000


def create_grid(polygon, cell_size):
    """
    Creates a grid of square cells over a given polygon and returns the centers
    of the cells.

    :param polygon: A Shapely Polygon object.
    :param cell_size: The length of each side of the square cells.
    :return: List of (latitude, longitude) tuples for the center of each
        cell.
    """
    minx, miny, maxx, maxy = polygon.bounds
    grid_cells = []

    # Create the grid cells
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            grid_cells.append(
                Polygon(
                    [
                        (x, y),
                        (x + cell_size, y),
                        (x + cell_size, y + cell_size),
                        (x, y + cell_size),
                    ],
                ),
            )
            y += cell_size
        x += cell_size

    # Convert to a GeoDataFrame
    grid_gdf = gpd.GeoDataFrame(geometry=grid_cells)

    # Filter to only those cells that intersect the polygon
    intersecting_cells = grid_gdf[grid_gdf.intersects(polygon)]

    # Find the center of each cell
    centers = intersecting_cells.geometry.centroid

    # Remove centroids that are outside of the polygon
    centers = [center for center in centers if center.within(polygon)]

    # Return the coordinates of the centers
    return [(center.y, center.x) for center in centers]


def build_offshore_buses(
    offshore_shapes: gpd.GeoDataFrame,
    offshore_spacing: int,
) -> pd.DataFrame:
    """
    Build dataframe of offshore buses by creating evenly spaced grid cells inside of the offshore shapes.

    Args:
        offshore_shapes: gpd.GeoDataFrame
            Offshore shapes to create grid cells inside of.
        offshore_spacing: int
            Spacing between grid cells in meters.
    """
    offshore_buses = pd.DataFrame()
    offshore_shapes = offshore_shapes.to_crs("EPSG:5070")
    for shape in offshore_shapes.geometry:
        cell_centers = create_grid(shape, offshore_spacing)
        cell_centers = pd.DataFrame(cell_centers, columns=["lat", "lon"])
        offshore_buses = pd.concat([offshore_buses, cell_centers], ignore_index=True)
    # reproject back to EPSG:4326
    offshore_buses = gpd.GeoDataFrame(
        offshore_buses,
        geometry=gpd.points_from_xy(offshore_buses.lon, offshore_buses.lat),
        crs="EPSG:5070",
    )
    offshore_buses = offshore_buses.to_crs("EPSG:4326")
    offshore_buses.lat = offshore_buses.geometry.y
    offshore_buses.lon = offshore_buses.geometry.x
    offshore_buses["sub_id"] = np.arange(50000, 50000 + len(offshore_buses))  # replace with onshore sub_ids
    offshore_buses.index = np.arange(3008161, 3008161 + len(offshore_buses))
    return offshore_buses


def add_offshore_buses(n: pypsa.Network, offshore_buses: pd.DataFrame) -> pypsa.Network:
    """Add offshore buses to network and assigns it a POI."""
    n.add(
        "Bus",
        offshore_buses.index,
        Pd=0,
        load_weight=0,
        v_nom=230,
        balancing_area="Offshore",
        state="Offshore",
        country="US",
        interconnect="Offshore",
        x=offshore_buses.lon,
        y=offshore_buses.lat,
        substation_off=True,
        poi_sub=False,
        poi_bus=False,
    )

    # assigns offshore buses to an onshore POI as sub_id
    poi_buses = n.buses.loc[n.buses.poi_sub]  # identify the buses at the POI
    eligible_poi_buses = poi_buses.loc[poi_buses.groupby("sub_id")["v_nom"].idxmax()]
    offshore_buses_matched = match_missing_buses(eligible_poi_buses, n.buses.loc[n.buses.substation_off])

    # Reassign offshore buses region attributes from their POI bus assignments
    region_attrs = ["sub_id", "balancing_area", "state", "country", "interconnect", "reeds_zone", "reeds_ba", "county"]
    for attr in region_attrs:
        n.buses.loc[offshore_buses_matched.index, attr] = n.buses.loc[
            offshore_buses_matched.bus_assignment,
            attr,
        ].values
    return n


def assign_texas_poi(n: pypsa.Network) -> pypsa.Network:
    tx_pois_bus = [3007405, 3007407, 3007096, 3007429, 3007321, 3007171, 3007205]
    n.buses.loc[n.buses.sub_id.isin(TEXAS_POI_SUB_IDS), "poi_sub"] = True
    n.buses.loc[n.buses.sub_id.isin(tx_pois_bus), "poi_bus"] = True
    return n


def identify_osw_poi(n: pypsa.Network) -> pypsa.Network:
    """Identify offshore wind points of interconnections in the base network."""
    offshore_lines = n.lines.loc[n.lines.bus0.isin(n.buses.loc[n.buses.substation_off].index)]
    poi_bus_ids = offshore_lines.bus1.unique()
    poi_sub_ids = n.buses.loc[poi_bus_ids, "sub_id"].unique()
    n.buses.loc[n.buses.index.isin(poi_bus_ids), "poi_bus"] = True
    n.buses.loc[n.buses.sub_id.isin(poi_sub_ids), "poi_sub"] = True
    n.buses.poi_bus = n.buses.poi_bus.astype(bool).fillna(False)
    n.buses.poi_sub = n.buses.poi_sub.astype(bool).fillna(False)
    return n


#: Bus attributes an island bus takes from the substation it is merged into.
ISLAND_MERGE_ATTRS = [
    "sub_id",
    "x",
    "y",
    "balancing_area",
    "state",
    "country",
    "county",
    "reeds_zone",
    "reeds_ba",
    "reeds_state",
    "nerc_reg",
    "trans_reg",
    "trans_grp",
    "rec_trading_zone",
]

#: An island is merged only if one of its buses is this close to the main network (km).
ISLAND_MERGE_MAX_DISTANCE_KM = 50.0
#: An island is merged only if it holds at most this share of its interconnection's load weight.
ISLAND_MERGE_MAX_LOAD_SHARE = 0.01


def merge_footprint_islands(n: pypsa.Network) -> pypsa.Network:
    """Merge the small islands a footprint filter cut off into the nearest main-network substation.

    Cutting a grid at a footprint boundary removes the lines that leave the
    footprint, which can strand a few buses on the boundary in AC islands. Each
    island would need its own cluster downstream. Per interconnection, the
    largest AC component (lines and transformers) is the main network. An island
    within :data:`ISLAND_MERGE_MAX_DISTANCE_KM` of it and holding at most
    :data:`ISLAND_MERGE_MAX_LOAD_SHARE` of the interconnection's load weight (bus
    share without load weights) takes the substation (``sub_id``, coordinates and
    region attributes) of the main-network bus nearest to it, so
    ``aggregate_to_substations`` merges it there with its load and generation.
    Offshore buses share the ``sub_id`` of their point of interconnection; those
    of an island's substations follow it, keeping their own coordinates.

    A larger or more distant island is a real part of the footprint (a second
    area of a non-contiguous footprint, or a part of a state whose lines connect
    only through a neighbour). It stays as its own component and gets its own
    clusters downstream.
    """
    is_offshore = n.buses.get("substation_off", pd.Series(False, index=n.buses.index)).astype(bool)
    onshore = n.buses.index[~is_offshore]
    pos = pd.Series(np.arange(len(n.buses)), index=n.buses.index)
    branches = pd.concat([n.lines[["bus0", "bus1"]], n.transformers[["bus0", "bus1"]]])
    graph = coo_matrix(
        (np.ones(len(branches)), (pos[branches.bus0].to_numpy(), pos[branches.bus1].to_numpy())),
        shape=(len(n.buses), len(n.buses)),
    )
    _, component = connected_components(graph, directed=False)
    component = pd.Series(component, index=n.buses.index)
    attrs = [a for a in ISLAND_MERGE_ATTRS if a in n.buses.columns]

    merged, islands = [], 0
    for interconnect, group in n.buses.loc[onshore].groupby("interconnect"):
        comp = component[group.index]
        main = comp.value_counts().index[0]
        main_buses = group.index[comp == main]
        weight = group.load_weight.astype(float) if "load_weight" in group else pd.Series(np.nan, index=group.index)
        if not weight.sum() > 0:
            weight = pd.Series(1.0, index=group.index)
        tree = BallTree(np.radians(n.buses.loc[main_buses, ["y", "x"]].to_numpy(dtype=float)), metric="haversine")
        for _, members in comp[comp != main].groupby(comp):
            distance, index = tree.query(np.radians(n.buses.loc[members.index, ["y", "x"]].to_numpy(dtype=float)), k=1)
            distance_km = distance[:, 0].min() * EARTH_RADIUS_KM
            share = weight[members.index].sum() / weight.sum()
            if distance_km > ISLAND_MERGE_MAX_DISTANCE_KM or share > ISLAND_MERGE_MAX_LOAD_SHARE:
                states = sorted(n.buses.loc[members.index, "state"].dropna().unique()) if "state" in n.buses else []
                logger.warning(
                    f"Keeping an AC island of {len(members)} buses in {interconnect} ({', '.join(states) or 'no state'}; "
                    f"{share:.2%} of load weight, {distance_km:.0f} km from the main network) as its own component; "
                    "it needs its own cluster downstream.",
                )
                continue
            target = main_buses[index[distance[:, 0].argmin(), 0]]
            offshore = n.buses.index[is_offshore & n.buses.sub_id.isin(n.buses.loc[members.index, "sub_id"])]
            n.buses.loc[members.index, attrs] = n.buses.loc[[target] * len(members), attrs].to_numpy()
            region = [a for a in attrs if a not in ("x", "y")]
            n.buses.loc[offshore, region] = n.buses.loc[[target] * len(offshore), region].to_numpy()
            merged.extend(members.index)
            islands += 1

    if islands:
        share = (
            n.buses.loc[merged, "load_weight"].sum() / n.buses.load_weight.sum() if "load_weight" in n.buses else np.nan
        )
        logger.info(
            f"Merged {islands} AC island(s) left by the footprint filter ({len(merged)} buses, "
            f"{share:.2%} of load weight) into their nearest main-network substation.",
        )
    return n


def assign_poi_from_file(n: pypsa.Network, fn_poi: str) -> pypsa.Network:
    """Mark the offshore points of interconnection listed in ``fn_poi``.

    The Breakthrough path finds its POIs by looking for onshore buses wired to
    BE's own offshore substations, which a grid rebuilt from HIFLD does not have.
    ``build_hifld_grid`` takes the same BE sites (offshore-line landfalls plus
    :data:`TEXAS_POI_SUB_IDS`) and matches them to the nearest HIFLD bus.
    """
    poi = pd.read_csv(fn_poi)
    poi = poi[poi.bus_id.isin(n.buses.index.astype(int))]
    n.buses["poi_bus"] = False
    n.buses["poi_sub"] = False
    n.buses.loc[n.buses.index.astype(int).isin(poi.bus_id), "poi_bus"] = True
    n.buses.loc[n.buses.sub_id.astype(int).isin(poi.sub_id), "poi_sub"] = True
    logger.info(
        "Marked %s bus(es) at %s substation(s) as offshore points of interconnection.",
        int(n.buses.poi_bus.sum()),
        int(n.buses.poi_sub.sum()),
    )
    return n


def match_missing_buses(buses_to_match_to, missing_buses):
    """Match buses missing region assignment to their nearest bus."""
    missing_buses = missing_buses.copy()
    missing_buses["bus_assignment"] = None

    buses_to_match_to["geometry"] = gpd.points_from_xy(
        buses_to_match_to["x"],
        buses_to_match_to["y"],
    )

    # from: https://stackoverflow.com/questions/58893719/find-nearest-point-in-other-dataframe-with-a-lot-of-data
    # Create a BallTree
    tree = BallTree(buses_to_match_to[["x", "y"]].values, leaf_size=2)
    # Query the BallTree on each feature from 'appart' to find the distance
    # to the nearest 'pharma' and its id
    missing_buses["distance_nearest"], missing_buses["id_nearest"] = tree.query(
        missing_buses[["x", "y"]].values,  # The input array for the query
        k=1,  # The number of nearest neighbors
    )
    missing_buses["bus_assignment"] = buses_to_match_to.index.to_numpy()[missing_buses.id_nearest]
    missing_buses = missing_buses.drop(columns=["id_nearest"])
    return missing_buses


def remove_breakthrough_offshore(n: pypsa.Network) -> pypsa.Network:
    """
    Remove Offshore buses, Branches, Transformers, and Generators from the
    original BE network.
    """
    # rm any lines/buses associated with offshore substation buses
    n.remove(
        "Line",
        n.lines.loc[n.lines.bus0.isin(n.buses.loc[n.buses.substation_off].index)].index,
    )
    n.remove("Bus", n.buses.loc[n.buses.substation_off].index)
    return n


def assign_missing_state_regions(gdf_bus: gpd.GeoDataFrame):
    """
    Assign buses missing state and countries to their nearest neighbor bus
    value.
    """
    buses = gdf_bus.copy()
    buses = buses.reset_index().rename(columns={"bus_id": "Bus", "lon": "x", "lat": "y"}).set_index("Bus")

    missing = buses.loc[buses.full_state.isna()]
    if missing.empty:
        return gdf_bus
    buses = buses.loc[~buses.full_state.isna()]
    buses = buses.loc[~buses.full_state.isin(["Offshore"])]
    missing = match_missing_buses(buses, missing)

    # check if error western / texas. can make this a function
    missing = missing.reset_index().drop_duplicates("Bus").set_index("Bus")
    buses = buses.reset_index().drop_duplicates("Bus").set_index("Bus")

    missing.full_state = buses.loc[missing.bus_assignment.values].full_state.values

    buses = buses.reset_index().rename(columns={"Bus": "bus_id", "x": "lon", "y": "lat"}).set_index("bus_id")
    missing = missing.reset_index().rename(columns={"Bus": "bus_id", "x": "lon", "y": "lat"}).set_index("bus_id")

    # reassigning values to original dataframe
    gdf_bus.loc[missing.index, "full_state"] = missing.full_state
    return gdf_bus


def national_reeds_state(gdf_bus: gpd.GeoDataFrame, fn_reeds_memberships: str) -> pd.Series:
    """
    State code of every bus of the national bus set (unique ``bus_id`` index).

    A bus in a ReEDS zone takes the zone's state, made uniform per county as
    ``assign_reeds_memberships`` later does. The ReEDS shapes cover only the
    modelled interconnect, so every other bus, and the few in shape gaps, take
    the state of their geographic ``full_state`` (national shapes).
    """
    states = pd.read_csv(fn_reeds_memberships, index_col=0).st
    reeds_state = gdf_bus.reeds_zone.map(states)
    reeds_state = reeds_state.groupby(gdf_bus.county).transform(
        lambda x: x.mode().iat[0] if x.notna().any() else np.nan,
    )
    return reeds_state.fillna(gdf_bus.full_state.map(STATE_2_CODE))


def state_load_allocation_factors(
    gdf_bus: gpd.GeoDataFrame,
    fn_reeds_memberships: str,
    network_state: pd.Series | None = None,
) -> pd.Series:
    """
    Share of its state's ``load_weight`` that each bus carries, on the national bus set.

    The state is the key ``build_demand`` disaggregates state demand by.
    ``network_state`` is that key as the network ends up with it
    (``n.buses.reeds_state``, by bus name): a bus in it counts for exactly that
    state, so a state inside the network sums to 1 even where
    ``assign_missing_regions`` gave a bus its neighbour's zone. Every other bus
    takes its ReEDS state, or failing that its geographic ``full_state``. Each
    bus counts once, even where overlapping shapes duplicated its row.

    Returned on the index of ``gdf_bus``.
    """
    unique = gdf_bus[~gdf_bus.index.duplicated()]
    key = national_reeds_state(unique, fn_reeds_memberships).fillna(unique.full_state)
    if network_state is not None:
        network_state = network_state.dropna()
        in_network = pd.Series(unique.index.astype(str), index=unique.index).map(network_state)
        key = in_network.fillna(key)
    totals = unique.load_weight.groupby(key).sum()
    laf = unique.load_weight / key.map(totals)
    return laf.reindex(gdf_bus.index)


def ba_load_allocation_factors(
    gdf_bus: gpd.GeoDataFrame,
    network_ba: pd.Series | None = None,
) -> pd.Series:
    """
    Share of its balancing area's ``load_weight`` that each bus of ``gdf_bus`` carries.

    The balancing area is the key ``build_demand`` disaggregates EIA demand by:
    the EIA-930 code, with the sub-areas of an ISO collapsed
    (``_helpers.collapse_eia_balancing_areas``). ``network_ba`` is the area as
    the network ends up with it (``n.buses.balancing_area``, by bus name), which
    wins for the buses it holds, as in :func:`state_load_allocation_factors`.
    The totals are over all of ``gdf_bus``; :func:`filter_to_model_topology`
    passes the buses of the interconnect before the footprint is cut out.
    A bus without a balancing area gets 0. Each bus counts once.

    Returned on the index of ``gdf_bus``.
    """
    unique = gdf_bus[~gdf_bus.index.duplicated()]
    key = unique.balancing_area.astype(object)
    if network_ba is not None:
        in_network = pd.Series(unique.index.astype(str), index=unique.index).map(network_ba.dropna())
        key = in_network.astype(object).fillna(key)
    key = collapse_eia_balancing_areas(key.fillna("").astype(str).str.strip())
    key = key.where(key != "")
    totals = unique.load_weight.groupby(key).sum()
    laf = (unique.load_weight / key.map(totals)).fillna(0.0)
    return laf.reindex(gdf_bus.index)


def filter_to_model_topology(
    n: pypsa.Network,
    model_topology: dict | None,
    is_hifld: bool = False,
) -> pypsa.Network:
    """
    Cut the network to ``model_topology: include`` and set the balancing-area shares ``LAF_ba``.

    EIA-930 demand is reported per balancing area, so an area the footprint
    cuts (PACW, WALC in a California run) must bring in only its share inside.
    ``LAF_ba`` is a bus's share of its area's ``load_weight`` over the buses of
    the interconnect before the cut, so a run of a whole interconnect has every
    area at exactly one. Buses of other interconnects that lie inside an area's
    polygon are not counted: the area's EIA demand is that of this
    interconnect. A bus counts for the area it ends up with, which
    ``merge_footprint_islands`` may have changed.
    """
    interconnect_buses = n.buses[["balancing_area", "load_weight"]].copy()
    if model_topology is not None:
        for region_type in model_topology:
            rm_buses = n.buses.loc[~(n.buses[f"{region_type}"].isin(model_topology[region_type]))]
            rm_lines = n.lines.loc[(n.lines.bus0.isin(rm_buses.index)) | (n.lines.bus1.isin(rm_buses.index))]
            rm_transformers = n.transformers.loc[
                (n.transformers.bus0.isin(rm_buses.index)) | (n.transformers.bus1.isin(rm_buses.index))
            ]
            rm_links = n.links.loc[(n.links.bus0.isin(rm_buses.index)) | (n.links.bus1.isin(rm_buses.index))]
            n.remove("Line", rm_lines.index.tolist())
            n.remove("Transformer", rm_transformers.index.tolist())
            n.remove("Link", rm_links.index.tolist())
            n.remove("Bus", rm_buses.index.tolist())
            logger.info(
                f"Filtered network to {model_topology[region_type]}. Removed {len(rm_buses)} buses, {len(n.buses)} remaining.",
            )
            assert len(n.buses) > 0, (
                "No buses remaining in network. Check your model_topology: inclusion:, you may be filtering the wrong zones for the selected interconnect"
            )
        if is_hifld:
            n = merge_footprint_islands(n)

    laf_ba = ba_load_allocation_factors(interconnect_buses, n.buses.balancing_area)
    n.buses["LAF_ba"] = laf_ba.reindex(n.buses.index).fillna(0.0)
    return n


def assign_missing_regions(n: pypsa.Network):
    """Assign buses missing state and countries to their nearest neighbor bus value."""
    # Define the region attributes to check and assign
    region_attrs = ["balancing_area", "state", "country", "reeds_zone", "reeds_ba", "county", "interconnect"]

    # Identify buses with any missing region attributes
    buses = n.buses.copy()
    missing = buses.loc[buses[region_attrs].isna().any(axis=1)]

    if missing.empty:
        return

    # Get reference buses with complete data
    reference_buses = buses.loc[~buses[region_attrs].isna().any(axis=1)]
    reference_buses = reference_buses.loc[~reference_buses.state.isin(["Offshore"])]

    # Match missing buses to their nearest neighbors
    missing = match_missing_buses(reference_buses, missing)

    # Assign region attributes from matched buses — but ONLY the attributes
    # that are actually missing. Overwriting the full attribute set clobbered
    # correctly-resolved values whenever a single shape lookup failed: the
    # Trans Bay Cable's Potrero terminal sits in a reeds_shapes gap, and the
    # whole-row copy moved its (correct) county from San Francisco to San
    # Mateo, stranding SF's only HVDC infeed one county south (11 of 4,248
    # western buses were misassigned this way).
    for attr in region_attrs:
        if attr in n.buses.columns:  # Only assign if column exists
            tgt = missing.index[n.buses.loc[missing.index, attr].isna()]
            if len(tgt):
                n.buses.loc[tgt, attr] = reference_buses.loc[missing.loc[tgt, "bus_assignment"], attr].values


def assign_reeds_memberships(n: pypsa.Network, fn_reeds_memberships: str):
    """Assigns REeDS zone and balancing area memberships to buses."""
    reeds_memberships = pd.read_csv(fn_reeds_memberships, index_col=0)
    n.buses["nerc_reg"] = n.buses.reeds_zone.map(reeds_memberships.nercr)
    n.buses["trans_reg"] = n.buses.reeds_zone.map(reeds_memberships.transreg)
    n.buses["trans_grp"] = n.buses.reeds_zone.map(reeds_memberships.transgrp)
    n.buses["reeds_state"] = n.buses.reeds_zone.map(reeds_memberships.st)

    # Groupby county, and assign the most common reeds_zone, reeds_ba, reeds_state, nerc
    # This is a fix for the few counties that are split between unaligned county GIS and Reeds Zone Shapes.
    n.buses["reeds_zone"] = n.buses.groupby("county")["reeds_zone"].transform(
        lambda x: x.mode()[0],
    )
    n.buses["reeds_ba"] = n.buses.groupby("county")["reeds_ba"].transform(
        lambda x: x.mode()[0],
    )
    n.buses["reeds_state"] = n.buses.groupby("county")["reeds_state"].transform(
        lambda x: x.mode()[0],
    )
    n.buses["nerc_reg"] = n.buses.groupby("county")["nerc_reg"].transform(
        lambda x: x.mode()[0],
    )
    n.buses["trans_reg"] = n.buses.groupby("county")["trans_reg"].transform(
        lambda x: x.mode()[0],
    )
    n.buses["trans_grp"] = n.buses.groupby("county")["trans_grp"].transform(
        lambda x: x.mode()[0],
    )


def modify_breakthrough_substations(buslocs: pd.DataFrame):
    sub_fixes = {
        35017: {"lon": -123.0922, "lat": 48.5372},
        35033: {"lon": -122.78053, "lat": 48.65694},
        37584: {"lon": -117.10501, "lat": 32.54935},
        36116: {"lon": -122.4555, "lat": 37.8780},
        36145: {"lon": -122.3121, "lat": 37.8211},
        39718: {"lon": -106.49655, "lat": 31.76924},
        39731: {"lon": -106.3232, "lat": 31.7093},
        35116: {"lon": -122.462, "lat": 48.982},
        37707: {"lon": -115.4550, "lat": 32.6866},
        35976: {"lon": -120.8735, "lat": 39.4691},
        39211: {"lon": -104.6295, "lat": 39.3372},
        38886: {"lon": -106.5569, "lat": 31.8004},
        39574: {"lon": -115.0836, "lat": 42.8692},
        39547: {"lon": -113.4500, "lat": 42.6942},
        38928: {"lon": -108.0648, "lat": 39.0692},
        39570: {"lon": -114.3526, "lat": 42.6286},
        39571: {"lon": -114.0353, "lat": 42.5435},
        39381: {"lon": -103.2492, "lat": 44.1358},
        35808: {"lon": -121.122, "lat": 45.565},
        35823: {"lon": -120.115, "lat": 44.998},
        35788: {"lon": -116.7949, "lat": 44.9815},
        39556: {"lon": -116.293, "lat": 46.385},
        37855: {"lon": -117.247, "lat": 37.276},
        38930: {"lon": -107.794, "lat": 37.775},
        38942: {"lon": -107.439, "lat": 37.618},
        38959: {"lon": -106.725, "lat": 37.713},
        38983: {"lon": -105.5139, "lat": 39.9123},
    }
    for i in sub_fixes.keys():
        buslocs.loc[buslocs.sub_id == i, "lon"] = sub_fixes[i]["lon"]
        buslocs.loc[buslocs.sub_id == i, "lat"] = sub_fixes[i]["lat"]
    return buslocs


def main(snakemake):
    # create network
    n = pypsa.Network()
    n.name = "PyPSA-USA"

    model_topology = snakemake.params.model_topology
    interconnect = snakemake.wildcards.interconnect
    # 'hifld' reads a grid rebuilt from the real HIFLD transmission layer, which
    # has no offshore substations of its own; 'reeds' and 'tamu' read
    # Breakthrough's synthetic grid, whose offshore substations locate the
    # points of interconnection and are then removed.
    is_hifld = snakemake.params.transmission_network == "hifld"
    # interconnect in raw data given with an uppercase first letter
    if interconnect != "usa":
        interconnect = interconnect[0].upper() + interconnect[1:]

    # assign locations and balancing authorities to buses
    bus2sub = pd.read_csv(snakemake.input.bus2sub).set_index("bus_id")
    sub = pd.read_csv(snakemake.input.sub).set_index("sub_id")
    buslocs = pd.merge(bus2sub, sub, left_on="sub_id", right_index=True)
    buslocs = modify_breakthrough_substations(buslocs)

    # merge bus data with geometry data
    df_bus = pd.read_csv(snakemake.input["buses"], index_col=0)
    df_bus = assign_sub_id(df_bus, buslocs)
    gdf_bus = assign_bus_location(df_bus, buslocs)

    # test dropping duplicate bus ids earlier
    gdf_bus = gdf_bus.reset_index().drop_duplicates(subset="bus_id", keep="first").set_index("bus_id")

    # balancing authority shape
    ba_region_shapes = gpd.read_file(snakemake.input["onshore_shapes"])
    offshore_shapes = gpd.read_file(snakemake.input["offshore_shapes"])
    ba_shape = gpd.GeoDataFrame(
        pd.concat([ba_region_shapes, offshore_shapes], ignore_index=True),
    )
    ba_shape = ba_shape.rename(columns={"name": "balancing_area"})
    # Load country, state, county, and REeDs shapes
    state_shape = gpd.read_file(snakemake.input["state_shapes"])
    state_shape = state_shape.rename(columns={"name": "state"})
    na_shape = load_na_shapes(countries=["US"]).rename(columns={"name": "full_state"})
    reeds_shape = gpd.read_file(snakemake.input["reeds_shapes"]).rename(
        columns={"name": "reeds_zone"},
    )
    county_shape = gpd.read_file(snakemake.input["county_shapes"]).rename(
        columns={"GEOID": "county"},
    )

    # assign ba, state, and country to each bus
    gdf_bus = map_bus_to_region(gdf_bus, na_shape, ["full_state"])  # for laf
    gdf_bus = map_bus_to_region(gdf_bus, ba_shape, ["balancing_area"])
    gdf_bus = map_bus_to_region(gdf_bus, state_shape, ["state"])
    gdf_bus = map_bus_to_region(gdf_bus, state_shape, ["country"])
    gdf_bus = map_bus_to_region(gdf_bus, reeds_shape, ["reeds_zone", "reeds_ba"])
    gdf_bus = map_bus_to_region(gdf_bus, county_shape, ["county"])

    # assign load allocation factors to buses for state level dissagregation
    gdf_bus = assign_missing_state_regions(gdf_bus)

    # canonical per-bus demand-allocation weight; the source is selected by
    # electricity.demand.bus_allocation (population = 2020 census county
    # populations, breakthrough = legacy BE nominal demand Pd)
    if snakemake.params.bus_allocation == "population":
        county_population = load_county_population(
            snakemake.input.county_population,
        )
        gdf_bus["load_weight"] = assign_load_weight(gdf_bus, county_population)
    elif snakemake.params.bus_allocation == "breakthrough":
        gdf_bus["load_weight"] = gdf_bus["Pd"]
    else:
        raise ValueError(
            "electricity.demand.bus_allocation must be 'population' or "
            f"'breakthrough'; received '{snakemake.params.bus_allocation}'.",
        )

    # add buses, transformers, lines and links
    n = add_buses_from_file(
        n,
        gdf_bus,
        interconnect=interconnect,
        offshore_sub_id_min=None if is_hifld else BE_OFFSHORE_SUB_ID_MIN,
    )
    n = add_branches_from_file(n, snakemake.input["lines"])
    n = add_dclines_from_file(n, snakemake.input["links"])

    # identify offshore points of interconnection, and remove unncess components from BE network
    if is_hifld:
        n = assign_poi_from_file(n, snakemake.input["offshore_poi"])
    else:
        n = identify_osw_poi(n)
        if interconnect == "Texas" or interconnect == "usa":
            n = assign_texas_poi(n)
        n = remove_breakthrough_offshore(n)
    assign_missing_regions(n)

    # build offshore network configuration
    offshore_buses = build_offshore_buses(
        offshore_shapes,
        snakemake.params.build_offshore_network["bus_spacing"],
    )
    n = add_offshore_buses(n, offshore_buses)

    # Assign Lines Types and Missing Region Memberships
    add_custom_line_type(n)
    assign_line_types(n, snakemake.config["lines"]["types"])
    length_factor = snakemake.params.length_factor
    assign_line_length(n)
    assign_link_length_and_efficiency(n, length_factor)
    assign_missing_regions(n)
    assign_reeds_memberships(n, snakemake.input.reeds_memberships)

    # the LAF must be calculated on the national bus set to capture splitting
    # of states across interconnects, and over the key build_demand allocates
    # state demand by (the reeds_state just assigned), so that a state's factors
    # in a network sum to its share. Offshore buses, not in the bus file, get NaN.
    laf_state = state_load_allocation_factors(gdf_bus, snakemake.input.reeds_memberships, n.buses.reeds_state)
    laf_state.index = laf_state.index.astype(str)
    n.buses["LAF_state"] = laf_state.reindex(n.buses.index)
    n.buses["rec_trading_zone"] = n.buses.reeds_state.map(REC_TRADING_ZONE_MAPPER).fillna(n.buses.reeds_state)

    if model_topology is not None:
        assert snakemake.params.topological_boundaries != "state", (
            "State level filtering does not support regional filtering. See https://github.com/PyPSA/pypsa-usa/issues/662. "
        )
    n = filter_to_model_topology(n, model_topology, is_hifld)

    col_list = ["poi_bus", "poi_sub", "poi"]
    n.buses = n.buses.drop(columns=[col for col in col_list if col in n.buses])

    if (
        len(
            n.buses.loc[n.buses.balancing_area.isna() | n.buses.state.isna() | n.buses.country.isna()],
        )
        > 0
    ):
        logger.info(
            f"Network is missing BA/State/Country information for {len(n.buses.loc[n.buses.balancing_area.isna() | n.buses.state.isna() | n.buses.country.isna()])} buses.",
        )

    # export bus2sub interconnect data
    bus2sub = n.buses[
        [
            "sub_id",
            "interconnect",
            "balancing_area",
            "x",
            "y",
            "state",
            "country",
            "county",
        ]
    ]

    # pypsa v1 renamed the buses index to 'name'; keep the legacy 'Bus' header
    # so downstream readers of this artifact are unaffected
    bus2sub.to_csv(snakemake.output.bus2sub, index_label="Bus")
    subs = (
        n.buses[["sub_id", "x", "y", "interconnect"]]
        .set_index("sub_id")
        .drop_duplicates()
        .rename(columns={"x": "lon", "y": "lat"})
    )
    subs.to_csv(snakemake.output.sub)

    # Export GIS Mapping Files
    n.buses.to_csv(snakemake.output.bus_gis)
    lines_gis = n.lines.copy()
    lines_gis["bus0"] = lines_gis.bus0.astype(str)
    lines_gis["bus1"] = lines_gis.bus1.astype(str)
    lines_gis["lat1"] = n.buses.loc[lines_gis.bus0].y.values
    lines_gis["lon1"] = n.buses.loc[lines_gis.bus0].x.values
    lines_gis["lat2"] = n.buses.loc[lines_gis.bus1].y.values
    lines_gis["lon2"] = n.buses.loc[lines_gis.bus1].x.values
    lines_gis["WKT_geometry"] = (
        "LINESTRING ("
        + lines_gis.lon1.astype(str).values
        + " "
        + lines_gis.lat1.astype(str).values
        + ", "
        + lines_gis.lon2.astype(str).values
        + " "
        + lines_gis.lat2.astype(str).values
        + ")"
    )
    lines_gis.to_csv(snakemake.output.lines_gis)

    # export network
    log_network_schema(n, stage="exit")
    n.export_to_netcdf(snakemake.output.network)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake("build_base_network", interconnect="texas")
    configure_logging(snakemake)
    main(snakemake)
