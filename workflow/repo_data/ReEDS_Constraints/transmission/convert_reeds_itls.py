"""
Convert the ReEDS interface transfer limits (ITLs) to the tables PyPSA-USA ships.

ReEDS stores every initial AC ITL once in ``inputs/transmission/itl_NARIS.csv``,
keyed by the md5 hash of the sorted county FIPS codes of the two zones of an
interface. A zone set (``inputs/zones/<set>``) lists its interfaces and the hash
of each of its zones. This script resolves the hashes for the zone sets
PyPSA-USA uses and writes one table per level next to itself::

    python convert_reeds_itls.py /path/to/ReEDS

It mirrors ``reeds.inputs.get_interface_data`` (``get_itls``), without importing
ReEDS. See ``README.md`` in this folder for the ReEDS release the shipped
tables come from.
"""

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

#: Delimiter of the two zones in a ReEDS interface name (``itl_config.yaml: idelim``).
REEDS_DELIM = "~~"
#: Delimiter of the two zones in a PyPSA-USA interface name.
DELIM = "||"

#: Output table -> (ReEDS zone set, level, name of the interface column, names of the zone columns).
TABLES = {
    "itl_NARIS_ba.csv": ("z134", "r", "interface", ("r", "rr")),
    "itl_NARIS_county.csv": ("z3109", "r", "Interface", ("r", "rr")),
    "itl_NARIS_state.csv": ("z48", "r", "interface", ("r", "rr")),
    "itl_NARIS_transgrp.csv": ("z134", "transgrp", "interface", ("transgrp", "transgrpp")),
}


def hash_counties(fips) -> str:
    """Return the md5 hash of the sorted, comma-separated 5-digit county FIPS codes of a zone."""
    return hashlib.md5(",".join(sorted(fips)).encode()).hexdigest()


def zone_hashes(zone_dir: Path, level: str) -> pd.Series:
    """
    Return the hash of every zone of a zone set, indexed by zone name.

    Model zones (``level == "r"``) are read from ``zonehash.csv``. Groups of
    zones (``transgrp``) are hashed from the counties of their member zones.
    """
    if level == "r":
        return pd.read_csv(zone_dir / "zonehash.csv", index_col="r")["md5"]
    hierarchy = pd.read_csv(zone_dir / "hierarchy.csv", index_col="r")
    county2zone = pd.read_csv(zone_dir / "county2zone.csv", dtype=str).set_index("FIPS")["r"]
    group = county2zone.map(hierarchy[level]).rename(level)
    if group.isna().any():
        raise ValueError(f"Zones of county2zone.csv and hierarchy.csv do not match in {zone_dir}")
    return group.reset_index().groupby(level)["FIPS"].agg(hash_counties)


def read_itls(reeds: Path, zone_set: str, level: str) -> pd.DataFrame:
    """Return the forward and reverse ITL [MW] of every interface of a zone set at ``level``."""
    zone_dir = reeds / "inputs" / "zones" / zone_set
    itls = pd.read_csv(reeds / "inputs" / "transmission" / "itl_NARIS.csv")
    if itls.duplicated(["md5_from", "md5_to"]).any():
        raise ValueError("Duplicate interfaces in itl_NARIS.csv")
    hashes = zone_hashes(zone_dir, level)

    df = pd.read_csv(zone_dir / f"interfaces_{level}.csv")
    zones = df["interface"].str.split(REEDS_DELIM, expand=True)
    df["r"], df["rr"] = zones[0], zones[1]
    df["md5_from"], df["md5_to"] = df["r"].map(hashes), df["rr"].map(hashes)
    df = df.merge(itls, on=["md5_from", "md5_to"], how="left")

    missing = df[df[["MW_forward", "MW_reverse"]].isna().any(axis=1)]
    if not missing.empty:
        raise KeyError(f"{len(missing)} interfaces of {zone_set} ({level}) have no ITL: {list(missing.interface[:10])}")
    return orient(df[["r", "rr", "MW_forward", "MW_reverse"]])


def natural_key(zone: str) -> tuple:
    """Return a sort key that orders ``p9`` before ``p10`` and ignores case."""
    return tuple(int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", zone))


def orient(itls: pd.DataFrame) -> pd.DataFrame:
    """
    Put the lower zone of every interface first and sort the interfaces.

    ReEDS orders the two zones of an interface as text (``p10~~p9``). The
    PyPSA-USA tables name it ``p9||p10``, and the links built from them take
    that name, so the zones are swapped where needed, with their limits.
    """
    flip = itls["r"].map(natural_key) > itls["rr"].map(natural_key)
    out = itls.copy()
    out.loc[flip, ["r", "rr"]] = itls.loc[flip, ["rr", "r"]].values
    out.loc[flip, ["MW_forward", "MW_reverse"]] = itls.loc[flip, ["MW_reverse", "MW_forward"]].values
    order = sorted(out.index, key=lambda i: (natural_key(out.at[i, "r"]), natural_key(out.at[i, "rr"])))
    return out.loc[order].reset_index(drop=True)


def to_table(itls: pd.DataFrame, interface_col: str, zone_cols: tuple[str, str]) -> pd.DataFrame:
    """
    Lay the ITLs out in the PyPSA-USA columns.

    ReEDS publishes one limit per direction, calculated with n-1 contingency
    flows. It goes in ``MW_f0`` / ``MW_r0``, the columns the workflow reads.
    ``MW_f1`` / ``MW_r1`` held a second contingency level in ReEDS-2.0, which
    ReEDS no longer publishes; they are kept, at 0, so the layout is unchanged.
    """
    return pd.DataFrame(
        {
            interface_col: itls["r"] + DELIM + itls["rr"],
            zone_cols[0]: itls["r"],
            zone_cols[1]: itls["rr"],
            "MW_f0": itls["MW_forward"],
            "MW_r0": itls["MW_reverse"],
            "MW_f1": 0.0,
            "MW_r1": 0.0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("reeds", type=Path, help="path to a ReEDS checkout")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent, help="output folder (default: this folder)")
    args = parser.parse_args()

    for filename, (zone_set, level, interface_col, zone_cols) in TABLES.items():
        table = to_table(read_itls(args.reeds, zone_set, level), interface_col, zone_cols)
        table.to_csv(args.out / filename, index=False)
        print(f"{filename}: {len(table)} interfaces from {zone_set} ({level})")
