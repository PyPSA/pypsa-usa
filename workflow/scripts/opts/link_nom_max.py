import logging  # noqa: D100

import numpy as np
import pandas as pd
from opts.land import _model_investment_periods

logger = logging.getLogger(__name__)

#: MW by which fixed capacity may exceed an interface cap before it is reported;
#: a first-order or barrier solve without crossover overshoots by far less
_OVERSHOOT_TOLERANCE = 1.0


def _active_rows(n, rows: pd.Index, period: int | None) -> pd.Index:
    """The rows of ``rows`` that are active in ``period`` (by ``active`` alone without one)."""
    active = n.components["Link"].get_active_assets(investment_period=period)
    active = active.reindex(rows).fillna(False).astype(bool)
    return rows[active.to_numpy()]


def add_interface_nom_max_constraints(n):
    """
    Cap the capacity of a directed AC interface summed over its vintages.

    ``cluster_network.add_itls`` gives every interface a link per direction and
    per planning horizon (``<name>_fwd``, ``<name>_fwd_2040``, ...). A per-row
    ``p_nom_max`` caps each vintage on its own, and under myopic foresight
    ``solve_network.freeze_prior_periods`` fixes the vintages of earlier periods,
    so the row bound alone lets every period build up to the cap again. Here
    ``p_nom_max`` of an interface is read as a *gross* limit on its total capacity,
    the convention ``opts/land.py`` uses for the potential of a generator site.

    A group is the AC links with the same ``bus0`` and ``bus1``. For each group
    with a finite ``p_nom_max`` and each investment period in the model::

        sum_{l extendable, active} p_nom_l
            <= max(cap - sum_{l fixed, active} p_nom_l, sum_{l extendable, active} p_nom_min_l)

    where ``cap`` is the largest ``p_nom_max`` of the group. Every vintage of the
    interface carries the same value, so the largest is that value whichever rows
    are fixed. A group in which any row has an infinite ``p_nom_max`` gets no
    constraint: the interfaces without a cap are left as they were.

    The lower clip keeps a later myopic period feasible when the fixed capacity,
    taken from the ``p_nom_opt`` of an earlier solve, exceeds the cap by solver
    noise; the extendable rows can then not be built beyond their ``p_nom_min``.
    A network without investment periods gets one constraint per group, over the
    rows whose ``active`` flag is set.
    """
    if n.links.empty:
        return

    links = n.links[n.links.carrier == "AC"].rename_axis(index="name")
    if links.empty or not links.p_nom_extendable.any():
        return

    caps = links.groupby(["bus0", "bus1"]).p_nom_max.max()
    caps = caps[np.isfinite(caps)]
    if caps.empty:
        return

    periods = _model_investment_periods(n) or [None]
    p_nom = n.model["Link-p_nom"]
    added = 0
    for (bus0, bus1), cap in caps.items():
        group = links.index[(links.bus0 == bus0) & (links.bus1 == bus1)]
        for period in periods:
            active = _active_rows(n, group, period)
            extendable = active[links.loc[active, "p_nom_extendable"].to_numpy()]
            if extendable.empty:
                continue
            fixed = active.difference(extendable)

            headroom = cap - links.loc[fixed, "p_nom"].sum()
            floor = links.loc[extendable, "p_nom_min"].sum()
            if headroom < floor - _OVERSHOOT_TOLERANCE:
                logger.warning(
                    "Fixed capacity of the interface %s -> %s exceeds its cap of %.1f MW in %s; "
                    "no new capacity is allowed there.",
                    bus0,
                    bus1,
                    cap,
                    period if period is not None else "the model",
                )
            rhs = max(headroom, floor)

            suffix = "" if period is None else f"_{period}"
            n.model.add_constraints(
                p_nom.loc[extendable].sum() <= rhs,
                name=f"interface_nom_max_{bus0}_{bus1}{suffix}",
            )
            added += 1

    if added:
        logger.info(f"Added {added} interface capacity caps over vintages")
