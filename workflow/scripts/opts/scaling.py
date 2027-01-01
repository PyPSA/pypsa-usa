"""Locate large finite bounds before the solver discards model names."""

import logging

import linopy
import numpy as np

logger = logging.getLogger(__name__)


def log_large_bounds(model: linopy.Model, threshold: float) -> None:
    """Report one extreme per side and group, without assembling the sparse matrix."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The bound reporting threshold must be positive and finite.")

    def report(group, side, values, labels, container):
        data = values.values
        magnitude = np.abs(data)
        active = (labels.values != -1) & np.isfinite(magnitude) & (magnitude >= threshold)
        count = np.count_nonzero(active)
        if not count:
            return
        magnitude = np.asarray(magnitude)
        magnitude[~active] = 0
        index = np.argmax(magnitude)
        label = int(labels.values.flat[index])
        _, coords = container.get_label_position(label)
        logger.info(
            "Large bound %s %s: %d at or above %g in magnitude; largest %g at %s",
            group,
            side,
            count,
            threshold,
            data.flat[index],
            coords,
        )

    for name, variable in model.variables.items():
        report(name, "lower", variable.lower, variable.labels, model.variables)
        report(name, "upper", variable.upper, variable.labels, model.variables)
    for name, constraint in model.constraints.items():
        report(name, "rhs", constraint.rhs, constraint.labels, model.constraints)
