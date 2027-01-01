from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def aggregate_models(weights, sample_weights: Sequence[float] | None = None):
    values = np.asarray(list(weights), dtype=float)
    if values.size == 0:
        return np.array([])

    if sample_weights is None:
        return np.mean(values, axis=0)

    weight_values = np.asarray(list(sample_weights), dtype=float)
    if weight_values.size == 0 or np.isclose(weight_values.sum(), 0.0):
        return np.mean(values, axis=0)

    return np.average(values, axis=0, weights=weight_values)

