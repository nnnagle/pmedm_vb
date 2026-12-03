"""A generalized variance function (``PLAN_latent_step6.md`` version 10,
§18): ``f(Y) = aY + bY²`` (relative variance ``a/Y + b``), ``a, b ≥ 0``,
fitted by nonnegative least squares of ``v̂/Ŷ`` on ``(1, Ŷ)`` over a
series' nonzero estimates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

MIN_POINTS = 3


@dataclass(frozen=True)
class VarianceFunction:
    a: float
    b: float
    n: int                         # the nonzero estimates fitted
    spread: float                  # median |log(v̂ / f(Ŷ))| over them

    def __call__(self, Y: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y, float)
        return self.a * Y + self.b * Y * Y


def fit_variance_function(Y: np.ndarray, v: np.ndarray) -> VarianceFunction | None:
    """``f`` over the pairs with ``Ŷ > 0`` and ``v̂ > 0``; ``None`` with fewer
    than :data:`MIN_POINTS` or where ``f`` vanishes on them."""
    Y, v = np.asarray(Y, float).ravel(), np.asarray(v, float).ravel()
    ok = (Y > 0) & (v > 0) & np.isfinite(Y) & np.isfinite(v)
    if ok.sum() < MIN_POINTS:
        return None
    Yo, vo = Y[ok], v[ok]
    coef, _ = nnls(np.column_stack([np.ones(Yo.size), Yo]), vo / Yo)
    out = VarianceFunction(float(coef[0]), float(coef[1]), int(ok.sum()), np.nan)
    fitted = out(Yo)
    if np.any(fitted <= 0):
        return None
    return VarianceFunction(out.a, out.b, out.n, float(np.median(np.abs(np.log(vo / fitted)))))


__all__ = ["VarianceFunction", "fit_variance_function"]
