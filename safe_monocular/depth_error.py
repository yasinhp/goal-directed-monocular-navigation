# Copyright (c) 2026 the authors (see CITATION.cff). All rights reserved.
# Terms of use: see the "License" section of README.md.
"""How wrong a calibrated monocular depth reading is, as a function of range."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthErrorModel:
    """Fitted residual of calibrated monocular depth on held-out obstacle pixels.

    spread   sigma(z) = sigma0 + kappa * z**2
    bias     beta(z)  = max(0, beta0 + beta1 * z)   (reads farther than truth)

    The default coefficients belong to one depth network, one affine calibration
    and one renderer. Refit them with :meth:`fit` before using another setup.
    """

    sigma0: float = 0.201
    kappa: float = 0.0121
    beta0: float = 0.135
    beta1: float = -0.015

    def sigma(self, z):
        """One standard deviation of the range error (m) at range ``z`` (m)."""
        return self.sigma0 + self.kappa * np.square(np.asarray(z, dtype=np.float64))

    def bias(self, z):
        """Mean range error (m) at range ``z`` (m)."""
        return np.maximum(0.0, self.beta0 + self.beta1 * np.asarray(z, dtype=np.float64))

    @classmethod
    def fit(cls, z_true, z_measured, bins: int = 12, min_count: int = 30) -> "DepthErrorModel":
        """Least-squares fit from paired ranges: bin by true range, then regress."""
        z = np.asarray(z_true, dtype=np.float64).ravel()
        err = np.asarray(z_measured, dtype=np.float64).ravel() - z
        edges = np.linspace(z.min(), z.max(), bins + 1)
        which = np.clip(np.digitize(z, edges) - 1, 0, bins - 1)
        rows = [
            (z[which == b].mean(), err[which == b].std(), err[which == b].mean())
            for b in range(bins)
            if np.count_nonzero(which == b) >= min_count
        ]
        if len(rows) < 2:
            raise ValueError("not enough populated range bins to fit the model")
        centre, spread, mean = np.array(rows).T
        ones = np.ones_like(centre)
        sigma0, kappa = np.linalg.lstsq(np.stack([ones, centre**2], 1), spread, rcond=None)[0]
        beta0, beta1 = np.linalg.lstsq(np.stack([ones, centre], 1), mean, rcond=None)[0]
        return cls(float(sigma0), float(kappa), float(beta0), float(beta1))
