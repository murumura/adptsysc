#!/usr/bin/env python3
"""Independent NumPy models for the Fig. 3(b) WBCIC M:1 and derived 1:M filters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class WbCicParams:
    """Paper/user notation: M is the rate factor, K is even, epsilon=2**(-b)."""

    m: int = 16
    k: int = 4
    b: int = 0

    def __post_init__(self) -> None:
        if self.m < 2 or self.k < 2 or self.k % 2:
            raise ValueError("Require M >= 2 and even K >= 2")

    @property
    def sharpening_k(self) -> int:
        return self.k // 2

    @property
    def tau(self) -> int:
        return self.k * (self.m - 1) // 2 + self.m

    @property
    def epsilon(self) -> float:
        return 2.0 ** (-self.b)

    @property
    def group_delay(self) -> int:
        return 2 * self.tau + self.sharpening_k


def _convolve_power(base: FloatArray, exponent: int) -> FloatArray:
    result = np.ones(1, dtype=np.float64)
    for _ in range(exponent):
        result = np.convolve(result, base)
    return result


def compensated_cic_taps(params: WbCicParams) -> FloatArray:
    """Return h_c[n], the normalized CIC followed by the three-tap compensation polynomial."""

    cic = _convolve_power(np.ones(params.m, dtype=np.float64), params.k)
    cic /= float(params.m**params.k)
    compensation = np.zeros(2 * params.m + 1, dtype=np.float64)
    compensation[0] = compensation[-1] = -params.epsilon / 4.0
    compensation[params.m] = 1.0 + params.epsilon / 2.0
    return np.convolve(cic, compensation)


def sharpened_prototype_taps(params: WbCicParams) -> FloatArray:
    """Return h_p[n] for H_p(z)=2*z^-tau*H_c(z)-H_c(z)^2."""

    h_c = compensated_cic_taps(params)
    h_p = -np.convolve(h_c, h_c)
    h_p[params.tau:params.tau + h_c.size] += 2.0 * h_c
    return h_p


def decimator_taps(params: WbCicParams) -> FloatArray:
    """Causal high-rate FIR used by Fig. 3(b): H_D(z)=-z^(-K/2)H_p(z)."""

    return np.pad(-sharpened_prototype_taps(params), (params.sharpening_k, 0))


def interpolator_taps(params: WbCicParams) -> FloatArray:
    """Derived unity-per-phase interpolator: H_I(z)=-M*H_D(z)=M*z^(-K/2)H_p(z)."""

    return -float(params.m) * decimator_taps(params)


def decimate_m_to_1(input_samples: ArrayLike, params: WbCicParams) -> FloatArray:
    """Causal FIR filtering followed by phase-zero downsampling at n=0,M,2M,..."""

    samples = np.asarray(input_samples, dtype=np.float64)
    filtered = np.convolve(samples, decimator_taps(params))[:samples.size]
    return filtered[::params.m]


def interpolate_1_to_m(input_samples: ArrayLike, params: WbCicParams) -> FloatArray:
    """Zero-stuff by M, filter by H_I, and return exactly M outputs per input sample."""

    samples = np.asarray(input_samples, dtype=np.float64)
    upsampled = np.zeros(samples.size * params.m, dtype=np.float64)
    upsampled[::params.m] = samples
    return np.convolve(upsampled, interpolator_taps(params))[:upsampled.size]


def frequency_response(taps: ArrayLike, nfft: int = 131072) -> tuple[FloatArray, NDArray[np.complex128]]:
    """Return normalized digital frequency in cycles/sample and the complex FIR response."""

    coefficients = np.asarray(taps, dtype=np.float64)
    return np.fft.rfftfreq(nfft), np.fft.rfft(coefficients, n=nfft)
