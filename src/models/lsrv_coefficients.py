"""
LSRV (Local Stochastic Rough Volatility) model coefficient functions.

Model specification:
  dS_t = (r_t - d_t) S_t dt + S_t L(t, S_t) f(V_t) dB_t
  dB_t = rho dZ_t + sqrt(1-rho^2) dzeta_t

Pathwise coefficients (given frozen V_t, Z_t):
  Sigma_t(s) = s * L(t, s) * f(V_t)
  Gamma_t(s) = rho * Sigma_t(s) = rho * s * L(t, s) * f(V_t)
  Delta2_t(s) = (1-rho^2) * s^2 * L(t, s)^2 * f(V_t)^2
  mu_t(s) = (r_t - d_t) * s

Leverage function for exp_2 and exp_3:
  L(t, s) = exp(a0 + a1*t + a2*log(s/S0) + a3*(log(s/S0))^2)

With derivatives for the stochastic flow variational equations:
  Gamma_t'(s) = d/ds [Gamma_t(s)]
  Gamma_t''(s) = d^2/ds^2 [Gamma_t(s)]

# Custom — Context7 found no library equivalent
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import Callable


@dataclass
class LevModelParams:
    """Parameters for the LSRV model with parametric leverage."""
    H: float      # Hurst parameter
    kappa: float  # mean reversion speed
    theta: float  # long-run variance
    nu: float     # vol-of-vol
    V0: float     # initial variance
    rho: float    # correlation
    S0: float     # initial spot
    r: float      # risk-free rate (constant)
    d: float      # dividend yield (constant)
    # Leverage parameters (exp parametric form)
    a0: float = 0.0
    a1: float = 0.0
    a2: float = 0.0
    a3: float = 0.0

    def __post_init__(self) -> None:
        assert 0.0 < self.H < 0.5, "H must be in (0, 0.5)"
        assert self.kappa > 0 and self.theta > 0 and self.nu > 0
        assert self.V0 > 0 and self.S0 > 0
        assert abs(self.rho) < 1.0


def make_leverage_func(
    S0: float,
    a0: float,
    a1: float,
    a2: float,
    a3: float,
) -> Callable[[float, NDArray[np.float64]], NDArray[np.float64]]:
    """Create parametric leverage L(t, s) = exp(a0 + a1*t + a2*log(s/S0) + a3*(log(s/S0))^2).

    Parameters
    ----------
    S0 : float — initial spot.
    a0, a1, a2, a3 : float — shape parameters.

    Returns
    -------
    L : callable(t, s) -> NDArray
    """
    log_S0 = np.log(S0)

    def L(t: float, s: NDArray[np.float64]) -> NDArray[np.float64]:
        log_moneyness = np.log(np.maximum(s, 1e-15)) - log_S0
        return np.exp(a0 + a1 * t + a2 * log_moneyness + a3 * log_moneyness ** 2)

    return L


def make_leverage_prime_func(
    S0: float,
    a0: float,
    a1: float,
    a2: float,
    a3: float,
) -> Callable[[float, NDArray[np.float64]], NDArray[np.float64]]:
    """First spatial derivative dL/ds for the leverage function.

    dL/ds = L(t, s) * (a2 + 2*a3*log(s/S0)) / s

    Returns
    -------
    dL_ds : callable(t, s) -> NDArray
    """
    log_S0 = np.log(S0)
    L_func = make_leverage_func(S0, a0, a1, a2, a3)

    def dL_ds(t: float, s: NDArray[np.float64]) -> NDArray[np.float64]:
        s_safe = np.maximum(s, 1e-15)
        log_m = np.log(s_safe) - log_S0
        return L_func(t, s) * (a2 + 2.0 * a3 * log_m) / s_safe

    return dL_ds


def make_leverage_dprime_func(
    S0: float,
    a0: float,
    a1: float,
    a2: float,
    a3: float,
) -> Callable[[float, NDArray[np.float64]], NDArray[np.float64]]:
    """Second spatial derivative d^2L/ds^2.

    d^2L/ds^2 = L(t, s) * [(a2 + 2*a3*log(s/S0))^2 / s^2
                            + (2*a3 - a2 - 2*a3*log(s/S0)) / s^2]

    Returns
    -------
    d2L_ds2 : callable(t, s) -> NDArray
    """
    log_S0 = np.log(S0)
    L_func = make_leverage_func(S0, a0, a1, a2, a3)

    def d2L_ds2(t: float, s: NDArray[np.float64]) -> NDArray[np.float64]:
        s_safe = np.maximum(s, 1e-15)
        log_m = np.log(s_safe) - log_S0
        alpha = a2 + 2.0 * a3 * log_m
        return L_func(t, s) * (alpha ** 2 + 2.0 * a3 - alpha) / s_safe ** 2

    return d2L_ds2


def make_Gamma_func(
    rho: float,
    S0: float,
    a0: float,
    a1: float,
    a2: float,
    a3: float,
) -> Callable[[float, NDArray[np.float64], float], NDArray[np.float64]]:
    """Create Gamma_t(s) = rho * s * L(t, s) * f(V_t) where f(v) = sqrt(v).

    Parameters
    ----------
    rho : float
    S0, a0, a1, a2, a3 : leverage params.

    Returns
    -------
    Gamma : callable(t, s, V) -> NDArray
    """
    L = make_leverage_func(S0, a0, a1, a2, a3)

    def Gamma(t: float, s: NDArray[np.float64], V: float) -> NDArray[np.float64]:
        return rho * s * L(t, s) * np.sqrt(max(V, 0.0))

    return Gamma


def make_Gamma_prime_func(
    rho: float,
    S0: float,
    a0: float,
    a1: float,
    a2: float,
    a3: float,
) -> Callable[[float, NDArray[np.float64], float], NDArray[np.float64]]:
    """Create d/ds [Gamma_t(s)] = rho * [L + s * dL/ds] * f(V_t).

    Returns
    -------
    dGamma_ds : callable(t, s, V) -> NDArray
    """
    L = make_leverage_func(S0, a0, a1, a2, a3)
    dL = make_leverage_prime_func(S0, a0, a1, a2, a3)

    def dGamma_ds(t: float, s: NDArray[np.float64], V: float) -> NDArray[np.float64]:
        return rho * (L(t, s) + s * dL(t, s)) * np.sqrt(max(V, 0.0))

    return dGamma_ds


def make_Gamma_dprime_func(
    rho: float,
    S0: float,
    a0: float,
    a1: float,
    a2: float,
    a3: float,
) -> Callable[[float, NDArray[np.float64], float], NDArray[np.float64]]:
    """Create d^2/ds^2 [Gamma_t(s)] = rho * [2*dL/ds + s*d^2L/ds^2] * f(V_t).

    Returns
    -------
    d2Gamma_ds2 : callable(t, s, V) -> NDArray
    """
    dL = make_leverage_prime_func(S0, a0, a1, a2, a3)
    d2L = make_leverage_dprime_func(S0, a0, a1, a2, a3)

    def d2Gamma_ds2(t: float, s: NDArray[np.float64], V: float) -> NDArray[np.float64]:
        return rho * (2.0 * dL(t, s) + s * d2L(t, s)) * np.sqrt(max(V, 0.0))

    return d2Gamma_ds2


def f_sqrt(V: float) -> float:
    """Volatility loading f(v) = sqrt(v)."""
    return float(np.sqrt(max(V, 0.0)))
