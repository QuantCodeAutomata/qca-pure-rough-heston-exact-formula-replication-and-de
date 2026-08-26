"""
Closed-form conditional density formulas for pure rough Heston.

Implements the explicit densities from the paper:

Equation (38) — Transformed conditional density q_t(x):
  q_t(x) = [x * sqrt(2*pi*A_t)]^{-1} * exp(-(log(x/S_0) - R_t + 0.5*A_t)^2 / (2*A_t))

This is lognormal: log(x/S_0) ~ N(R_t - 0.5*A_t, A_t) given the common path.

Equation (39) — Original conditional density p_t(s):
  p_t(s) = [s * sqrt(2*pi*A_t)]^{-1} * exp(-(log(s/S_0) - R_t - rho*I_t + 0.5*scriptV_t)^2 / (2*A_t))

Note: the exponent mean is R_t + rho*I_t - 0.5*scriptV_t = R_t - 0.5*A_t + rho*I_t - 0.5*rho^2*scriptV_t.

Inverse coordinate recovery:
  p_t(K) = q_t((Phi_t)^{-1}(K)) / J_t((Phi_t)^{-1}(K))
           = q_t(K / M_t) / M_t

# Custom — Context7 found no library equivalent (paper equations 38-39)
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def q_t_exact(
    x: NDArray[np.float64],
    S0: float,
    A_t: float,
    R_t: float,
    eps: float = 1e-15,
) -> NDArray[np.float64]:
    """Exact transformed conditional density q_t(x) — Equation (38).

    q_t(x) = 1/(x * sqrt(2*pi*A_t)) * exp(-(log(x/S_0) - R_t + 0.5*A_t)^2 / (2*A_t))

    Parameters
    ----------
    x : NDArray of shape (Nx,)
        Spatial points in x-domain (x > 0).
    S0 : float
        Initial spot price.
    A_t : float
        Conditional variance: A_t = (1-rho^2)*scriptV_t > 0.
    R_t : float
        Deterministic integral R_t = integral_0^t (r-d) du.
    eps : float
        Small floor for x to avoid log(0).

    Returns
    -------
    NDArray of shape (Nx,) — exact density values.
    """
    assert A_t > 0, "A_t must be strictly positive (use tau > 0 to avoid singularity)"
    x_safe = np.maximum(x, eps)
    log_xS = np.log(x_safe / S0)
    exponent = -(log_xS - R_t + 0.5 * A_t) ** 2 / (2.0 * A_t)
    return np.exp(exponent) / (x_safe * np.sqrt(2.0 * np.pi * A_t))


def p_t_exact(
    s: NDArray[np.float64],
    S0: float,
    A_t: float,
    R_t: float,
    rho: float,
    I_t: float,
    scriptV_t: float,
    eps: float = 1e-15,
) -> NDArray[np.float64]:
    """Exact original conditional density p_t(s) — Equation (39).

    p_t(s) = 1/(s * sqrt(2*pi*A_t)) * exp(-(log(s/S_0) - R_t - rho*I_t + 0.5*scriptV_t)^2 / (2*A_t))

    where mean of log(s/S_0) = R_t + rho*I_t - 0.5*scriptV_t.

    Parameters
    ----------
    s : NDArray of shape (Ns,)
        Spot/strike values (s > 0).
    S0 : float
        Initial spot price.
    A_t : float
        Conditional variance A_t = (1-rho^2)*scriptV_t.
    R_t : float
        R_t = integral_0^t (r-d) du.
    rho : float
        Correlation.
    I_t : float
        Stochastic integral I_t = integral_0^t sqrt(V_u) dZ_u.
    scriptV_t : float
        scriptV_t = integral_0^t V_u du.
    eps : float
        Small floor for s.

    Returns
    -------
    NDArray of shape (Ns,) — exact original density values.
    """
    assert A_t > 0, "A_t must be strictly positive"
    s_safe = np.maximum(s, eps)
    log_sS = np.log(s_safe / S0)
    mean = R_t + rho * I_t - 0.5 * scriptV_t
    exponent = -(log_sS - mean) ** 2 / (2.0 * A_t)
    return np.exp(exponent) / (s_safe * np.sqrt(2.0 * np.pi * A_t))


def q_t_logspace(
    log_x: NDArray[np.float64],
    log_S0: float,
    A_t: float,
    R_t: float,
) -> NDArray[np.float64]:
    """Evaluate q_t in log-space for numerical stability.

    Returns log(q_t(x)) for x = exp(log_x).

    Parameters
    ----------
    log_x : NDArray
        Log of spatial points.
    log_S0 : float
        log(S_0).
    A_t : float
        A_t > 0.
    R_t : float

    Returns
    -------
    log_q : NDArray — log of density.
    """
    assert A_t > 0
    log_xS = log_x - log_S0
    exponent = -(log_xS - R_t + 0.5 * A_t) ** 2 / (2.0 * A_t)
    log_q = exponent - log_x - 0.5 * np.log(2.0 * np.pi * A_t)
    return log_q


def inverse_coordinate_recovery(
    K: NDArray[np.float64],
    M_t: float,
    S0: float,
    A_t: float,
    R_t: float,
) -> NDArray[np.float64]:
    """Recover p_t(K) from q_t via inverse coordinate: x_K = K/M_t.

    p_t(K) = q_t(x_K) / J_t(x_K) = q_t(K/M_t) / M_t

    Parameters
    ----------
    K : NDArray of shape (NK,)
        Strike/spot values K > 0.
    M_t : float
        Pathwise M_t value.
    S0 : float
        Initial spot.
    A_t : float
        A_t = (1-rho^2)*scriptV_t.
    R_t : float

    Returns
    -------
    NDArray of shape (NK,) — recovered p_t(K) values.
    """
    x_K = K / M_t  # inverse map: Phi_t^{-1}(K) = K / M_t
    q_vals = q_t_exact(x_K, S0, A_t, R_t)
    return q_vals / M_t  # J_t(x_K) = M_t


def p_t_from_q_via_recovery(
    K: NDArray[np.float64],
    M_t: float,
    S0: float,
    A_t: float,
    R_t: float,
) -> NDArray[np.float64]:
    """Alias for inverse_coordinate_recovery."""
    return inverse_coordinate_recovery(K, M_t, S0, A_t, R_t)
