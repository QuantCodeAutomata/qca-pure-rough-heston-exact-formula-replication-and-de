"""
Inversion of the stochastic flow Phi_t.

For general LSRV: Phi_t is strictly increasing in x (J_t > 0).
Given a target value K (strike), solve Phi_t(x) = K for x using
monotone interpolation and root finding.

For pure rough Heston: Phi_t(x) = x * M_t, so x_K = K / M_t.

# Using scipy.interpolate for monotone interpolation — Context7 confirmed.
# Using scipy.optimize.brentq for root finding — Context7 confirmed.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import interpolate, optimize


def invert_phi_pure_rh(
    K: NDArray[np.float64],
    M_t: float,
) -> NDArray[np.float64]:
    """Invert Phi_t for pure rough Heston: x_K = K / M_t.

    Parameters
    ----------
    K : NDArray of shape (NK,)
        Strike/spot values.
    M_t : float
        Pathwise M_t > 0.

    Returns
    -------
    x_K : NDArray of shape (NK,) — inverse map values.
    """
    assert M_t > 0, "M_t must be positive"
    return K / M_t


def invert_phi_general(
    K: float,
    Phi_at_time: NDArray[np.float64],
    x_grid: NDArray[np.float64],
    bracket_margin: float = 0.1,
) -> float:
    """Invert Phi_t numerically for a general monotone flow.

    Uses monotone interpolation (pchip) to find x such that Phi_t(x) = K.

    Parameters
    ----------
    K : float — target value.
    Phi_at_time : NDArray of shape (Nx,) — Phi_t evaluated on x_grid.
    x_grid : NDArray of shape (Nx,)
    bracket_margin : float — extension factor for root bracket.

    Returns
    -------
    float — x_K such that Phi_t(x_K) ≈ K.
    """
    # Check bounds
    if K <= Phi_at_time[0] or K >= Phi_at_time[-1]:
        return float("nan")

    # Pchip interpolant (monotone, C1)
    interp = interpolate.PchipInterpolator(Phi_at_time, x_grid, extrapolate=False)
    x_K = interp(K)
    if np.isnan(x_K):
        return float("nan")
    return float(x_K)


def invert_phi_batch(
    K_array: NDArray[np.float64],
    Phi_at_time: NDArray[np.float64],
    x_grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Batch inversion of Phi_t for an array of strikes.

    Parameters
    ----------
    K_array : NDArray of shape (NK,)
    Phi_at_time : NDArray of shape (Nx,)
    x_grid : NDArray of shape (Nx,)

    Returns
    -------
    NDArray of shape (NK,) — x_K values, nan where out-of-range.
    """
    # Monotone interpolation: x as function of Phi
    in_range = (K_array >= Phi_at_time[0]) & (K_array <= Phi_at_time[-1])
    x_K = np.full_like(K_array, np.nan)
    if np.any(in_range):
        interp = interpolate.PchipInterpolator(Phi_at_time, x_grid, extrapolate=False)
        x_K[in_range] = interp(K_array[in_range])
    return x_K


def recover_p_from_q_general(
    K_array: NDArray[np.float64],
    q_at_time: NDArray[np.float64],
    J_at_time: NDArray[np.float64],
    Phi_at_time: NDArray[np.float64],
    x_grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Recover p_t(K) from q_t via inverse coordinate in general LSRV.

    p_t(K) = q_t(x_K) / J_t(x_K) where x_K = Phi_t^{-1}(K).

    Parameters
    ----------
    K_array : NDArray of shape (NK,)
    q_at_time : NDArray of shape (Nx,) — q_t on x_grid.
    J_at_time : NDArray of shape (Nx,) — J_t on x_grid.
    Phi_at_time : NDArray of shape (Nx,) — Phi_t on x_grid.
    x_grid : NDArray of shape (Nx,)

    Returns
    -------
    p_K : NDArray of shape (NK,) — recovered p_t(K), nan where invalid.
    """
    x_K = invert_phi_batch(K_array, Phi_at_time, x_grid)
    p_K = np.full_like(K_array, np.nan)
    valid = ~np.isnan(x_K)

    if np.any(valid):
        q_interp = interpolate.PchipInterpolator(x_grid, q_at_time, extrapolate=False)
        J_interp = interpolate.PchipInterpolator(x_grid, J_at_time, extrapolate=False)
        q_vals = q_interp(x_K[valid])
        J_vals = J_interp(x_K[valid])
        p_K[valid] = np.where(J_vals > 1e-15, q_vals / J_vals, np.nan)

    return p_K
