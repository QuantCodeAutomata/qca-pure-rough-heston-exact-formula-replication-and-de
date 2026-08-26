"""
Rao-Blackwellized leverage calibration ratio estimator.

Implements the estimator:
  hat_Theta(t, K) = [sum_{i=1}^N f^2(V_t^i) * p_t^i(K)] / [sum_{i=1}^N p_t^i(K)]

where p_t^i(K) = q_t^i(x_K^i) / J_t^i(x_K^i) is the recovered conditional
density for outer path i at strike K.

For pure rough Heston with f(v) = sqrt(v):
  f^2(V_t^i) = V_t^i

Leverage update:
  hat_L^2(t, K) = sigma_Dup^2(t, K) / hat_Theta(t, K)

# Custom — Context7 found no library equivalent (paper Rao-Blackwell estimator)
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Callable


def compute_rao_blackwell_theta(
    V_t: NDArray[np.float64],
    p_t: NDArray[np.float64],
    density_threshold: float = 1e-12,
) -> NDArray[np.float64]:
    """Compute Rao-Blackwellized estimator hat_Theta at a grid of strikes.

    hat_Theta(t, K) = sum_i [V_t^i * p_t^i(K)] / sum_i [p_t^i(K)]

    Parameters
    ----------
    V_t : NDArray of shape (N,)
        Variance values V_{t}^i for each outer path at time t.
    p_t : NDArray of shape (N, NK)
        Conditional density p_t^i(K_l) for each path i and strike K_l.
    density_threshold : float
        Minimum denominator value; below this, mark result as nan.

    Returns
    -------
    hat_Theta : NDArray of shape (NK,)
        Rao-Blackwellized estimator at each strike.
    """
    # Numerator: sum_i V_t^i * p_t^i(K)
    numerator = np.sum(V_t[:, np.newaxis] * p_t, axis=0)  # (NK,)
    # Denominator: sum_i p_t^i(K)
    denominator = np.sum(p_t, axis=0)  # (NK,)

    # Avoid division by zero
    valid = denominator > density_threshold
    hat_Theta = np.full(denominator.shape, np.nan)
    hat_Theta[valid] = numerator[valid] / denominator[valid]

    return hat_Theta


def compute_rao_blackwell_theta_transformed(
    V_t: NDArray[np.float64],
    q_t: NDArray[np.float64],
    J_t: NDArray[np.float64],
    density_threshold: float = 1e-12,
) -> NDArray[np.float64]:
    """Compute hat_Theta using transformed densities (q/J form).

    Using p_t^i(K) = q_t^i(x_K^i) / J_t^i(x_K^i), the estimator is:
      hat_Theta(K) = sum_i [V_t^i * q_t^i(x_K^i) / J_t^i(x_K^i)]
                   / sum_i [q_t^i(x_K^i) / J_t^i(x_K^i)]

    Parameters
    ----------
    V_t : NDArray(N,) — variance values.
    q_t : NDArray(N, NK) — transformed density q at x_K for each path.
    J_t : NDArray(N, NK) — Jacobian J at x_K for each path.
    density_threshold : float

    Returns
    -------
    hat_Theta : NDArray(NK,)
    """
    valid_J = J_t > 1e-15
    p_t = np.where(valid_J, q_t / J_t, 0.0)  # (N, NK)
    return compute_rao_blackwell_theta(V_t, p_t, density_threshold)


def update_leverage_squared(
    sigma2_dup: NDArray[np.float64],
    hat_Theta: NDArray[np.float64],
    positivity_floor: float = 1e-8,
) -> NDArray[np.float64]:
    """Update leverage squared: hat_L^2(t, K) = sigma_Dup^2(t, K) / hat_Theta(t, K).

    Parameters
    ----------
    sigma2_dup : NDArray of shape (nT, NK) or (NK,) — Dupire local variance.
    hat_Theta : NDArray of same shape — Rao-Blackwellized estimator.
    positivity_floor : float — minimum value for hat_L^2.

    Returns
    -------
    L2_new : NDArray same shape — updated L^2 values.
    """
    valid = ~np.isnan(hat_Theta) & (hat_Theta > 1e-10)
    L2_new = np.full_like(sigma2_dup, np.nan)
    L2_new[valid] = sigma2_dup[valid] / hat_Theta[valid]
    L2_new = np.where(np.isnan(L2_new), np.nan, np.maximum(L2_new, positivity_floor))
    return L2_new


def leverage_recovery_error(
    L2_estimated: NDArray[np.float64],
    L2_true: NDArray[np.float64],
    mask: NDArray[np.bool_] | None = None,
) -> dict[str, float]:
    """Compute leverage recovery errors relative to ground truth.

    Parameters
    ----------
    L2_estimated : NDArray — estimated L^2.
    L2_true : NDArray — true L^2.
    mask : NDArray(bool) — valid region mask (optional).

    Returns
    -------
    dict with 'rmse', 'max_abs', 'rel_rmse'.
    """
    if mask is None:
        valid = ~np.isnan(L2_estimated) & ~np.isnan(L2_true)
    else:
        valid = mask & ~np.isnan(L2_estimated) & ~np.isnan(L2_true)

    if not np.any(valid):
        return {"rmse": float("nan"), "max_abs": float("nan"), "rel_rmse": float("nan")}

    diff = L2_estimated[valid] - L2_true[valid]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_abs = float(np.max(np.abs(diff)))
    rel_rmse = rmse / float(np.sqrt(np.mean(L2_true[valid] ** 2)))

    return {"rmse": rmse, "max_abs": max_abs, "rel_rmse": rel_rmse}


def denominator_positivity_diagnostics(
    p_sums: NDArray[np.float64],
    density_threshold: float = 1e-12,
) -> dict[str, float]:
    """Diagnose denominator positivity for the RB estimator.

    Parameters
    ----------
    p_sums : NDArray(NK,) — sum_i p_t^i(K) at each strike.
    density_threshold : float

    Returns
    -------
    dict with fraction of valid strikes, min sum, max sum.
    """
    valid_frac = float(np.mean(p_sums > density_threshold))
    return {
        "valid_fraction": valid_frac,
        "min_sum": float(np.min(p_sums)),
        "max_sum": float(np.max(p_sums)),
        "median_sum": float(np.median(p_sums)),
    }
