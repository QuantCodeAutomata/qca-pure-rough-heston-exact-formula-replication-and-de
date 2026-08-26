"""
Picard iteration leverage update and convergence diagnostics for exp_3.

The Picard iteration:
  L^{n+1}(t, K) = sqrt(max(sigma_Dup^2(t, K) / hat_Theta^n(t, K), eps))

with convergence check:
  sup_{t,K} |L^{n+1}(t,K) - L^n(t,K)| < tol

# Custom — Context7 found no library equivalent
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import interpolate


def picard_leverage_update(
    L_current: NDArray[np.float64],
    sigma2_dup: NDArray[np.float64],
    hat_Theta: NDArray[np.float64],
    positivity_floor: float = 1e-6,
    smoothing: bool = False,
    K_grid: NDArray[np.float64] | None = None,
    t_grid: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute one Picard update step for the leverage surface.

    hat_L^{n+1}(t, K) = sqrt(max(sigma_Dup^2(t, K) / hat_Theta^n(t, K), floor))

    Where hat_Theta is nan (denominator too small), keep previous value.

    Parameters
    ----------
    L_current : NDArray of shape (nT, NK) — current leverage surface.
    sigma2_dup : NDArray of shape (nT, NK) — target Dupire surface.
    hat_Theta : NDArray of shape (nT, NK) — Rao-Blackwellized estimator.
    positivity_floor : float — minimum L^2 value.
    smoothing : bool — apply bivariate spline smoothing.
    K_grid : NDArray(NK,) — needed if smoothing=True.
    t_grid : NDArray(nT,) — needed if smoothing=True.

    Returns
    -------
    L_new : NDArray of shape (nT, NK)
    """
    valid = ~np.isnan(hat_Theta) & (hat_Theta > 1e-10) & ~np.isnan(sigma2_dup)
    L2_new = np.where(valid, sigma2_dup / hat_Theta, L_current ** 2)
    L2_new = np.maximum(L2_new, positivity_floor)
    L_new = np.sqrt(L2_new)

    if smoothing and K_grid is not None and t_grid is not None:
        # Apply bivariate spline smoothing while preserving positivity
        try:
            spl = interpolate.RectBivariateSpline(
                t_grid, np.log(K_grid), np.log(L_new), kx=3, ky=3, s=len(t_grid) * len(K_grid) * 0.01
            )
            L_smooth = np.exp(spl(t_grid, np.log(K_grid)))
            L_new = np.maximum(L_smooth, positivity_floor)
        except Exception:
            pass  # Keep unsmoothed if spline fails

    return L_new


def convergence_check(
    L_new: NDArray[np.float64],
    L_old: NDArray[np.float64],
    tol: float = 1e-4,
) -> tuple[bool, float]:
    """Check convergence of Picard iteration.

    Parameters
    ----------
    L_new, L_old : NDArray — new and old leverage surfaces.
    tol : float — tolerance.

    Returns
    -------
    (converged, sup_norm_change)
    """
    diff = np.nanmax(np.abs(L_new - L_old))
    return bool(diff < tol), float(diff)


def run_picard_iterations(
    sigma2_dup: NDArray[np.float64],
    K_grid: NDArray[np.float64],
    t_grid: NDArray[np.float64],
    compute_hat_theta_fn: callable,
    L_init: NDArray[np.float64] | None = None,
    max_iter: int = 10,
    tol: float = 1e-4,
    positivity_floor: float = 1e-6,
    verbose: bool = True,
) -> tuple[NDArray[np.float64], list[dict]]:
    """Run Picard iterations to calibrate the leverage surface.

    Parameters
    ----------
    sigma2_dup : NDArray(nT, NK) — target Dupire surface.
    K_grid : NDArray(NK,)
    t_grid : NDArray(nT,)
    compute_hat_theta_fn : callable(L) -> NDArray(nT, NK)
        Function that, given a leverage surface, simulates paths and returns
        the Rao-Blackwellized estimator hat_Theta.
    L_init : NDArray(nT, NK) or None — initial leverage (default: constant 1).
    max_iter : int
    tol : float
    positivity_floor : float
    verbose : bool

    Returns
    -------
    L_final : NDArray(nT, NK) — calibrated leverage surface.
    history : list[dict] — per-iteration diagnostics.
    """
    nT, NK = sigma2_dup.shape
    if L_init is None:
        L_current = np.ones((nT, NK))
    else:
        L_current = L_init.copy()

    history = []

    for n in range(max_iter):
        hat_Theta = compute_hat_theta_fn(L_current)
        L_new = picard_leverage_update(
            L_current, sigma2_dup, hat_Theta, positivity_floor
        )
        converged, delta = convergence_check(L_new, L_current, tol)

        # Compute repricing error (L1 over grid)
        L2_err = float(np.nanmean(np.abs(L_new ** 2 - L_current ** 2)))
        nan_frac = float(np.mean(np.isnan(hat_Theta)))

        record = {
            "iteration": n + 1,
            "sup_norm_delta": delta,
            "mean_L2_change": L2_err,
            "nan_fraction_theta": nan_frac,
            "converged": converged,
        }
        history.append(record)

        if verbose:
            print(f"  Iter {n+1}: sup|ΔL|={delta:.2e}, nan_frac={nan_frac:.2%}")

        L_current = L_new
        if converged:
            if verbose:
                print(f"  Converged at iteration {n+1}.")
            break

    return L_current, history
