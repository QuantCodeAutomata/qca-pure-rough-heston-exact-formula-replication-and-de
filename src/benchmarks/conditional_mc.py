"""
Conditional Monte Carlo benchmark for density estimation.

For a frozen common environment (Z^i, V^i), simulate M independent
spot paths using only idiosyncratic Brownian noise zeta, and estimate
the conditional density of S_t via kernel density estimation.

# Using scipy.stats gaussian_kde for KDE — Context7 confirmed.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from typing import Callable


def simulate_inner_spot_paths(
    M: int,
    n_steps: int,
    dt: float,
    S0: float,
    r_minus_d: float | NDArray[np.float64],
    V_path: NDArray[np.float64],
    rho: float,
    dZ_path: NDArray[np.float64],
    leverage_func: Callable[[float, NDArray[np.float64]], NDArray[np.float64]],
    f_func: Callable[[float], float],
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Simulate M independent spot paths conditional on frozen (Z, V).

    The spot dynamics under frozen common environment:
      dS_t = (r_t - d_t) S_t dt + S_t L(t, S_t) f(V_t) [rho dZ_t + sqrt(1-rho^2) dzeta_t]

    Parameters
    ----------
    M : int — inner path count.
    n_steps : int — time steps.
    dt : float — step size.
    S0 : float — initial spot.
    r_minus_d : float or NDArray(n_steps+1,) — r_t - d_t.
    V_path : NDArray(n_steps+1,) — frozen variance path.
    rho : float — correlation.
    dZ_path : NDArray(n_steps,) — frozen common Brownian increments.
    leverage_func : callable(t, s) -> NDArray — L(t, s).
    f_func : callable(V) -> float — f(V) = sqrt(V).
    rng : np.random.Generator

    Returns
    -------
    S_paths : NDArray(M, n_steps+1) — spot paths at all times.
    """
    if rng is None:
        rng = np.random.default_rng()

    if np.isscalar(r_minus_d):
        r_d_arr = np.full(n_steps, r_minus_d)
    else:
        r_d_arr = np.asarray(r_minus_d)[:n_steps]

    # Idiosyncratic Brownian increments
    dzeta = rng.standard_normal((M, n_steps)) * np.sqrt(dt)  # (M, n_steps)

    S = np.zeros((M, n_steps + 1))
    S[:, 0] = S0

    for k in range(n_steps):
        t_k = k * dt
        S_k = S[:, k]  # (M,)
        V_k = V_path[k]
        dz = dZ_path[k]
        dz_eta = dzeta[:, k]

        L_k = leverage_func(t_k, S_k)   # (M,)
        fV_k = f_func(V_k)              # scalar

        # Total Brownian increment for each inner path
        dB_k = rho * dz + np.sqrt(1.0 - rho ** 2) * dz_eta  # (M,)

        # Euler-Maruyama step (log-Euler for stability)
        log_S_k = np.log(np.maximum(S_k, 1e-15))
        diffusion = S_k * L_k * fV_k
        drift = r_d_arr[k] - 0.5 * (L_k * fV_k) ** 2
        log_S_new = log_S_k + drift * dt + L_k * fV_k * dB_k
        S[:, k + 1] = np.exp(log_S_new)

    return S


def estimate_conditional_density_kde(
    S_terminal: NDArray[np.float64],
    eval_points: NDArray[np.float64],
    bandwidth: str = "scott",
) -> NDArray[np.float64]:
    """Estimate conditional density of S_t using Gaussian KDE on log(S).

    Transforms to log-space for KDE, then adjusts for lognormal Jacobian.

    Parameters
    ----------
    S_terminal : NDArray(M,) — terminal spot values from inner paths.
    eval_points : NDArray(NK,) — strike/spot values to evaluate density at.
    bandwidth : str — KDE bandwidth rule ('scott' or 'silverman').

    Returns
    -------
    p_est : NDArray(NK,) — estimated density at eval_points.
    """
    S_pos = S_terminal[S_terminal > 0]
    if len(S_pos) < 5:
        return np.zeros(len(eval_points))

    log_S = np.log(S_pos)
    kde = stats.gaussian_kde(log_S, bw_method=bandwidth)

    # p(s) = kde_log(log(s)) / s
    eval_pos = np.maximum(eval_points, 1e-15)
    p_est = kde(np.log(eval_pos)) / eval_pos
    return p_est


def estimate_conditional_moments(
    S_terminal: NDArray[np.float64],
) -> dict[str, float]:
    """Estimate conditional mean, variance, and standard deviation.

    Parameters
    ----------
    S_terminal : NDArray(M,) — spot values at one time.

    Returns
    -------
    dict with 'mean', 'var', 'std', 'n_paths'.
    """
    return {
        "mean": float(np.mean(S_terminal)),
        "var": float(np.var(S_terminal, ddof=1)),
        "std": float(np.std(S_terminal, ddof=1)),
        "n_paths": len(S_terminal),
    }


def estimate_conditional_call(
    S_terminal: NDArray[np.float64],
    K: float,
) -> tuple[float, float]:
    """Estimate E[(S_T - K)^+] and its standard error.

    Parameters
    ----------
    S_terminal : NDArray(M,)
    K : float — strike.

    Returns
    -------
    (price, se) — estimated call price and standard error.
    """
    payoffs = np.maximum(S_terminal - K, 0.0)
    n = len(payoffs)
    price = float(np.mean(payoffs))
    se = float(np.std(payoffs, ddof=1)) / np.sqrt(n)
    return price, se
