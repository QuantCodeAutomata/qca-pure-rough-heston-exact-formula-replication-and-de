"""
Rough Heston variance path simulation.

Implements the Euler-Maruyama discretization of the Volterra square-root
process (rough Heston) via the kernel convolution representation:

  V_t = V_0 + (1/Gamma(H+0.5)) * integral_0^t (t-s)^{H-0.5} kappa*(theta-V_s) ds
            + (nu/Gamma(H+0.5)) * integral_0^t (t-s)^{H-0.5} sqrt(V_s) dW_s

where dW_s = dZ_s (common driver for exp_1 and exp_2).

# Custom — Context7 found no library equivalent for rough Heston Volterra simulation
"""
from __future__ import annotations

import numpy as np
from scipy.special import gamma as gamma_func
from numpy.typing import NDArray


def _volterra_kernel_weights(
    H: float,
    n_steps: int,
    dt: float,
) -> NDArray[np.float64]:
    """Compute discretized Volterra kernel weights for the Euler scheme.

    The weight at lag l is:
      w[l] = (l^{H-0.5} * dt^{H-0.5}) / Gamma(H+0.5)   for l >= 1

    Used in left-point Euler discretization of the stochastic Volterra integral.

    Parameters
    ----------
    H : float
        Hurst parameter in (0, 0.5).
    n_steps : int
        Number of time steps.
    dt : float
        Time step size.

    Returns
    -------
    NDArray of shape (n_steps,) with w[0]=0, w[l] for l=1,...,n_steps-1.
    """
    assert 0.0 < H < 0.5, "H must be in (0, 0.5)"
    lags = np.arange(1, n_steps + 1, dtype=np.float64)
    # kernel: (t_l - t_j)^{H-0.5} / Gamma(H+0.5) evaluated at lag l
    w = (lags ** (H - 0.5)) * (dt ** (H - 0.5)) / gamma_func(H + 0.5)
    return w  # shape (n_steps,)


def simulate_rough_heston_variance(
    N: int,
    n_steps: int,
    dt: float,
    H: float,
    kappa: float,
    theta: float,
    nu: float,
    V0: float,
    dZ: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Simulate rough Heston variance paths using Euler convolution scheme.

    Parameters
    ----------
    N : int
        Number of outer paths.
    n_steps : int
        Number of time steps.
    dt : float
        Time step size.
    H : float
        Hurst parameter in (0, 0.5).
    kappa : float
        Mean-reversion speed.
    theta : float
        Long-run variance.
    nu : float
        Volatility-of-volatility.
    V0 : float
        Initial variance, V_0 > 0.
    dZ : NDArray of shape (N, n_steps)
        Common Brownian increments dZ ~ N(0, dt); same as dW for variance.

    Returns
    -------
    NDArray of shape (N, n_steps+1) with V values at t=0, t_1, ..., t_n.
    """
    assert V0 > 0, "V0 must be positive"
    assert kappa > 0 and theta > 0 and nu > 0, "kappa, theta, nu must be positive"
    assert dZ.shape == (N, n_steps), "dZ shape mismatch"

    w = _volterra_kernel_weights(H, n_steps, dt)  # w[l-1] = kernel weight at lag l
    V = np.zeros((N, n_steps + 1))
    V[:, 0] = V0

    for l in range(1, n_steps + 1):
        # Sum over j = 0, ..., l-1 with lag = l - j (ranging from l down to 1)
        # weights w[l-j-1] for lags l, l-1, ..., 1
        lags = np.arange(l, 0, -1)  # [l, l-1, ..., 1]
        kernel_vals = w[lags - 1]   # shape (l,)

        # V[:, 0:l] has shape (N, l), kernel_vals has shape (l,)
        V_prev = V[:, :l]  # (N, l): V at t_0, t_1, ..., t_{l-1}
        sqrt_V_prev = np.sqrt(np.maximum(V_prev, 0.0))

        # Drift convolution: sum_j kernel[l-j] * kappa*(theta - V_j) * dt
        drift_contrib = np.sum(kernel_vals[np.newaxis, :] * kappa * (theta - V_prev) * dt, axis=1)

        # Diffusion convolution: sum_j kernel[l-j] * nu * sqrt(V_j) * dZ_j
        diffusion_contrib = np.sum(kernel_vals[np.newaxis, :] * nu * sqrt_V_prev * dZ[:, :l], axis=1)

        V[:, l] = V0 + drift_contrib + diffusion_contrib

    # Floor at zero (reflection principle approximation)
    V = np.maximum(V, 0.0)
    return V


def compute_pathwise_integrals(
    V: NDArray[np.float64],
    dZ: NDArray[np.float64],
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute pathwise integrals I_t and scriptV_t.

    I_t = integral_0^t sqrt(V_u) dZ_u   (stochastic, left-point Ito)
    scriptV_t = integral_0^t V_u du      (Riemann, trapezoidal)

    Parameters
    ----------
    V : NDArray of shape (N, n_steps+1)
        Variance paths including t=0.
    dZ : NDArray of shape (N, n_steps)
        Common Brownian increments.
    dt : float
        Time step size.

    Returns
    -------
    I_t : NDArray of shape (N, n_steps+1) — stochastic integral, 0 at t=0.
    scriptV_t : NDArray of shape (N, n_steps+1) — Riemann integral, 0 at t=0.
    """
    N, n_total = V.shape
    n_steps = n_total - 1

    # I_t: left-point Ito integral
    sqrt_V = np.sqrt(np.maximum(V[:, :n_steps], 0.0))  # (N, n_steps), left points
    I_t = np.zeros((N, n_total))
    I_t[:, 1:] = np.cumsum(sqrt_V * dZ, axis=1)

    # scriptV_t: trapezoidal Riemann integral
    scriptV_t = np.zeros((N, n_total))
    for k in range(1, n_total):
        scriptV_t[:, k] = scriptV_t[:, k - 1] + 0.5 * dt * (V[:, k - 1] + V[:, k])

    return I_t, scriptV_t
