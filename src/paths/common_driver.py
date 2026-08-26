"""
Common Brownian driver simulation for outer common environment.

Simulates the common Z process and provides utilities for pathwise
integrals I_t and scriptV_t used in pure rough Heston and general LSRV.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def simulate_brownian_increments(
    N: int,
    n_steps: int,
    dt: float,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Simulate standard Brownian increments dZ on a uniform grid.

    Parameters
    ----------
    N : int
        Number of outer paths.
    n_steps : int
        Number of time steps.
    dt : float
        Time step size.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    NDArray of shape (N, n_steps) with increments dZ ~ N(0, dt).
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.standard_normal((N, n_steps)) * np.sqrt(dt)


def simulate_independent_brownian(
    N: int,
    n_steps: int,
    dt: float,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Simulate idiosyncratic Brownian increments dzeta independent of Z.

    Parameters
    ----------
    N : int
        Number of paths.
    n_steps : int
        Number of time steps.
    dt : float
        Time step size.
    rng : np.random.Generator, optional
        Random number generator.

    Returns
    -------
    NDArray of shape (N, n_steps) with increments dzeta ~ N(0, dt).
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.standard_normal((N, n_steps)) * np.sqrt(dt)


def simulate_common_brownian(
    N: int,
    n_steps: int,
    dt: float,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Alias for simulate_brownian_increments (common driver dZ).

    Parameters
    ----------
    N : int — number of outer paths.
    n_steps : int — time steps.
    dt : float — step size.
    rng : np.random.Generator

    Returns
    -------
    NDArray of shape (N, n_steps).
    """
    return simulate_brownian_increments(N, n_steps, dt, rng)


def compute_stochastic_integral(
    integrand: NDArray[np.float64],
    dZ: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute pathwise Ito stochastic integral I_t = integral_0^t g_u dZ_u.

    Uses left-point Riemann-Ito approximation.

    Parameters
    ----------
    integrand : NDArray of shape (N, n_steps)
        Values of g_u at each time step (left-point: g_{t_k}).
    dZ : NDArray of shape (N, n_steps)
        Brownian increments dZ.

    Returns
    -------
    NDArray of shape (N, n_steps+1) with cumulative integral including 0 at t=0.
    """
    N, n_steps = dZ.shape
    integral = np.zeros((N, n_steps + 1))
    integral[:, 1:] = np.cumsum(integrand * dZ, axis=1)
    return integral


def compute_riemann_integral(
    integrand: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Compute pathwise Riemann integral scriptV_t = integral_0^t g_u du.

    Uses trapezoidal rule (left-point approximation is also fine).

    Parameters
    ----------
    integrand : NDArray of shape (N, n_steps+1)
        Values of g_u at all time points including t=0.
    dt : float
        Time step size.

    Returns
    -------
    NDArray of shape (N, n_steps+1) with cumulative integral.
    """
    N, n_total = integrand.shape
    integral = np.zeros((N, n_total))
    # Trapezoidal rule
    for k in range(1, n_total):
        integral[:, k] = integral[:, k - 1] + 0.5 * dt * (integrand[:, k - 1] + integrand[:, k])
    return integral
