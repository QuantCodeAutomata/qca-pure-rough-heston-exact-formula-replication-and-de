"""
Pure rough Heston stochastic flow: explicit formulas.

In the pure rough Heston specialization (L(t,s)=1, f(v)=sqrt(v)):
  Gamma_t(s) = rho * s * sqrt(V_t)

The stochastic flow satisfies:
  Phi_t(x) = x * M_t
  J_t(x)   = M_t                 (Jacobian, constant in x)
  H_t(x)   = 0                   (second derivative)

where:
  M_t = exp(rho * I_t - 0.5 * rho^2 * scriptV_t)
  I_t = integral_0^t sqrt(V_u) dZ_u
  scriptV_t = integral_0^t V_u du
  A_t = (1 - rho^2) * scriptV_t
  R_t = integral_0^t (r_u - d_u) du

# Custom — Context7 found no library equivalent (paper pure rough Heston flow)
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_M_t(
    rho: float,
    I_t: NDArray[np.float64],
    scriptV_t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute pathwise multiplicative factor M_t = exp(rho*I_t - 0.5*rho^2*scriptV_t).

    Parameters
    ----------
    rho : float
        Correlation coefficient in (-1, 1).
    I_t : NDArray of shape (N, n_steps+1)
        Stochastic integral I_t = integral_0^t sqrt(V_u) dZ_u.
    scriptV_t : NDArray of shape (N, n_steps+1)
        Riemann integral scriptV_t = integral_0^t V_u du.

    Returns
    -------
    NDArray of shape (N, n_steps+1) — M_t values, M_0 = 1.
    """
    assert abs(rho) < 1.0, "rho must satisfy |rho| < 1"
    log_M_t = rho * I_t - 0.5 * rho ** 2 * scriptV_t
    return np.exp(log_M_t)


def compute_log_M_t(
    rho: float,
    I_t: NDArray[np.float64],
    scriptV_t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute log M_t = rho*I_t - 0.5*rho^2*scriptV_t (numerically stable).

    Parameters
    ----------
    rho : float
        Correlation.
    I_t : NDArray of shape (N, n_steps+1)
    scriptV_t : NDArray of shape (N, n_steps+1)

    Returns
    -------
    NDArray of shape (N, n_steps+1).
    """
    return rho * I_t - 0.5 * rho ** 2 * scriptV_t


def stochastic_flow_phi(
    x: NDArray[np.float64],
    M_t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate Phi_t(x) = x * M_t for pure rough Heston.

    Parameters
    ----------
    x : NDArray of shape (Nx,)
        Spatial points in x-domain (x > 0).
    M_t : NDArray of shape (N, n_steps+1)
        Pathwise M_t values.

    Returns
    -------
    NDArray of shape (N, n_steps+1, Nx) — Phi_t^i(x_j) for all paths and times.
    """
    # x: (Nx,), M_t: (N, T)
    # output: (N, T, Nx)
    return M_t[:, :, np.newaxis] * x[np.newaxis, np.newaxis, :]


def stochastic_flow_jacobian(
    M_t: NDArray[np.float64],
    Nx: int,
) -> NDArray[np.float64]:
    """Evaluate J_t(x) = M_t for pure rough Heston (constant in x).

    Parameters
    ----------
    M_t : NDArray of shape (N, n_steps+1)
        Pathwise M_t values.
    Nx : int
        Number of x-grid points (broadcasts over x).

    Returns
    -------
    NDArray of shape (N, n_steps+1, Nx) — J_t value (same for all x).
    """
    return np.repeat(M_t[:, :, np.newaxis], Nx, axis=2)


def stochastic_flow_H(
    M_t: NDArray[np.float64],
    Nx: int,
) -> NDArray[np.float64]:
    """Evaluate H_t(x) = 0 for pure rough Heston.

    Parameters
    ----------
    M_t : NDArray of shape (N, n_steps+1)
    Nx : int

    Returns
    -------
    NDArray of shape (N, n_steps+1, Nx) — identically zero.
    """
    return np.zeros((*M_t.shape, Nx))


def compute_transformed_coefficients_pure_rh(
    rho: float,
    x_grid: NDArray[np.float64],
    V_t: NDArray[np.float64],
    r_minus_d: float | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute transformed PDE coefficients for pure rough Heston.

    After the stochastic-flow transformation:
      tilde_Delta_t^2(x) = (1 - rho^2) * x^2 * V_t
      mu_bar_t(x) = (r_t - d_t) * x

    Parameters
    ----------
    rho : float
        Correlation.
    x_grid : NDArray of shape (Nx,)
        Spatial x-grid.
    V_t : NDArray of shape (N, n_steps+1)
        Variance paths.
    r_minus_d : float or NDArray of shape (n_steps+1,)
        r_t - d_t at each time.

    Returns
    -------
    tilde_Delta2 : NDArray of shape (N, n_steps+1, Nx)
        Diffusion coefficient: (1-rho^2) * x^2 * V_t.
    mu_bar : NDArray of shape (n_steps+1, Nx) or (Nx,)
        Drift coefficient: (r_t - d_t) * x.
    """
    # tilde_Delta2[i, t, x] = (1-rho^2) * x^2 * V_t[i, t]
    tilde_Delta2 = (1.0 - rho ** 2) * (x_grid ** 2)[np.newaxis, np.newaxis, :] * V_t[:, :, np.newaxis]

    # mu_bar[t, x] = (r_t - d_t) * x
    if np.isscalar(r_minus_d):
        mu_bar = r_minus_d * x_grid  # shape (Nx,)
    else:
        mu_bar = np.outer(r_minus_d, x_grid)  # (n_steps+1, Nx)

    return tilde_Delta2, mu_bar


def compute_R_t(
    r_minus_d: float | NDArray[np.float64],
    dt: float,
    n_steps: int,
) -> NDArray[np.float64]:
    """Compute deterministic integral R_t = integral_0^t (r_u - d_u) du.

    Parameters
    ----------
    r_minus_d : float or NDArray of shape (n_steps+1,)
        r_t - d_t at each time point.
    dt : float
        Time step size.
    n_steps : int
        Number of time steps.

    Returns
    -------
    NDArray of shape (n_steps+1,) — R_t at t=0, t_1, ..., T.
    """
    if np.isscalar(r_minus_d):
        # Constant: R_t = (r-d) * t
        t_grid = np.arange(n_steps + 1) * dt
        return r_minus_d * t_grid
    else:
        R = np.zeros(n_steps + 1)
        for k in range(1, n_steps + 1):
            R[k] = R[k - 1] + 0.5 * dt * (r_minus_d[k - 1] + r_minus_d[k])
        return R


def compute_A_t(
    rho: float,
    scriptV_t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute A_t = (1 - rho^2) * scriptV_t.

    Parameters
    ----------
    rho : float
        Correlation.
    scriptV_t : NDArray of shape (N, n_steps+1)

    Returns
    -------
    NDArray of shape (N, n_steps+1).
    """
    return (1.0 - rho ** 2) * scriptV_t
