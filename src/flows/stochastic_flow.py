"""
General LSRV stochastic flow: numerical computation.

For a general LSRV model with leverage L(t,s) and volatility loading f(V_t),
the common-environment coupling function is:
  Gamma_t(s) = rho * s * L(t, s) * f(V_t)

The stochastic flow Phi_t(x) satisfies:
  dPhi_t(x) = Gamma_t(Phi_t(x)) dZ_t,  Phi_0(x) = x

Variational equations:
  dJ_t(x) = Gamma_t'(Phi_t(x)) J_t(x) dZ_t,  J_0(x) = 1
  dH_t(x) = [Gamma_t''(Phi_t(x)) J_t(x)^2 + Gamma_t'(Phi_t(x)) H_t(x)] dZ_t,  H_0(x) = 0

Transformed PDE coefficients:
  tilde_Delta2_t(x) = Delta2_t(Phi_t(x)) / J_t(x)^2
  mu_bar_t(x) = mu_t(Phi_t(x)) / J_t(x) - 0.5 * Delta2_t(Phi_t(x)) * H_t(x) / J_t(x)^3

# Custom — Context7 found no library equivalent (paper general LSRV flow)
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Callable


def compute_stochastic_flow_euler(
    x_grid: NDArray[np.float64],
    dZ: NDArray[np.float64],
    V_path: NDArray[np.float64],
    Gamma_func: Callable[[float, NDArray[np.float64], float], NDArray[np.float64]],
    Gamma_prime_func: Callable[[float, NDArray[np.float64], float], NDArray[np.float64]],
    Gamma_dprime_func: Callable[[float, NDArray[np.float64], float], NDArray[np.float64]],
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Euler-Maruyama simulation of stochastic flow and variational equations.

    Solves for a single path (N=1) given frozen common environment (Z, V).

    Parameters
    ----------
    x_grid : NDArray of shape (Nx,)
        Initial spatial grid values.
    dZ : NDArray of shape (n_steps,)
        Common Brownian increments (single path).
    V_path : NDArray of shape (n_steps+1,)
        Variance path (single path, including t=0).
    Gamma_func : callable(t, s_array, V) -> NDArray
        Gamma_t(s) = rho * s * L(t, s) * f(V).
    Gamma_prime_func : callable(t, s_array, V) -> NDArray
        d/ds [Gamma_t(s)].
    Gamma_dprime_func : callable(t, s_array, V) -> NDArray
        d^2/ds^2 [Gamma_t(s)].
    dt : float
        Time step size.

    Returns
    -------
    Phi : NDArray of shape (n_steps+1, Nx)
        Stochastic flow values Phi_t(x) at all times.
    J : NDArray of shape (n_steps+1, Nx)
        Jacobian J_t(x) at all times.
    H : NDArray of shape (n_steps+1, Nx)
        Second variational H_t(x) at all times.
    """
    n_steps = len(dZ)
    Nx = len(x_grid)

    Phi = np.zeros((n_steps + 1, Nx))
    J = np.zeros((n_steps + 1, Nx))
    H = np.zeros((n_steps + 1, Nx))

    Phi[0] = x_grid.copy()
    J[0] = np.ones(Nx)
    H[0] = np.zeros(Nx)

    for k in range(n_steps):
        t_k = k * dt
        V_k = V_path[k]
        dz = dZ[k]

        Phi_k = Phi[k]
        J_k = J[k]
        H_k = H[k]

        Gamma_k = Gamma_func(t_k, Phi_k, V_k)          # (Nx,)
        Gp_k = Gamma_prime_func(t_k, Phi_k, V_k)       # (Nx,)
        Gpp_k = Gamma_dprime_func(t_k, Phi_k, V_k)     # (Nx,)

        # Euler-Maruyama updates
        Phi[k + 1] = Phi_k + Gamma_k * dz
        J[k + 1] = J_k + Gp_k * J_k * dz
        H[k + 1] = H_k + (Gpp_k * J_k ** 2 + Gp_k * H_k) * dz

    # Ensure positivity of Phi and J
    Phi = np.maximum(Phi, 1e-10)
    J = np.maximum(J, 1e-10)

    return Phi, J, H


def compute_transformed_coefficients_general(
    Phi: NDArray[np.float64],
    J: NDArray[np.float64],
    H: NDArray[np.float64],
    V_path: NDArray[np.float64],
    rho: float,
    r_minus_d: float | NDArray[np.float64],
    leverage_func: Callable[[float, NDArray[np.float64]], NDArray[np.float64]],
    f_func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute transformed PDE coefficients for general LSRV.

    tilde_Delta2_t(x) = (1-rho^2) * Phi_t(x)^2 * L(t,Phi_t(x))^2 * f(V_t)^2 / J_t(x)^2
    mu_bar_t(x) = (r_t-d_t)*Phi_t(x)/J_t(x)
                  - 0.5*(1-rho^2)*Phi_t(x)^2*L(t,Phi_t(x))^2*f(V_t)^2 * H_t(x) / J_t(x)^3

    Parameters
    ----------
    Phi : NDArray of shape (n_steps+1, Nx)
    J : NDArray of shape (n_steps+1, Nx)
    H : NDArray of shape (n_steps+1, Nx)
    V_path : NDArray of shape (n_steps+1,)
    rho : float
    r_minus_d : float or NDArray of shape (n_steps+1,)
    leverage_func : callable(t, s_array) -> NDArray
    f_func : callable(V_array) -> NDArray
    dt : float

    Returns
    -------
    tilde_Delta2 : NDArray of shape (n_steps+1, Nx)
    mu_bar : NDArray of shape (n_steps+1, Nx)
    """
    n_total, Nx = Phi.shape
    tilde_Delta2 = np.zeros((n_total, Nx))
    mu_bar = np.zeros((n_total, Nx))

    if np.isscalar(r_minus_d):
        r_d_arr = np.full(n_total, r_minus_d)
    else:
        r_d_arr = np.asarray(r_minus_d)

    for k in range(n_total):
        t_k = k * dt
        L_k = leverage_func(t_k, Phi[k])          # (Nx,)
        fV_k = f_func(V_path[k])                  # scalar
        J2 = J[k] ** 2                             # (Nx,)
        J3 = J[k] ** 3

        Delta2_phi = (1.0 - rho ** 2) * Phi[k] ** 2 * L_k ** 2 * fV_k ** 2

        tilde_Delta2[k] = Delta2_phi / J2
        mu_bar[k] = (r_d_arr[k] * Phi[k] / J[k]
                     - 0.5 * Delta2_phi * H[k] / J3)

    return tilde_Delta2, mu_bar


def compute_transformed_coefficients_at_step(
    x_grid: NDArray[np.float64],
    Phi_k: NDArray[np.float64],
    J_k: NDArray[np.float64],
    H_k: NDArray[np.float64],
    V_k: float,
    r_minus_d: float,
    rho: float,
    leverage_func: Callable[[float, NDArray[np.float64]], NDArray[np.float64]],
    t_k: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute transformed PDE coefficients at a single time step.

    Convenience wrapper around the per-time-step calculation used in the
    Fokker-Planck solve loop.

    Parameters
    ----------
    x_grid : NDArray(Nx,) — spatial x grid.
    Phi_k : NDArray(Nx,) — Phi_t at current step.
    J_k : NDArray(Nx,) — Jacobian at current step.
    H_k : NDArray(Nx,) — second variational at current step.
    V_k : float — variance at current step.
    r_minus_d : float — r_t - d_t.
    rho : float — correlation.
    leverage_func : callable(t, s) -> NDArray.
    t_k : float — current time.

    Returns
    -------
    tilde_Delta2 : NDArray(Nx,)
    mu_bar : NDArray(Nx,)
    """
    L_k = leverage_func(t_k, Phi_k)               # (Nx,)
    fV_k = float(np.sqrt(max(V_k, 0.0)))           # f(V) = sqrt(V)
    J2 = np.maximum(J_k ** 2, 1e-20)
    J3 = np.maximum(J_k ** 3, 1e-30)

    Delta2_phi = (1.0 - rho ** 2) * Phi_k ** 2 * L_k ** 2 * fV_k ** 2
    tilde_Delta2 = Delta2_phi / J2
    mu_bar = r_minus_d * Phi_k / np.maximum(J_k, 1e-10) - 0.5 * Delta2_phi * H_k / J3

    return tilde_Delta2, mu_bar
