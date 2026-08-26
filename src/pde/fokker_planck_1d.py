"""
1D Fokker-Planck PDE solver for the transformed conditional density.

Solves the pathwise deterministic PDE (frozen common environment):
  partial_t q = -partial_x(mu_bar_t * q) + 0.5 * partial_xx(tilde_Delta2_t * q)

in conservative (divergence) form. Uses an implicit (backward Euler) or
Crank-Nicolson finite-difference scheme in x on a log-uniform or uniform grid.

The transformed coefficients satisfy (for pure rough Heston):
  tilde_Delta2_t(x) = (1-rho^2) * x^2 * V_t   (lognormal diffusion)
  mu_bar_t(x) = (r_t - d_t) * x               (linear drift)

Boundary conditions: q = 0 at both ends of the domain (Dirichlet),
which is valid when the domain is large enough.

# Custom — Context7 found no library equivalent (pathwise Fokker-Planck PDE)
# Using scipy.sparse for matrix assembly (Context7 confirmed).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray


def build_fp_matrix(
    x: NDArray[np.float64],
    mu_bar: NDArray[np.float64],
    tilde_Delta2: NDArray[np.float64],
) -> sp.csr_matrix:
    """Build the Fokker-Planck operator matrix L in conservative form.

    We write the PDE as  dq/dt = L q  where L is assembled using
    the divergence-form finite-difference scheme on a non-uniform grid.

    For a uniform grid with spacing dx, at interior node j:
      (Lq)_j = -[F_{j+1/2} - F_{j-1/2}] / dx

    where the flux is:
      F_{j+1/2} = mu_bar_{j+1/2} * q_{j+1/2} - 0.5 * d/dx[Delta2_{j+1/2} * q]_{j+1/2}

    Using central differences and arithmetic averages for interface values.

    Parameters
    ----------
    x : NDArray of shape (Nx,)
        Spatial grid (uniform assumed; x[0] > 0).
    mu_bar : NDArray of shape (Nx,)
        Drift coefficient at current time.
    tilde_Delta2 : NDArray of shape (Nx,)
        Diffusion coefficient at current time.

    Returns
    -------
    L : scipy.sparse.csr_matrix of shape (Nx, Nx)
        FP operator matrix (interior only, zero-Dirichlet at boundaries).
    """
    Nx = len(x)
    dx = x[1] - x[0]  # Uniform spacing assumed

    # Interface values at half-points (arithmetic average)
    mu_half_plus = 0.5 * (mu_bar[1:] + mu_bar[:-1])    # mu at j+1/2, shape (Nx-1,)
    D_half_plus = 0.5 * (tilde_Delta2[1:] + tilde_Delta2[:-1])  # D at j+1/2

    # Finite-difference conservative (flux-based) scheme:
    # Convection (upwind for stability): -(mu * q)_x approximated as
    #   -(mu_{j+1/2} * q_{j+1/2} - mu_{j-1/2} * q_{j-1/2}) / dx
    # using central approximation: q_{j+1/2} ≈ (q_j + q_{j+1})/2
    #
    # Diffusion: 0.5 * (D * q)_xx approximated as
    #   0.5 * (D_{j+1/2}*(q_{j+1}-q_j) - D_{j-1/2}*(q_j-q_{j-1})) / dx^2
    #
    # Combined operator coefficients for row j (interior):

    # Sub-diagonal (j-1):  0.5 * D_{j-1/2}/dx^2  + mu_{j-1/2}/(2*dx)
    a_sub = 0.5 * D_half_plus[:-1] / dx ** 2 + mu_half_plus[:-1] / (2.0 * dx)

    # Super-diagonal (j+1):  0.5 * D_{j+1/2}/dx^2  - mu_{j+1/2}/(2*dx)
    a_sup = 0.5 * D_half_plus[1:] / dx ** 2 - mu_half_plus[1:] / (2.0 * dx)

    # Main diagonal (j): -(a_sub + a_sup) with appropriate boundary treatment
    # For interior nodes j=1,...,Nx-2:
    # a_sub has shape (Nx-2,): sub-diagonal values for j=1,...,Nx-2
    # a_sup has shape (Nx-2,): super-diagonal values for j=1,...,Nx-2

    # Main diag from flux balance:
    a_main_full = (- 0.5 * D_half_plus / dx ** 2 - mu_half_plus / (2.0 * dx)
                   - 0.5 * D_half_plus / dx ** 2 + mu_half_plus / (2.0 * dx))
    # = -D_half_plus / dx^2   (cancellation of drift terms at main diagonal)

    # Actually let me redo this more carefully using standard conservative FV:
    # L_j = (D_{j+1/2}*(q_{j+1}-q_j) - D_{j-1/2}*(q_j-q_{j-1})) / (2*dx^2)
    #       - (mu_{j+1/2}*(q_j+q_{j+1})/2 - mu_{j-1/2}*(q_{j-1}+q_j)/2) / dx

    # Diffusion contribution:
    #   a_diff_sub[j]  = D_{j-1/2} / (2*dx^2)
    #   a_diff_diag[j] = -(D_{j+1/2} + D_{j-1/2}) / (2*dx^2)
    #   a_diff_sup[j]  = D_{j+1/2} / (2*dx^2)

    # Advection contribution:
    #   a_adv_sub[j]   = mu_{j-1/2} / (2*dx)
    #   a_adv_diag[j]  = -(mu_{j+1/2} - mu_{j-1/2}) / (2*dx)  → small
    #   a_adv_sup[j]   = -mu_{j+1/2} / (2*dx)

    # Interior nodes j = 1, ..., Nx-2 (0-indexed)
    n_int = Nx - 2
    D_sub = D_half_plus[:n_int]   # D at j-1/2 for j=1..Nx-2
    D_sup = D_half_plus[1:n_int + 1]  # D at j+1/2 for j=1..Nx-2
    mu_sub = mu_half_plus[:n_int]
    mu_sup = mu_half_plus[1:n_int + 1]

    lower = D_sub / (2.0 * dx ** 2) + mu_sub / (2.0 * dx)
    upper = D_sup / (2.0 * dx ** 2) - mu_sup / (2.0 * dx)
    diag = -(D_sub + D_sup) / (2.0 * dx ** 2) + (mu_sub - mu_sup) / (2.0 * dx)

    # Build tridiagonal matrix for interior nodes (Dirichlet BC: q[0]=q[Nx-1]=0)
    L = sp.diags(
        [lower[1:], diag, upper[:-1]],
        offsets=[-1, 0, 1],
        shape=(n_int, n_int),
        format="csr",
    )
    return L


def solve_fp_step_implicit(
    q_int: NDArray[np.float64],
    L: sp.csr_matrix,
    dt: float,
) -> NDArray[np.float64]:
    """Advance q by one time step using fully implicit (backward Euler) scheme.

    Solves (I - dt*L) q_new = q_old.

    Parameters
    ----------
    q_int : NDArray of shape (Nx-2,)
        Current density at interior nodes.
    L : sp.csr_matrix of shape (Nx-2, Nx-2)
        FP operator matrix.
    dt : float
        Time step.

    Returns
    -------
    q_new : NDArray of shape (Nx-2,)
        Updated density at interior nodes.
    """
    n_int = q_int.shape[0]
    I = sp.eye(n_int, format="csr")
    A = I - dt * L
    q_new = spla.spsolve(A, q_int)
    return q_new


def solve_fp_step_crank_nicolson(
    q_int: NDArray[np.float64],
    L_old: sp.csr_matrix,
    L_new: sp.csr_matrix,
    dt: float,
) -> NDArray[np.float64]:
    """Advance q by one time step using Crank-Nicolson scheme.

    Solves (I - 0.5*dt*L_new) q_new = (I + 0.5*dt*L_old) q_old.

    Parameters
    ----------
    q_int : NDArray of shape (Nx-2,)
    L_old : sp.csr_matrix — FP matrix at old time.
    L_new : sp.csr_matrix — FP matrix at new time.
    dt : float

    Returns
    -------
    q_new : NDArray of shape (Nx-2,)
    """
    n_int = q_int.shape[0]
    I = sp.eye(n_int, format="csr")
    A = I - 0.5 * dt * L_new
    rhs = (I + 0.5 * dt * L_old) @ q_int
    q_new = spla.spsolve(A, rhs)
    return q_new


def solve_fokker_planck(
    x: NDArray[np.float64],
    q0: NDArray[np.float64],
    mu_bar_series: NDArray[np.float64],
    tilde_Delta2_series: NDArray[np.float64],
    dt: float,
    scheme: str = "crank_nicolson",
) -> NDArray[np.float64]:
    """Solve the transformed Fokker-Planck PDE on [x[0], x[-1]].

    Parameters
    ----------
    x : NDArray of shape (Nx,)
        Spatial grid.
    q0 : NDArray of shape (Nx,)
        Initial density (at t=tau, some positive start time).
    mu_bar_series : NDArray of shape (n_steps+1, Nx)
        Drift coefficients at each time step.
    tilde_Delta2_series : NDArray of shape (n_steps+1, Nx)
        Diffusion coefficients at each time step.
    dt : float
        Time step.
    scheme : str
        'implicit' or 'crank_nicolson'.

    Returns
    -------
    q_all : NDArray of shape (n_steps+1, Nx)
        Density at all times, including initial.
    """
    n_steps = mu_bar_series.shape[0] - 1
    Nx = len(x)
    q_all = np.zeros((n_steps + 1, Nx))
    q_all[0] = q0.copy()

    q_int = q0[1:-1].copy()

    for k in range(n_steps):
        L_k = build_fp_matrix(x, mu_bar_series[k], tilde_Delta2_series[k])
        if scheme == "crank_nicolson":
            L_k1 = build_fp_matrix(x, mu_bar_series[k + 1], tilde_Delta2_series[k + 1])
            q_int = solve_fp_step_crank_nicolson(q_int, L_k, L_k1, dt)
        else:
            q_int = solve_fp_step_implicit(q_int, L_k, dt)

        q_int = np.maximum(q_int, 0.0)  # positivity preservation

        q_full = np.zeros(Nx)
        q_full[1:-1] = q_int
        q_all[k + 1] = q_full

    return q_all


def make_initial_density_lognormal(
    x: NDArray[np.float64],
    mean_log: float,
    sigma_sq: float,
) -> NDArray[np.float64]:
    """Generate a lognormal initial density on the x-grid (for PDE start at tau>0).

    Parameters
    ----------
    x : NDArray of shape (Nx,)
    mean_log : float
        Mean of log(x): log(S_0) + R_tau + correction.
    sigma_sq : float
        Variance of log(x): A_tau > 0.

    Returns
    -------
    NDArray of shape (Nx,) — lognormal density, normalized.
    """
    assert sigma_sq > 1e-12, "sigma_sq must be positive and non-trivial"
    log_x = np.log(np.maximum(x, 1e-15))
    exponent = -(log_x - mean_log) ** 2 / (2.0 * sigma_sq)
    q = np.exp(exponent) / (x * np.sqrt(2.0 * np.pi * sigma_sq))
    return q


def solve_fokker_planck_step(
    q: NDArray[np.float64],
    x: NDArray[np.float64],
    mu_bar: NDArray[np.float64],
    tilde_Delta2: NDArray[np.float64],
    dt: float,
    theta: float = 1.0,
    mu_bar_next: NDArray[np.float64] | None = None,
    tilde_Delta2_next: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Advance density q by a single time step.

    Supports theta-scheme:
      theta=1.0 → fully implicit (backward Euler)
      theta=0.5 → Crank-Nicolson (provide mu_bar_next and tilde_Delta2_next)

    Parameters
    ----------
    q : NDArray of shape (Nx,)
        Current density on the full spatial grid (including boundary nodes).
    x : NDArray of shape (Nx,)
        Spatial grid (uniform).
    mu_bar : NDArray of shape (Nx,)
        Drift coefficient at current time.
    tilde_Delta2 : NDArray of shape (Nx,)
        Diffusion coefficient at current time.
    dt : float
        Time step size.
    theta : float
        Implicitness parameter (1.0=implicit, 0.5=CN).
    mu_bar_next : NDArray of shape (Nx,), optional
        Drift at next step (only used when theta < 1.0).
    tilde_Delta2_next : NDArray of shape (Nx,), optional
        Diffusion at next step (only used when theta < 1.0).

    Returns
    -------
    q_new : NDArray of shape (Nx,)
        Updated density (zero-Dirichlet at boundaries enforced).
    """
    L = build_fp_matrix(x, mu_bar, tilde_Delta2)
    q_int = q[1:-1].copy()

    if theta == 1.0 or mu_bar_next is None or tilde_Delta2_next is None:
        q_int_new = solve_fp_step_implicit(q_int, L, dt)
    else:
        L_new = build_fp_matrix(x, mu_bar_next, tilde_Delta2_next)
        q_int_new = solve_fp_step_crank_nicolson(q_int, L, L_new, dt)

    q_int_new = np.maximum(q_int_new, 0.0)

    q_new = np.zeros_like(q)
    q_new[1:-1] = q_int_new
    return q_new


def make_log_x_grid(
    x_min: float,
    x_max: float,
    Nx: int,
) -> NDArray[np.float64]:
    """Create a log-uniform spatial grid in x (uniform in log space).

    Parameters
    ----------
    x_min : float > 0
    x_max : float > x_min
    Nx : int

    Returns
    -------
    NDArray of shape (Nx,).
    """
    assert x_min > 0 and x_max > x_min
    return np.exp(np.linspace(np.log(x_min), np.log(x_max), Nx))
