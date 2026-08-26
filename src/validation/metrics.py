"""
Validation metrics for density comparison and mass conservation.

Provides:
- Pointwise error, L1 error, relative error between densities
- Mass conservation check via numerical integration
- Monte Carlo confidence intervals
- Convergence tables

# Custom — Context7 found no library equivalent (paper-specific validation)
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import scipy.integrate as si


def l1_error(
    q_approx: NDArray[np.float64],
    q_exact: NDArray[np.float64],
    x: NDArray[np.float64],
) -> float:
    """Compute L1 error between approximate and exact density.

    L1 = integral |q_approx(x) - q_exact(x)| dx

    Parameters
    ----------
    q_approx : NDArray of shape (Nx,)
    q_exact : NDArray of shape (Nx,)
    x : NDArray of shape (Nx,) — spatial grid.

    Returns
    -------
    float — L1 error.
    """
    return float(np.trapz(np.abs(q_approx - q_exact), x))


def relative_l2_error(
    q_approx: NDArray[np.float64],
    q_exact: NDArray[np.float64],
    x: NDArray[np.float64],
) -> float:
    """Compute relative L2 error.

    rel_L2 = sqrt(integral (q_approx - q_exact)^2 dx) / sqrt(integral q_exact^2 dx)

    Parameters
    ----------
    q_approx, q_exact : NDArray of shape (Nx,)
    x : NDArray of shape (Nx,)

    Returns
    -------
    float — relative L2 error.
    """
    num = float(np.trapz((q_approx - q_exact) ** 2, x))
    den = float(np.trapz(q_exact ** 2, x))
    if den < 1e-16:
        return float("nan")
    return float(np.sqrt(num / den))


def max_pointwise_error(
    q_approx: NDArray[np.float64],
    q_exact: NDArray[np.float64],
) -> float:
    """Compute maximum pointwise absolute error.

    Parameters
    ----------
    q_approx, q_exact : NDArray of shape (Nx,)

    Returns
    -------
    float — max |q_approx - q_exact|.
    """
    return float(np.max(np.abs(q_approx - q_exact)))


def max_relative_pointwise_error(
    q_approx: NDArray[np.float64],
    q_exact: NDArray[np.float64],
    threshold: float = 1e-10,
) -> float:
    """Compute max relative pointwise error where q_exact > threshold.

    Parameters
    ----------
    q_approx, q_exact : NDArray of shape (Nx,)
    threshold : float

    Returns
    -------
    float — max |(q_approx - q_exact) / q_exact| where q_exact > threshold.
    """
    mask = q_exact > threshold
    if not np.any(mask):
        return float("nan")
    return float(np.max(np.abs(q_approx[mask] - q_exact[mask]) / q_exact[mask]))


def mass_conservation_error(
    q: NDArray[np.float64],
    x: NDArray[np.float64],
) -> float:
    """Check mass conservation: integral q(x) dx should be approximately 1.

    Parameters
    ----------
    q : NDArray of shape (Nx,) — density (should be non-negative).
    x : NDArray of shape (Nx,) — spatial grid.

    Returns
    -------
    float — |integral q dx - 1|.
    """
    mass = float(np.trapz(q, x))
    return abs(mass - 1.0)


def compute_density_errors(
    q_approx: NDArray[np.float64],
    q_exact: NDArray[np.float64],
    x: NDArray[np.float64],
) -> dict[str, float]:
    """Compute all validation error metrics between two densities.

    Parameters
    ----------
    q_approx : NDArray of shape (Nx,)
    q_exact : NDArray of shape (Nx,)
    x : NDArray of shape (Nx,)

    Returns
    -------
    dict with keys: 'l1', 'rel_l2', 'max_abs', 'max_rel',
                    'mass_approx', 'mass_exact', 'mass_err_approx'.
    """
    return {
        "l1": l1_error(q_approx, q_exact, x),
        "rel_l2": relative_l2_error(q_approx, q_exact, x),
        "max_abs": max_pointwise_error(q_approx, q_exact),
        "max_rel": max_relative_pointwise_error(q_approx, q_exact),
        "mass_approx": float(np.trapz(q_approx, x)),
        "mass_exact": float(np.trapz(q_exact, x)),
        "mass_err_approx": mass_conservation_error(q_approx, x),
    }


def mc_confidence_interval(
    values: NDArray[np.float64],
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute sample mean and (1-alpha) confidence interval.

    Parameters
    ----------
    values : NDArray of shape (N,) — scalar values from N paths.
    alpha : float — significance level.

    Returns
    -------
    (mean, lower_ci, upper_ci)
    """
    from scipy import stats as scipy_stats
    n = len(values)
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1)) / np.sqrt(n)
    z = scipy_stats.norm.ppf(1.0 - alpha / 2.0)
    return mean, mean - z * se, mean + z * se


def positivity_fraction(q: NDArray[np.float64]) -> float:
    """Fraction of density grid values that are non-negative.

    Parameters
    ----------
    q : NDArray of shape (Nx,)

    Returns
    -------
    float in [0, 1].
    """
    return float(np.mean(q >= 0.0))


def algebraic_identity_error(
    phi_val: NDArray[np.float64],
    x: NDArray[np.float64],
    M_t: float,
) -> float:
    """Verify Phi_t(x) = x * M_t by computing max relative error.

    Parameters
    ----------
    phi_val : NDArray of shape (Nx,)
    x : NDArray of shape (Nx,)
    M_t : float

    Returns
    -------
    float — max |Phi_t(x) - x*M_t| / (x*M_t).
    """
    exact = x * M_t
    rel_err = np.abs(phi_val - exact) / np.maximum(exact, 1e-15)
    return float(np.max(rel_err))


def coefficient_identity_error(
    tilde_Delta2: NDArray[np.float64],
    x: NDArray[np.float64],
    rho: float,
    V_t: float,
) -> float:
    """Verify tilde_Delta2(x) = (1-rho^2)*x^2*V_t in pure rough Heston.

    Parameters
    ----------
    tilde_Delta2 : NDArray of shape (Nx,)
    x : NDArray of shape (Nx,)
    rho : float
    V_t : float

    Returns
    -------
    float — max relative error.
    """
    exact = (1.0 - rho ** 2) * x ** 2 * V_t
    rel_err = np.abs(tilde_Delta2 - exact) / np.maximum(exact, 1e-15)
    return float(np.max(rel_err))
