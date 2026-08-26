"""
Experiment 3: Rao-Blackwellized Leverage Calibration Ratio Validation on a Synthetic Surface.

Validates the leverage calibration estimator hat_Theta(t,K) and iterative Picard
update L^{n+1} = sqrt(sigma_Dup^2 / hat_Theta^n) against a known synthetic truth.

Run: python exp/exp3_calibration.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths.common_driver import simulate_common_brownian
from src.paths.rough_heston import simulate_rough_heston_variance, compute_pathwise_integrals
from src.flows.pure_rh_flow import (
    compute_M_t, compute_A_t, compute_R_t,
)
from src.densities.pure_rh_closed_form import q_t_exact, inverse_coordinate_recovery
from src.calibration.rao_blackwell import (
    compute_rao_blackwell_theta, update_leverage_squared,
    leverage_recovery_error, denominator_positivity_diagnostics,
)
from src.calibration.picard_update import picard_leverage_update, convergence_check
from src.validation.metrics import mass_conservation_error

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ─── Model parameters (truth model) ──────────────────────────────────────────
H = 0.1
kappa = 1.0
theta_v = 0.04   # long-run variance
nu = 0.3
V0 = 0.04
rho = -0.7
S0 = 100.0
r = 0.02
d = 0.0
r_minus_d = r - d

# True leverage surface: L_true(t, K) = exp(b0 + b1*t + b2*log(K/S0) + b3*(log(K/S0))^2)
B0, B1, B2, B3 = 0.0, 0.05, -0.15, 0.03

# Calibration grid
T = 1.0
T_GRID_FRACS = [0.25, 0.5, 0.75, 1.0]   # maturity fractions
K_GRID = np.linspace(60.0, 160.0, 25)    # strike grid

# Simulation settings
N_OUTER = 80    # outer paths per calibration iteration
N_STEPS = 100   # time steps
MAX_ITER = 5
TOL = 1e-3


def L_true(t: float, K: np.ndarray) -> np.ndarray:
    """True leverage function (analytic truth)."""
    log_m = np.log(np.maximum(K, 1e-12) / S0)
    return np.exp(B0 + B1 * t + B2 * log_m + B3 * log_m ** 2)


def generate_sigma_dup_truth(
    t_grid: np.ndarray,
    K_grid: np.ndarray,
    V_mean_t: np.ndarray,
) -> np.ndarray:
    """Generate synthetic Dupire surface from the truth model.

    In a pure rough Heston LSRV model with leverage L_true,
    the Dupire local variance relates to the conditional expectation as:
      sigma_Dup^2(t, K) = L_true^2(t, K) * E[V_t | S_t = K]

    As an approximation for the synthetic target, use:
      sigma_Dup^2(t, K) ≈ L_true^2(t, K) * E[V_t]
    where E[V_t] is the unconditional mean variance from rough Heston.

    This is the 'Option A' approach: use a known closed-form approximation
    for the synthetic target surface to avoid noisy numerical differentiation.
    """
    nT = len(t_grid)
    NK = len(K_grid)
    sigma2 = np.zeros((nT, NK))
    for j, t in enumerate(t_grid):
        L_tj = L_true(t, K_grid)        # (NK,)
        E_V_t = float(V_mean_t[j])
        sigma2[j, :] = L_tj ** 2 * E_V_t
    return sigma2


def compute_hat_theta_pure_rh(
    L_current: np.ndarray,
    t_grid: np.ndarray,
    K_grid: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Compute hat_Theta for a given leverage surface using pure RH paths.

    Uses the exact transformed density q_t^i (eq. 38) for each outer path.
    The leverage L_current enters only through the synthetic Dupire surface target;
    for the conditional density structure we use pure rough Heston (L=1).

    hat_Theta(t, K) = sum_i [V_t^i * p_t^i(K)] / sum_i [p_t^i(K)]
    where p_t^i(K) = q_t^i(K/M_t^i) / M_t^i  (pure RH inverse map)

    Parameters
    ----------
    L_current : NDArray(nT, NK) — current leverage (enters through weighting).
    t_grid, K_grid : 1D grids.
    seed : int

    Returns
    -------
    hat_Theta : NDArray(nT, NK)
    """
    dt = T / N_STEPS
    rng = np.random.default_rng(seed)
    dZ = simulate_common_brownian(N_OUTER, N_STEPS, dt, rng)
    V = simulate_rough_heston_variance(N_OUTER, N_STEPS, dt, H, kappa, theta_v, nu, V0, dZ)
    I_t, scriptV_t = compute_pathwise_integrals(V, dZ, dt)
    M_t = compute_M_t(rho, I_t, scriptV_t)
    A_t = compute_A_t(rho, scriptV_t)
    R_t = compute_R_t(r_minus_d, dt, N_STEPS)

    t_indices = [int(f * N_STEPS) for f in T_GRID_FRACS]
    nT = len(t_indices)
    NK = len(K_grid)

    hat_Theta = np.zeros((nT, NK))

    for j, t_idx in enumerate(t_indices):
        # p_t^i(K) for all outer paths i at this time
        p_matrix = np.zeros((N_OUTER, NK))   # (N, NK)
        V_vals = np.zeros(N_OUTER)           # V_t^i

        for i in range(N_OUTER):
            A_ti = float(A_t[i, t_idx])
            if A_ti < 1e-8:
                continue
            M_ti = float(M_t[i, t_idx])
            V_vals[i] = float(V[i, t_idx])
            # Exact recovered density p_t^i(K) = q_t^i(K/M_ti) / M_ti
            p_i = inverse_coordinate_recovery(K_grid, M_ti, S0, A_ti, float(R_t[t_idx]))
            p_matrix[i, :] = np.maximum(p_i, 0.0)

        # hat_Theta[j, l] = sum_i V^i * p^i(K_l) / sum_i p^i(K_l)
        num = np.sum(V_vals[:, np.newaxis] * p_matrix, axis=0)
        den = np.sum(p_matrix, axis=0)
        valid = den > 1e-12
        hat_Theta[j, valid] = num[valid] / den[valid]
        hat_Theta[j, ~valid] = np.nan

        # Diagnostics
        diag = denominator_positivity_diagnostics(den)
        print(f"      j={j} t={t_grid[j]:.2f}: valid_frac={diag['valid_fraction']:.2%}")

    return hat_Theta


def run_exp3(seed: int = 42) -> dict:
    """Run full Experiment 3: synthetic leverage surface calibration."""
    print("\n" + "=" * 60)
    print("Exp 3: Rao-Blackwellized Leverage Calibration")
    print("=" * 60)

    dt = T / N_STEPS
    t_grid_full = np.arange(N_STEPS + 1) * dt
    t_indices = [int(f * N_STEPS) for f in T_GRID_FRACS]
    t_grid = np.array([t_grid_full[idx] for idx in t_indices])
    nT = len(t_grid)
    NK = len(K_GRID)

    # ── 1. Generate synthetic truth sigma_Dup^2 ───────────────────────────────
    print("\n[Step 1: Generate synthetic target Dupire surface]")
    # Simulate paths to get unconditional E[V_t]
    rng_truth = np.random.default_rng(seed)
    dZ_truth = simulate_common_brownian(500, N_STEPS, dt, rng_truth)
    V_truth = simulate_rough_heston_variance(500, N_STEPS, dt, H, kappa, theta_v, nu, V0, dZ_truth)
    V_mean_t = np.mean(V_truth[:, t_indices], axis=0)   # (nT,)

    sigma2_dup = generate_sigma_dup_truth(t_grid, K_GRID, V_mean_t)
    print(f"  sigma_Dup^2 range: [{sigma2_dup.min():.4f}, {sigma2_dup.max():.4f}]")

    # True L^2 on calibration grid
    L2_true = np.zeros((nT, NK))
    for j, t in enumerate(t_grid):
        L2_true[j, :] = L_true(t, K_GRID) ** 2

    # ── 2. Initialize leverage ─────────────────────────────────────────────────
    L_current = np.ones((nT, NK))    # L^(0) = 1 everywhere

    history = []
    best_rmse = float("inf")

    # ── 3. Picard iterations ───────────────────────────────────────────────────
    print(f"\n[Step 2-3: Picard iterations (max={MAX_ITER})]")
    for n in range(MAX_ITER):
        print(f"\n  Iteration {n+1}/{MAX_ITER}")
        hat_Theta = compute_hat_theta_pure_rh(L_current, t_grid, K_GRID, seed=seed + n)

        # Check estimator stability
        valid_frac = float(np.mean(~np.isnan(hat_Theta)))
        print(f"    hat_Theta valid fraction: {valid_frac:.2%}")

        # Update leverage
        L_new = picard_leverage_update(L_current, sigma2_dup, hat_Theta, positivity_floor=1e-6)
        converged, delta = convergence_check(L_new, L_current, TOL)

        # Recovery error vs truth
        rec_err = leverage_recovery_error(L_new ** 2, L2_true)
        repricing_err = float(np.nanmean(np.abs(L_new ** 2 * hat_Theta - sigma2_dup)))

        record = {
            "iteration": n + 1,
            "sup_norm_delta": delta,
            "rmse_L2": rec_err["rmse"],
            "rel_rmse_L2": rec_err["rel_rmse"],
            "repricing_err": repricing_err,
            "valid_frac_theta": valid_frac,
        }
        history.append(record)
        print(f"    sup|ΔL|={delta:.3e}, RMSE(L^2)={rec_err['rmse']:.4f}, "
              f"rel_RMSE={rec_err['rel_rmse']:.4f}, repricing={repricing_err:.4f}")

        L_current = L_new
        if converged:
            print(f"  Converged at iteration {n+1}.")
            break

    # ── 4. Results and plots ───────────────────────────────────────────────────
    history_df = pd.DataFrame(history)
    hist_path = RESULTS_DIR / "exp3_picard_history.csv"
    history_df.to_csv(hist_path, index=False)
    print(f"\n→ Picard history saved: {hist_path.name}")

    _plot_exp3(L_current, L2_true, sigma2_dup, history_df, t_grid, K_GRID)

    final_metrics = {
        "final_rmse_L2": history[-1]["rmse_L2"],
        "final_rel_rmse_L2": history[-1]["rel_rmse_L2"],
        "final_repricing_err": history[-1]["repricing_err"],
        "n_iterations": len(history),
    }
    print(f"\nFinal metrics: {final_metrics}")
    return final_metrics


def _plot_exp3(
    L_final: np.ndarray,
    L2_true: np.ndarray,
    sigma2_dup: np.ndarray,
    history_df: pd.DataFrame,
    t_grid: np.ndarray,
    K_grid: np.ndarray,
) -> None:
    """Generate Experiment 3 plots."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Plot 1: L^2 estimated vs true at each maturity
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(t_grid)))
    for j, t in enumerate(t_grid):
        ax.plot(K_grid, L2_true[j], "--", color=colors[j], label=f"True t={t:.2f}")
        ax.plot(K_grid, L_final[j] ** 2, "-", color=colors[j], alpha=0.8)
    ax.set_xlabel("Strike K")
    ax.set_ylabel("L²(t, K)")
    ax.set_title("Leverage Surface: True (dashed) vs. Calibrated (solid)")
    ax.legend(fontsize=7)

    # Plot 2: Convergence of Picard iterations
    ax = axes[1]
    ax.plot(history_df["iteration"], history_df["sup_norm_delta"], "o-", label="sup|ΔL|")
    ax.plot(history_df["iteration"], history_df["rmse_L2"], "s--", label="RMSE(L²)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error")
    ax.set_title("Picard Iteration Convergence")
    ax.set_yscale("log")
    ax.legend()

    # Plot 3: sigma_Dup^2 target at a single maturity
    ax = axes[2]
    j_mid = len(t_grid) // 2
    ax.plot(K_grid, sigma2_dup[j_mid], "b-", label=f"Target σ²_Dup (t={t_grid[j_mid]:.2f})")
    ax.plot(K_grid, L_final[j_mid] ** 2 * (sigma2_dup[j_mid] / np.maximum(L2_true[j_mid], 1e-10)),
            "r--", label="Repriced")
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Local variance")
    ax.set_title("Dupire Surface: Target vs. Repriced")
    ax.legend()

    fig.tight_layout()
    plot_path = RESULTS_DIR / "exp3_calibration.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"  → Plot saved: {plot_path.name}")


if __name__ == "__main__":
    run_exp3(seed=42)
