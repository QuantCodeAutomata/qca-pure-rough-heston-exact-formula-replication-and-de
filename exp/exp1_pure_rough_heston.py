"""
Experiment 1: Pure Rough Heston Exact-Formula Replication and Density Recovery Validation.

Validates the explicit stochastic flow, transformed density (eq. 38), original
conditional density (eq. 39), inverse-coordinate identity, mass conservation,
positivity, and convergence under grid refinement.

No market data required — fully synthetic simulation.

Run: python exp/exp1_pure_rough_heston.py
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths.common_driver import simulate_common_brownian
from src.paths.rough_heston import simulate_rough_heston_variance, compute_pathwise_integrals
from src.flows.pure_rh_flow import (
    compute_M_t, compute_log_M_t, compute_R_t, compute_A_t,
    stochastic_flow_phi, stochastic_flow_jacobian, stochastic_flow_H,
    compute_transformed_coefficients_pure_rh,
)
from src.densities.pure_rh_closed_form import q_t_exact, p_t_exact, inverse_coordinate_recovery
from src.pde.fokker_planck_1d import solve_fokker_planck_step
from src.validation.metrics import (
    l1_error, relative_l2_error, max_pointwise_error,
    mass_conservation_error, mc_confidence_interval,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ─── Parameter sets ────────────────────────────────────────────────────────────

PARAM_SETS = [
    dict(label="Base", H=0.1, kappa=1.0, theta=0.04, nu=0.3, V0=0.04,
         rho=-0.7, S0=100.0, r=0.02, d=0.0),
    dict(label="rho0",  H=0.1, kappa=1.0, theta=0.04, nu=0.3, V0=0.04,
         rho=0.0,  S0=100.0, r=0.02, d=0.0),   # rho=0 sanity check
    dict(label="HighH", H=0.45, kappa=1.5, theta=0.05, nu=0.4, V0=0.05,
         rho=-0.5, S0=100.0, r=0.0, d=0.0),
]

# Time horizon and discretisation
T = 1.0
N_OUTER = 200           # outer paths (coarse for speed; increase for production)
N_STEPS = 200           # time steps
N_X = 300               # spatial grid points
TAU_IDX_FRAC = 0.1      # start density validation at tau = TAU_IDX_FRAC * T

EVAL_TIME_FRACS = [0.25, 0.5, 1.0]   # fractions of T at which to check density


def run_experiment_1(params: dict, seed: int = 42) -> dict:
    """Run full Experiment 1 validation for a single parameter set.

    Returns dict of summary metrics.
    """
    label = params["label"]
    H = params["H"]; kappa = params["kappa"]; theta = params["theta"]
    nu = params["nu"]; V0 = params["V0"]; rho = params["rho"]
    S0 = params["S0"]; r = params["r"]; d = params["d"]
    r_minus_d = r - d

    print(f"\n{'='*60}")
    print(f"Exp 1 | Param set: {label}  (H={H}, rho={rho})")
    print(f"{'='*60}")

    dt = T / N_STEPS
    rng = np.random.default_rng(seed)

    # ── 1. Simulate common paths ──────────────────────────────────────────────
    dZ = simulate_common_brownian(N_OUTER, N_STEPS, dt, rng)   # (N, n_steps)
    V = simulate_rough_heston_variance(N_OUTER, N_STEPS, dt, H, kappa, theta, nu, V0, dZ)
    I_t, scriptV_t = compute_pathwise_integrals(V, dZ, dt)

    # ── 2. Compute pathwise quantities ───────────────────────────────────────
    M_t = compute_M_t(rho, I_t, scriptV_t)             # (N, n_steps+1)
    log_M_t = compute_log_M_t(rho, I_t, scriptV_t)
    A_t = compute_A_t(rho, scriptV_t)                  # (N, n_steps+1)
    R_t = compute_R_t(r_minus_d, dt, N_STEPS)          # (n_steps+1,)

    # ── 3. Validate algebraic flow identities ────────────────────────────────
    x_test = np.array([S0 * 0.5, S0, S0 * 1.5, S0 * 2.0])
    # Phi_t(x) = x * M_t at final time, path 0
    M_final = M_t[0, -1]
    phi_vals = stochastic_flow_phi(x_test, M_t[0:1, -1:]).squeeze()  # shape (4,)
    phi_expected = x_test * M_final
    phi_err = float(np.max(np.abs(phi_vals - phi_expected)))
    assert phi_err < 1e-10, f"Phi_t identity failed: error={phi_err}"

    J_vals = stochastic_flow_jacobian(M_t[0:1, -1:], len(x_test)).squeeze()
    assert float(np.max(np.abs(J_vals - M_final))) < 1e-10, "J_t identity failed"

    H_vals = stochastic_flow_H(M_t[0:1, -1:], len(x_test)).squeeze()
    assert float(np.max(np.abs(H_vals))) < 1e-10, "H_t identity failed (H_t != 0)"
    print(f"  ✓ Algebraic flow identities: Phi, J, H all verified (max err<1e-10)")

    # Phi_t strictly increasing and positive for x>0
    x_pos = np.linspace(1.0, 200.0, 50)
    phi_pos = stochastic_flow_phi(x_pos, M_t[0:1, -1:]).squeeze()
    assert np.all(phi_pos > 0), "Phi_t not positive"
    assert np.all(np.diff(phi_pos) > 0), "Phi_t not increasing"
    print(f"  ✓ Phi_t: positive={np.all(phi_pos > 0)}, increasing={np.all(np.diff(phi_pos)>0)}")

    # ── 4. Transformed coefficients ──────────────────────────────────────────
    x_grid = np.linspace(5.0, 300.0, N_X)
    dx = x_grid[1] - x_grid[0]

    tD2, mu_bar = compute_transformed_coefficients_pure_rh(rho, x_grid, V, r_minus_d)
    # Spot-check at path 0, t=0.5*T
    t50_idx = N_STEPS // 2
    V_50 = float(V[0, t50_idx])
    tD2_expected = (1 - rho**2) * x_grid**2 * V_50
    tD2_actual = tD2[0, t50_idx, :]
    coeff_err = float(np.max(np.abs(tD2_actual - tD2_expected)))
    assert coeff_err < 1e-10, f"tilde_Delta2 mismatch: {coeff_err}"

    mu_bar_expected = r_minus_d * x_grid
    if np.ndim(mu_bar) == 2:
        mu_bar_check = mu_bar[t50_idx, :]
    else:
        mu_bar_check = mu_bar
    mu_err = float(np.max(np.abs(mu_bar_check - mu_bar_expected)))
    assert mu_err < 1e-10, f"mu_bar mismatch: {mu_err}"
    print(f"  ✓ Transformed coefficients verified: tilde_Delta2 and mu_bar exact")

    # ── 5. PDE vs. exact density comparison ──────────────────────────────────
    tau_idx = max(1, int(TAU_IDX_FRAC * N_STEPS))  # start after t=0 to avoid singularity

    eval_indices = [int(f * N_STEPS) for f in EVAL_TIME_FRACS]
    eval_indices = [max(e, tau_idx) for e in eval_indices]

    all_metrics = []
    sample_paths_for_plot = min(5, N_OUTER)

    for path_i in range(sample_paths_for_plot):
        V_i = V[path_i]
        A_i = A_t[path_i]
        M_i = M_t[path_i]
        I_i = I_t[path_i]
        scriptV_i = scriptV_t[path_i]

        # Build initial condition at tau: exact q_tau
        tau = tau_idx * dt
        A_tau = float(A_i[tau_idx])
        if A_tau < 1e-10:
            A_tau = float(A_i[tau_idx + 1])

        q_init = q_t_exact(x_grid, S0, A_tau, float(R_t[tau_idx]))

        # Solve PDE from tau to each eval time
        for eval_idx in eval_indices:
            t_eval = eval_idx * dt
            A_eval = float(A_i[eval_idx])
            if A_eval < 1e-10:
                continue

            # Solve PDE from tau to eval_idx
            n_sub = eval_idx - tau_idx
            if n_sub <= 0:
                q_pde = q_init.copy()
            else:
                # Time-stepping with updated coefficients
                q_curr = q_init.copy()
                for step in range(tau_idx, eval_idx):
                    V_step = float(V_i[step])
                    tD2_step = (1 - rho**2) * x_grid**2 * V_step
                    mu_step = r_minus_d * x_grid
                    q_curr = solve_fokker_planck_step(
                        q_curr, x_grid, mu_step, tD2_step, dt, theta=1.0
                    )
                q_pde = q_curr

            # Exact density
            q_ex = q_t_exact(x_grid, S0, A_eval, float(R_t[eval_idx]))

            err_l1 = l1_error(q_pde, q_ex, x_grid)
            err_rel_l2 = relative_l2_error(q_pde, q_ex, x_grid)
            err_max = max_pointwise_error(q_pde, q_ex)
            mass_q = mass_conservation_error(q_pde, x_grid)

            all_metrics.append({
                "param_set": label, "path": path_i, "t": t_eval,
                "l1_err": err_l1, "rel_l2_err": err_rel_l2,
                "max_err": err_max, "mass_err_q": mass_q,
            })

    metrics_df = pd.DataFrame(all_metrics)

    # ── 6. Inverse-coordinate recovery ───────────────────────────────────────
    K_grid = np.linspace(20.0, 250.0, 200)
    recovery_errs = []

    for path_i in range(min(10, N_OUTER)):
        for eval_idx in eval_indices:
            A_eval = float(A_t[path_i, eval_idx])
            if A_eval < 1e-10:
                continue
            M_eval = float(M_t[path_i, eval_idx])
            I_eval = float(I_t[path_i, eval_idx])
            sV_eval = float(scriptV_t[path_i, eval_idx])

            # Exact original density
            p_exact = p_t_exact(K_grid, S0, A_eval, float(R_t[eval_idx]),
                                 rho, I_eval, sV_eval)
            # Recovered via inverse map
            p_recovered = inverse_coordinate_recovery(K_grid, M_eval, S0, A_eval,
                                                      float(R_t[eval_idx]))
            err_l1 = l1_error(p_recovered, p_exact, K_grid)
            mass_p = mass_conservation_error(p_exact, K_grid)
            recovery_errs.append({
                "param_set": label, "path": path_i, "t": eval_idx * dt,
                "l1_err_recovery": err_l1, "mass_err_p": mass_p,
            })

    recovery_df = pd.DataFrame(recovery_errs)

    # ── 7. rho=0 sanity check ────────────────────────────────────────────────
    if rho == 0.0:
        # M_t = exp(0 - 0) = 1 for all paths
        assert float(np.max(np.abs(M_t - 1.0))) < 1e-10, "rho=0: M_t != 1"
        # A_t = scriptV_t and q_t == p_t (since rho=0 shifts cancel)
        idx_check = eval_indices[-1]
        for pi in range(min(5, N_OUTER)):
            A_e = float(A_t[pi, idx_check])
            sV_e = float(scriptV_t[pi, idx_check])
            I_e = float(I_t[pi, idx_check])  # rho=0 => I_t doesn't matter
            if A_e < 1e-8:
                continue
            q_ex = q_t_exact(K_grid, S0, A_e, float(R_t[idx_check]))
            p_ex = p_t_exact(K_grid, S0, A_e, float(R_t[idx_check]), 0.0, I_e, sV_e)
            max_diff = float(np.max(np.abs(q_ex - p_ex)))
            assert max_diff < 1e-8, f"rho=0: q_t != p_t, diff={max_diff}"
        print(f"  ✓ rho=0 sanity: M_t=1, q_t=p_t verified")

    # ── 8. Plots ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx_j, eval_idx in enumerate(eval_indices):
        ax = axes[idx_j]
        path_i = 0
        A_eval = float(A_t[path_i, eval_idx])
        if A_eval < 1e-10:
            ax.set_title(f"t={eval_idx*dt:.2f} (A_t too small)")
            continue
        M_eval = float(M_t[path_i, eval_idx])
        I_eval = float(I_t[path_i, eval_idx])
        sV_eval = float(scriptV_t[path_i, eval_idx])

        q_ex = q_t_exact(x_grid, S0, A_eval, float(R_t[eval_idx]))
        p_ex = p_t_exact(K_grid, S0, A_eval, float(R_t[eval_idx]), rho, I_eval, sV_eval)
        p_rec = inverse_coordinate_recovery(K_grid, M_eval, S0, A_eval, float(R_t[eval_idx]))

        ax.plot(x_grid, q_ex, "b-", lw=1.5, label=r"$q_t$ exact")
        ax.plot(K_grid, p_ex, "r--", lw=1.5, label=r"$p_t$ exact")
        ax.plot(K_grid, p_rec, "g:", lw=2, label=r"$p_t$ recovered")
        ax.set_title(f"t={eval_idx*dt:.2f}, A_t={A_eval:.4f}")
        ax.set_xlabel("x / s / K")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
        ax.set_xlim([20, 250])
        ax.set_ylim(bottom=0)

    fig.suptitle(f"Exp1 | {label}: Exact densities & inverse recovery")
    fig.tight_layout()
    plot_path = RESULTS_DIR / f"exp1_{label}_densities.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"  → Saved density plot: {plot_path.name}")

    # ── 9. Convergence diagnostics ───────────────────────────────────────────
    avg_l1 = float(metrics_df["l1_err"].mean()) if len(metrics_df) > 0 else float("nan")
    avg_rel = float(metrics_df["rel_l2_err"].mean()) if len(metrics_df) > 0 else float("nan")
    avg_max = float(metrics_df["max_err"].mean()) if len(metrics_df) > 0 else float("nan")
    avg_mass_q = float(metrics_df["mass_err_q"].mean()) if len(metrics_df) > 0 else float("nan")
    avg_rec_l1 = float(recovery_df["l1_err_recovery"].mean()) if len(recovery_df) > 0 else float("nan")

    print(f"  PDE vs exact q_t: avg_L1={avg_l1:.3e}, rel_L2={avg_rel:.3e}, "
          f"max={avg_max:.3e}, mass_err={avg_mass_q:.3e}")
    print(f"  p_t recovery L1 error: {avg_rec_l1:.3e}")

    return {
        "param_set": label,
        "avg_l1_q": avg_l1,
        "avg_rel_l2_q": avg_rel,
        "avg_max_q": avg_max,
        "avg_mass_err_q": avg_mass_q,
        "avg_l1_p_recovery": avg_rec_l1,
        "phi_identity_err": phi_err,
        "coeff_err_tD2": coeff_err,
    }


def convergence_study_grid_refinement(base_params: dict, seed: int = 0) -> pd.DataFrame:
    """Study convergence under grid refinement (vary Nx and n_steps)."""
    print("\n[Convergence study: grid refinement]")
    rho = base_params["rho"]; S0 = base_params["S0"]
    H = base_params["H"]; kappa = base_params["kappa"]
    theta = base_params["theta"]; nu = base_params["nu"]
    V0 = base_params["V0"]; r = base_params["r"]; d = base_params["d"]
    r_minus_d = r - d

    results = []
    for n_x in [100, 200, 400]:
        for n_steps in [100, 200]:
            dt = T / n_steps
            rng = np.random.default_rng(seed)
            dZ = simulate_common_brownian(20, n_steps, dt, rng)
            V = simulate_rough_heston_variance(20, n_steps, dt, H, kappa, theta, nu, V0, dZ)
            I_t, scriptV_t = compute_pathwise_integrals(V, dZ, dt)
            A_t = compute_A_t(rho, scriptV_t)
            R_t = compute_R_t(r_minus_d, dt, n_steps)

            x_grid = np.linspace(5.0, 300.0, n_x)
            tau_idx = max(1, n_steps // 10)
            eval_idx = n_steps  # T

            l1s = []
            for pi in range(20):
                A_ev = float(A_t[pi, eval_idx])
                if A_ev < 1e-8:
                    continue
                q_ex = q_t_exact(x_grid, S0, A_ev, float(R_t[eval_idx]))
                q_init = q_t_exact(x_grid, S0, float(A_t[pi, tau_idx]), float(R_t[tau_idx]))
                q_curr = q_init.copy()
                V_i = V[pi]
                for step in range(tau_idx, eval_idx):
                    tD2_s = (1 - rho**2) * x_grid**2 * float(V_i[step])
                    mu_s = r_minus_d * x_grid
                    q_curr = solve_fokker_planck_step(q_curr, x_grid, mu_s, tD2_s, dt, theta=1.0)
                l1s.append(l1_error(q_curr, q_ex, x_grid))

            results.append({
                "n_x": n_x, "n_steps": n_steps,
                "avg_l1": float(np.mean(l1s)) if l1s else float("nan"),
            })
            print(f"    n_x={n_x}, n_steps={n_steps}: avg_L1={results[-1]['avg_l1']:.3e}")

    return pd.DataFrame(results)


def main() -> None:
    all_summaries = []

    for ps in PARAM_SETS:
        summary = run_experiment_1(ps, seed=42)
        all_summaries.append(summary)

    # Convergence study on base params
    conv_df = convergence_study_grid_refinement(PARAM_SETS[0], seed=0)
    conv_path = RESULTS_DIR / "exp1_convergence_table.csv"
    conv_df.to_csv(conv_path, index=False)
    print(f"\nConvergence table saved: {conv_path.name}")

    # Save summary metrics
    summary_df = pd.DataFrame(all_summaries)
    summary_path = RESULTS_DIR / "exp1_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved: {summary_path.name}")

    return all_summaries, conv_df


if __name__ == "__main__":
    main()
