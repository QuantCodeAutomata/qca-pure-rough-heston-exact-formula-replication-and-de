"""
Experiment 2: General LSRV Pathwise Transformed-PDE Validation Against Conditional Monte Carlo.

Validates the general LSRV conditional-density transformation numerically.
Uses rough Heston variance with non-constant deterministic leverage L(t,s).

Benchmark: conditional Monte Carlo under frozen common path.

Run: python exp/exp2_general_lsrv.py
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
from src.flows.stochastic_flow import (
    compute_stochastic_flow_euler,
    compute_transformed_coefficients_at_step,
)
from src.models.lsrv_coefficients import (
    make_Gamma_func, make_Gamma_prime_func, make_Gamma_dprime_func,
    make_leverage_func, f_sqrt,
)
from src.pde.fokker_planck_1d import solve_fokker_planck_step
from src.inversion.phi_inverse import invert_phi_batch, recover_p_from_q_general
from src.benchmarks.conditional_mc import (
    simulate_inner_spot_paths, estimate_conditional_density_kde,
    estimate_conditional_moments, estimate_conditional_call,
)
from src.validation.metrics import (
    l1_error, relative_l2_error, mass_conservation_error,
    max_pointwise_error,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ─── Model parameters ─────────────────────────────────────────────────────────
H = 0.1
kappa = 1.0
theta = 0.04
nu = 0.3
V0 = 0.04
rho = -0.5
S0 = 100.0
r = 0.02
d = 0.0
r_minus_d = r - d

# Leverage parameters (small coefficients for stability)
LEV_PARAMS = dict(a0=0.0, a1=0.0, a2=-0.1, a3=0.02)

# Simulation settings
T = 0.5
N_OUTER = 30         # outer paths
N_INNER = 500        # inner paths per outer (for conditional MC)
N_STEPS = 100        # time steps
N_X = 150            # PDE spatial grid
TAU_FRAC = 0.15      # start PDE after tau = TAU_FRAC * T

EVAL_TIME_FRACS = [0.5, 1.0]


def run_exp2(seed: int = 42) -> pd.DataFrame:
    """Run Experiment 2: LSRV transformed PDE vs. conditional MC benchmark."""
    dt = T / N_STEPS
    rng = np.random.default_rng(seed)

    print("\n" + "=" * 60)
    print("Exp 2: General LSRV — Transformed PDE vs. Conditional MC")
    print(f"  H={H}, rho={rho}, leverage={LEV_PARAMS}")
    print("=" * 60)

    # ── Leverage and Gamma functions ──────────────────────────────────────────
    L_func = make_leverage_func(S0, **LEV_PARAMS)
    Gamma_func = make_Gamma_func(rho, S0, **LEV_PARAMS)
    Gamma_prime_func = make_Gamma_prime_func(rho, S0, **LEV_PARAMS)
    Gamma_dprime_func = make_Gamma_dprime_func(rho, S0, **LEV_PARAMS)

    # x-grid for PDE (log-uniform is better for lognormal densities)
    x_min = S0 * 0.1
    x_max = S0 * 3.5
    x_grid = np.linspace(x_min, x_max, N_X)

    # ── Simulate N_OUTER common paths ─────────────────────────────────────────
    dZ = simulate_common_brownian(N_OUTER, N_STEPS, dt, rng)   # (N, n_steps)
    V = simulate_rough_heston_variance(N_OUTER, N_STEPS, dt, H, kappa, theta, nu, V0, dZ)

    all_records = []
    tau_idx = max(1, int(TAU_FRAC * N_STEPS))

    for path_i in range(N_OUTER):
        dZ_i = dZ[path_i]      # (n_steps,)
        V_i = V[path_i]        # (n_steps+1,)

        print(f"\n  [Outer path {path_i+1}/{N_OUTER}]")

        # ── Stochastic flow for this outer path ───────────────────────────────
        Phi, J, H_var = compute_stochastic_flow_euler(
            x_grid, dZ_i, V_i, Gamma_func, Gamma_prime_func, Gamma_dprime_func, dt
        )
        # Phi: (n_steps+1, Nx), J: (n_steps+1, Nx), H_var: (n_steps+1, Nx)

        # Verify J > 0 and Phi increasing at each time
        J_min = float(np.min(J))
        Phi_increasing = all(np.all(np.diff(Phi[k]) > 0) for k in range(0, N_STEPS+1, N_STEPS//5))
        print(f"    J_min={J_min:.4f}, Phi increasing: {Phi_increasing}")

        # ── Transformed PDE for this outer path ───────────────────────────────
        # Initialize at tau with mollified delta at x=S0
        tau_idx_use = tau_idx

        # Use initial condition from Phi map at tau: distribute mass around S0
        # Approximately: q_0(x) ≈ delta(x - S0), then at tau use a Gaussian approx
        sigma_init = 0.05 * S0
        q_init = np.exp(-0.5 * ((x_grid - S0) / sigma_init) ** 2)
        mass_init = np.trapz(q_init, x_grid)
        q_init /= mass_init  # normalize

        # For more accurate init at tau, solve PDE from 0 to tau
        q_curr = q_init.copy()
        for step in range(0, tau_idx_use):
            V_step = float(V_i[step])
            Phi_step = Phi[step]
            J_step = J[step]
            H_step = H_var[step]
            t_step = step * dt
            tD2_step, mu_step = compute_transformed_coefficients_at_step(
                x_grid, Phi_step, J_step, H_step, V_step, r_minus_d, rho, L_func, t_step
            )
            q_curr = solve_fokker_planck_step(q_curr, x_grid, mu_step, tD2_step, dt, theta=1.0)

        # Solve PDE from tau to each eval time
        eval_indices = [int(f * N_STEPS) for f in EVAL_TIME_FRACS]

        for eval_idx in eval_indices:
            if eval_idx <= tau_idx_use:
                continue
            t_eval = eval_idx * dt

            # Advance PDE from tau to eval_idx
            q_step = q_curr.copy()
            for step in range(tau_idx_use, eval_idx):
                V_step = float(V_i[step])
                Phi_step = Phi[step]
                J_step = J[step]
                H_step = H_var[step]
                t_step = step * dt
                tD2_step, mu_step = compute_transformed_coefficients_at_step(
                    x_grid, Phi_step, J_step, H_step, V_step, r_minus_d, rho, L_func, t_step
                )
                q_step = solve_fokker_planck_step(q_step, x_grid, mu_step, tD2_step, dt, theta=1.0)

            q_pde = q_step
            mass_q = mass_conservation_error(q_pde, x_grid)

            # ── Inverse coordinate: recover p_t(K) ───────────────────────────
            Phi_eval = Phi[eval_idx]    # (Nx,)
            J_eval = J[eval_idx]        # (Nx,)
            K_grid = np.linspace(x_min * 1.05, x_max * 0.95, 100)
            p_recovered = recover_p_from_q_general(K_grid, q_pde, J_eval, Phi_eval, x_grid)

            # ── Conditional MC benchmark ──────────────────────────────────────
            inner_rng = np.random.default_rng(seed + path_i * 1000 + eval_idx)
            S_inner = simulate_inner_spot_paths(
                M=N_INNER, n_steps=eval_idx, dt=dt,
                S0=S0, r_minus_d=r_minus_d,
                V_path=V_i[:eval_idx + 1],
                rho=rho, dZ_path=dZ_i[:eval_idx],
                leverage_func=L_func,
                f_func=f_sqrt,
                rng=inner_rng,
            )
            S_T = S_inner[:, eval_idx]  # terminal values
            mom = estimate_conditional_moments(S_T)
            p_mc = estimate_conditional_density_kde(S_T, K_grid)

            # ── Compare PDE p_t vs MC density ─────────────────────────────────
            valid = ~np.isnan(p_recovered)
            if np.sum(valid) > 10:
                l1_vs_mc = l1_error(
                    np.where(valid, p_recovered, 0),
                    np.where(valid, p_mc, 0),
                    K_grid
                )
                mass_p_rec = mass_conservation_error(p_recovered[valid], K_grid[valid])
            else:
                l1_vs_mc = float("nan")
                mass_p_rec = float("nan")

            # Conditional moments from PDE: E[S_t] = integral K * p_t(K) dK
            valid_idx = np.where(valid)[0]
            if len(valid_idx) > 5:
                mean_pde = float(np.trapz(K_grid[valid_idx] * p_recovered[valid_idx], K_grid[valid_idx]))
                mean_mc = mom["mean"]
            else:
                mean_pde = float("nan")
                mean_mc = mom["mean"]

            print(f"    t={t_eval:.2f}: mass_q={mass_q:.3e}, "
                  f"L1(p_pde vs p_mc)={l1_vs_mc:.3e}, "
                  f"mean_pde={mean_pde:.2f}, mean_mc={mean_mc:.2f}")

            all_records.append({
                "outer_path": path_i,
                "t": t_eval,
                "mass_err_q": mass_q,
                "l1_p_vs_mc": l1_vs_mc,
                "mass_err_p_rec": mass_p_rec,
                "mean_pde": mean_pde,
                "mean_mc": mean_mc,
                "std_mc": mom["std"],
                "J_min": J_min,
                "Phi_increasing": Phi_increasing,
            })

    results_df = pd.DataFrame(all_records)

    # ── Aggregated metrics ─────────────────────────────────────────────────────
    print("\n[Aggregated metrics across outer paths]")
    agg = results_df.groupby("t")[["mass_err_q", "l1_p_vs_mc", "mass_err_p_rec"]].agg(["mean", "std"])
    print(agg.to_string())

    # ── Save ───────────────────────────────────────────────────────────────────
    csv_path = RESULTS_DIR / "exp2_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\n→ Results saved: {csv_path.name}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    _plot_exp2(results_df)

    return results_df


def _plot_exp2(results_df: pd.DataFrame) -> None:
    """Generate summary plots for Experiment 2."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # L1 error vs. outer path
    ax = axes[0]
    for t_val, grp in results_df.groupby("t"):
        ax.plot(grp["outer_path"].values, grp["l1_p_vs_mc"].values,
                "o-", label=f"t={t_val:.2f}", alpha=0.7)
    ax.set_xlabel("Outer path index")
    ax.set_ylabel("L1(p_PDE, p_MC)")
    ax.set_title("Exp2: PDE vs. Conditional MC Density L1 Error")
    ax.legend()
    ax.set_yscale("log")

    # Mass conservation error
    ax = axes[1]
    for t_val, grp in results_df.groupby("t"):
        ax.plot(grp["outer_path"].values, grp["mass_err_q"].abs().values,
                "s-", label=f"t={t_val:.2f}", alpha=0.7)
    ax.set_xlabel("Outer path index")
    ax.set_ylabel("|mass error|")
    ax.set_title("Exp2: Mass Conservation Error (q_t)")
    ax.legend()
    ax.set_yscale("log")

    fig.tight_layout()
    plot_path = RESULTS_DIR / "exp2_pde_vs_mc.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"  → Plot saved: {plot_path.name}")


if __name__ == "__main__":
    run_exp2(seed=42)
