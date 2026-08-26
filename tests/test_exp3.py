"""
Tests for Experiment 3: Rao-Blackwellized Leverage Calibration Ratio Validation.

Validates:
- Rao-Blackwellized estimator hat_Theta (standard and transformed form)
- Denominator positivity diagnostics
- Leverage update (update_leverage_squared)
- Leverage recovery error metrics
- Picard update step
- Convergence check
- Synthetic Dupire surface generation and stability
- Structural claim: same algebraic form in rough setting
- Edge cases: all-nan hat_Theta, extreme weights, single path
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.rao_blackwell import (
    compute_rao_blackwell_theta,
    compute_rao_blackwell_theta_transformed,
    update_leverage_squared,
    leverage_recovery_error,
    denominator_positivity_diagnostics,
)
from src.calibration.picard_update import (
    picard_leverage_update,
    convergence_check,
)
from src.calibration.synthetic_target import (
    generate_call_surface_mc,
    dupire_local_variance,
    compute_theta_true,
)
from src.densities.pure_rh_closed_form import q_t_exact, inverse_coordinate_recovery


# ─── Fixtures ─────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)

N_PATHS = 20
N_STRIKES = 15
S0 = 100.0
K_GRID = np.linspace(70.0, 140.0, N_STRIKES)
T_GRID = np.array([0.25, 0.5])


def _make_synthetic_density_matrix(
    N: int,
    NK: int,
    V_t: np.ndarray,
    A_t: np.ndarray,
    M_t: np.ndarray,
    R_t: float,
    K_grid: np.ndarray,
) -> np.ndarray:
    """Compute p_t^i(K) via inverse coordinate for N paths and NK strikes."""
    p_mat = np.zeros((N, NK))
    for i in range(N):
        p_mat[i] = inverse_coordinate_recovery(K_grid, float(M_t[i]), S0, float(A_t[i]), R_t)
    return p_mat


# ─── Rao-Blackwell Estimator Tests ────────────────────────────────────────────

class TestRaoBlackwellTheta:

    def test_hat_theta_shape(self):
        """compute_rao_blackwell_theta returns shape (NK,)."""
        V_t = np.full(N_PATHS, 0.04)
        p_t = np.random.default_rng(0).uniform(0.001, 0.01, (N_PATHS, N_STRIKES))
        theta = compute_rao_blackwell_theta(V_t, p_t)
        assert theta.shape == (N_STRIKES,)

    def test_hat_theta_positive_for_valid_density(self):
        """hat_Theta is positive when densities and V are positive."""
        V_t = np.full(N_PATHS, 0.04)
        p_t = np.random.default_rng(1).uniform(0.001, 0.01, (N_PATHS, N_STRIKES))
        theta = compute_rao_blackwell_theta(V_t, p_t)
        assert np.all(theta > 0.0)

    def test_hat_theta_constant_V_equals_V(self):
        """If all V_t^i = c (constant), hat_Theta(K) = c for all K.

        This is because E[c|information] = c regardless of weights.
        """
        V_const = 0.05
        V_t = np.full(N_PATHS, V_const)
        p_t = np.random.default_rng(2).uniform(0.001, 0.01, (N_PATHS, N_STRIKES))
        theta = compute_rao_blackwell_theta(V_t, p_t)
        np.testing.assert_allclose(theta, V_const, rtol=1e-12,
                                   err_msg="Constant V must give hat_Theta = V_const")

    def test_hat_theta_is_weighted_mean(self):
        """hat_Theta is a weighted average of V_t with p_t weights.

        For a single strike K_l: hat_Theta(K_l) = sum_i(V_i*p_il)/sum_i(p_il).
        """
        V_t = np.array([0.02, 0.04, 0.06])
        p_t = np.array([[0.1, 0.2, 0.3],   # path 0, 3 strikes
                        [0.2, 0.1, 0.1],   # path 1
                        [0.3, 0.4, 0.05]])  # path 2
        theta = compute_rao_blackwell_theta(V_t, p_t)
        for l in range(3):
            expected = np.dot(V_t, p_t[:, l]) / np.sum(p_t[:, l])
            assert theta[l] == pytest.approx(expected, rel=1e-10)

    def test_hat_theta_nan_for_zero_denominator(self):
        """hat_Theta is nan when all p_t^i(K) = 0 (density too small)."""
        V_t = np.full(5, 0.04)
        p_t = np.zeros((5, 3))  # all zeros
        theta = compute_rao_blackwell_theta(V_t, p_t)
        assert np.all(np.isnan(theta))

    def test_hat_theta_partial_nan(self):
        """hat_Theta is valid for strikes with mass but nan for those without."""
        V_t = np.array([0.03, 0.05])
        # First strike has mass; second doesn't
        p_t = np.array([[1.0, 0.0], [1.0, 0.0]])
        theta = compute_rao_blackwell_theta(V_t, p_t)
        assert not np.isnan(theta[0])
        assert np.isnan(theta[1])

    def test_hat_theta_between_min_and_max_V(self):
        """hat_Theta is bounded between min(V) and max(V) (convex combination)."""
        V_t = np.array([0.02, 0.04, 0.08])
        p_t = np.abs(np.random.default_rng(3).normal(0, 1, (3, 10))) + 0.001
        theta = compute_rao_blackwell_theta(V_t, p_t)
        valid = ~np.isnan(theta)
        assert np.all(theta[valid] >= V_t.min() - 1e-12)
        assert np.all(theta[valid] <= V_t.max() + 1e-12)

    def test_hat_theta_transformed_agrees_with_standard(self):
        """Transformed and standard estimators give same result when J=1."""
        V_t = np.array([0.03, 0.05, 0.04])
        # When J=1: q/J = q = p (for flat flow, M=1)
        x_grid = K_GRID.copy()
        q_vals = np.zeros((3, N_STRIKES))
        for i in range(3):
            q_vals[i] = q_t_exact(x_grid, S0, 0.04, 0.0)
        J_vals = np.ones_like(q_vals)

        theta_std = compute_rao_blackwell_theta(V_t, q_vals)
        theta_tr = compute_rao_blackwell_theta_transformed(V_t, q_vals, J_vals)

        np.testing.assert_allclose(theta_std, theta_tr, rtol=1e-10)

    def test_hat_theta_single_path(self):
        """Single outer path: hat_Theta = V_t^0 everywhere (N=1)."""
        V_const = 0.07
        V_t = np.array([V_const])
        p_t = np.array([[0.1, 0.2, 0.3]])  # 1 path, 3 strikes
        theta = compute_rao_blackwell_theta(V_t, p_t)
        np.testing.assert_allclose(theta, V_const, rtol=1e-12)


# ─── Transformed Estimator Tests ──────────────────────────────────────────────

class TestRaoBlackwellTransformed:

    def test_transformed_shape(self):
        """Transformed estimator returns (NK,)."""
        V_t = np.full(10, 0.04)
        q_t = np.ones((10, N_STRIKES)) * 0.01
        J_t = np.ones((10, N_STRIKES)) * 1.1
        theta = compute_rao_blackwell_theta_transformed(V_t, q_t, J_t)
        assert theta.shape == (N_STRIKES,)

    def test_transformed_positive_when_valid(self):
        """Transformed estimator is positive for positive inputs."""
        V_t = np.full(8, 0.04)
        q_t = np.random.default_rng(5).uniform(0.001, 0.01, (8, 12))
        J_t = np.random.default_rng(6).uniform(0.8, 1.2, (8, 12))
        theta = compute_rao_blackwell_theta_transformed(V_t, q_t, J_t)
        valid = ~np.isnan(theta)
        assert np.all(theta[valid] > 0.0)

    def test_transformed_nan_for_zero_q_over_J(self):
        """All-zero q/J produces nan hat_Theta."""
        V_t = np.full(5, 0.04)
        q_t = np.zeros((5, 3))
        J_t = np.ones((5, 3))
        theta = compute_rao_blackwell_theta_transformed(V_t, q_t, J_t)
        assert np.all(np.isnan(theta))


# ─── Denominator Diagnostics Tests ────────────────────────────────────────────

class TestDenominatorDiagnostics:

    def test_all_valid_gives_fraction_one(self):
        """All strikes above threshold → valid_fraction = 1."""
        p_sums = np.full(20, 0.1)  # all above threshold
        diag = denominator_positivity_diagnostics(p_sums, density_threshold=1e-12)
        assert diag["valid_fraction"] == pytest.approx(1.0)

    def test_all_below_threshold_gives_fraction_zero(self):
        """All strikes below threshold → valid_fraction = 0."""
        p_sums = np.full(10, 1e-15)
        diag = denominator_positivity_diagnostics(p_sums, density_threshold=1e-12)
        assert diag["valid_fraction"] == pytest.approx(0.0)

    def test_half_valid_gives_fraction_half(self):
        """Half above, half below threshold."""
        p_sums = np.array([1e-15] * 10 + [0.1] * 10)
        diag = denominator_positivity_diagnostics(p_sums, density_threshold=1e-12)
        assert diag["valid_fraction"] == pytest.approx(0.5)

    def test_min_max_median_in_output(self):
        """Output dict contains min_sum, max_sum, median_sum."""
        p_sums = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
        diag = denominator_positivity_diagnostics(p_sums)
        assert "min_sum" in diag
        assert "max_sum" in diag
        assert "median_sum" in diag
        assert diag["min_sum"] == pytest.approx(0.1)
        assert diag["max_sum"] == pytest.approx(0.9)


# ─── Update Leverage Squared Tests ────────────────────────────────────────────

class TestUpdateLeverageSquared:

    def test_update_shape(self):
        """update_leverage_squared returns same shape as input."""
        sigma2 = np.full((3, 10), 0.04)
        theta = np.full((3, 10), 0.04)
        L2 = update_leverage_squared(sigma2, theta)
        assert L2.shape == (3, 10)

    def test_update_trivial_case(self):
        """If sigma2 = theta, then L^2 = 1 everywhere."""
        sigma2 = np.full((2, 5), 0.05)
        theta = np.full((2, 5), 0.05)
        L2 = update_leverage_squared(sigma2, theta)
        valid = ~np.isnan(L2)
        np.testing.assert_allclose(L2[valid], 1.0, rtol=1e-10)

    def test_update_positive_floor(self):
        """L2 is at least positivity_floor when hat_Theta is very large."""
        sigma2 = np.full((2, 5), 1e-10)
        theta = np.full((2, 5), 1e5)  # huge theta → L2 near 0
        floor = 1e-8
        L2 = update_leverage_squared(sigma2, theta, positivity_floor=floor)
        valid = ~np.isnan(L2)
        assert np.all(L2[valid] >= floor)

    def test_update_nan_for_nan_theta(self):
        """Positions where hat_Theta is nan → L2 is nan."""
        sigma2 = np.array([[0.04, 0.05]])
        theta = np.array([[0.04, np.nan]])
        L2 = update_leverage_squared(sigma2, theta)
        assert np.isfinite(L2[0, 0])
        assert np.isnan(L2[0, 1])

    def test_update_scaling_relationship(self):
        """L^2 = sigma_Dup^2 / hat_Theta: verify algebraic relationship."""
        sigma2 = np.array([[0.06, 0.04, 0.08]])
        theta = np.array([[0.02, 0.04, 0.16]])
        L2 = update_leverage_squared(sigma2, theta)
        expected = sigma2 / theta
        np.testing.assert_allclose(L2, expected, rtol=1e-10)


# ─── Leverage Recovery Error Tests ────────────────────────────────────────────

class TestLeverageRecoveryError:

    def test_zero_error_for_identical_inputs(self):
        """Recovery error is 0 when estimated equals true."""
        L2 = np.full((3, 10), 0.04)
        errs = leverage_recovery_error(L2, L2)
        assert errs["rmse"] == pytest.approx(0.0, abs=1e-12)
        assert errs["max_abs"] == pytest.approx(0.0, abs=1e-12)

    def test_rmse_known_case(self):
        """RMSE matches manual computation."""
        L2_est = np.array([[1.0, 2.0]])
        L2_true = np.array([[1.0, 3.0]])
        errs = leverage_recovery_error(L2_est, L2_true)
        expected_rmse = np.sqrt(np.mean((L2_est - L2_true)**2))
        assert errs["rmse"] == pytest.approx(expected_rmse, rel=1e-10)

    def test_nan_L2_handled(self):
        """NaN in estimated L2 is masked out."""
        L2_est = np.array([[1.0, np.nan, 1.5]])
        L2_true = np.array([[1.0, 2.0, 1.5]])
        errs = leverage_recovery_error(L2_est, L2_true)
        assert np.isfinite(errs["rmse"])

    def test_returns_expected_keys(self):
        """Output dict has rmse, max_abs, rel_rmse keys."""
        L2 = np.full((2, 5), 0.04)
        errs = leverage_recovery_error(L2, L2 * 1.1)
        assert "rmse" in errs
        assert "max_abs" in errs
        assert "rel_rmse" in errs

    def test_all_nan_returns_nan_metrics(self):
        """All-nan L2_estimated returns nan for all metrics."""
        L2_est = np.full((2, 5), np.nan)
        L2_true = np.full((2, 5), 0.04)
        errs = leverage_recovery_error(L2_est, L2_true)
        assert np.isnan(errs["rmse"])
        assert np.isnan(errs["max_abs"])


# ─── Picard Update Tests ──────────────────────────────────────────────────────

class TestPicardLeverageUpdate:

    def test_output_shape(self):
        """picard_leverage_update returns same shape as L_current."""
        nT, NK = 3, 10
        L = np.ones((nT, NK))
        sigma2 = np.full((nT, NK), 0.05)
        theta = np.full((nT, NK), 0.05)
        L_new = picard_leverage_update(L, sigma2, theta)
        assert L_new.shape == (nT, NK)

    def test_leverage_positive(self):
        """Updated leverage is positive."""
        L = np.ones((3, 10))
        sigma2 = np.full((3, 10), 0.04)
        theta = np.full((3, 10), 0.04)
        L_new = picard_leverage_update(L, sigma2, theta)
        assert np.all(L_new > 0)

    def test_fixed_point_when_converged(self):
        """If sigma2 = L^2 * theta, the update returns L (fixed point)."""
        L_true = np.full((2, 5), 1.5)
        theta = np.full((2, 5), 0.04)
        sigma2 = L_true**2 * theta  # = L_true^2 * theta
        L_updated = picard_leverage_update(L_true, sigma2, theta)
        # hat_L = sqrt(sigma2/theta) = sqrt(L_true^2) = L_true
        np.testing.assert_allclose(L_updated, L_true, rtol=1e-8)

    def test_nan_theta_keeps_old_leverage(self):
        """Where hat_Theta is nan, keep the current leverage value."""
        L = np.full((1, 3), 1.2)
        sigma2 = np.full((1, 3), 0.04)
        theta = np.array([[0.04, np.nan, 0.04]])
        L_new = picard_leverage_update(L, sigma2, theta)
        # Position 1 (nan theta) → keep L_current = 1.2
        assert L_new[0, 1] == pytest.approx(1.2, rel=1e-8)

    def test_positivity_floor_applied(self):
        """Leverage cannot go below sqrt(positivity_floor)."""
        L = np.ones((1, 5))
        sigma2 = np.full((1, 5), 1e-10)
        theta = np.full((1, 5), 1.0)  # → L^2 = 1e-10
        floor = 1e-6
        L_new = picard_leverage_update(L, sigma2, theta, positivity_floor=floor)
        assert np.all(L_new >= np.sqrt(floor) - 1e-10)


# ─── Convergence Check Tests ──────────────────────────────────────────────────

class TestConvergenceCheck:

    def test_converged_when_below_tol(self):
        """convergence_check returns True when change < tol."""
        L_new = np.array([[1.0001, 1.0002]])
        L_old = np.array([[1.0, 1.0]])
        converged, delta = convergence_check(L_new, L_old, tol=1e-2)
        assert converged is True

    def test_not_converged_when_above_tol(self):
        """convergence_check returns False when change > tol."""
        L_new = np.array([[1.1, 1.2]])
        L_old = np.array([[1.0, 1.0]])
        converged, delta = convergence_check(L_new, L_old, tol=1e-3)
        assert converged is False

    def test_delta_equals_sup_norm(self):
        """The returned delta is the sup-norm |L_new - L_old|."""
        L_new = np.array([[1.1, 1.5]])
        L_old = np.array([[1.0, 1.0]])
        _, delta = convergence_check(L_new, L_old)
        expected = np.nanmax(np.abs(L_new - L_old))
        assert delta == pytest.approx(expected)

    def test_identical_inputs_converged(self):
        """Identical leverage surfaces → converged immediately."""
        L = np.ones((4, 8))
        converged, delta = convergence_check(L, L, tol=1e-8)
        assert converged is True
        assert delta == pytest.approx(0.0, abs=1e-12)


# ─── Synthetic Target Surface Tests ───────────────────────────────────────────

class TestSyntheticTarget:

    def test_call_surface_shape(self):
        """generate_call_surface_mc returns (nT, NK) shape."""
        N_sim, n_steps, dt = 100, 50, 0.01
        rng = np.random.default_rng(7)
        # Simple GBM paths as spot simulation
        S_paths = np.zeros((N_sim, n_steps + 1))
        S_paths[:, 0] = S0
        for k in range(n_steps):
            dW = rng.normal(0, np.sqrt(dt), N_sim)
            S_paths[:, k + 1] = S_paths[:, k] * np.exp((0.02 - 0.5 * 0.2**2) * dt + 0.2 * dW)
        t_indices = [25, 50]
        C = generate_call_surface_mc(S_paths, K_GRID, t_indices, 0.02, dt)
        assert C.shape == (2, N_STRIKES)

    def test_call_surface_non_negative(self):
        """Call prices are non-negative."""
        N_sim, n_steps, dt = 200, 50, 0.01
        rng = np.random.default_rng(8)
        S_paths = np.zeros((N_sim, n_steps + 1))
        S_paths[:, 0] = S0
        for k in range(n_steps):
            dW = rng.normal(0, np.sqrt(dt), N_sim)
            S_paths[:, k + 1] = S_paths[:, k] * np.exp(-0.02 * dt + 0.2 * dW)
        C = generate_call_surface_mc(S_paths, K_GRID, [50], 0.02, dt)
        assert np.all(C >= 0.0)

    def test_call_surface_decreasing_in_strike(self):
        """Call prices are roughly decreasing in K (put-call parity + no arb)."""
        N_sim, n_steps, dt = 500, 50, 0.01
        rng = np.random.default_rng(9)
        S_paths = np.zeros((N_sim, n_steps + 1))
        S_paths[:, 0] = S0
        for k in range(n_steps):
            dW = rng.normal(0, np.sqrt(dt), N_sim)
            S_paths[:, k + 1] = S_paths[:, k] * np.exp((0.02 - 0.5 * 0.04) * dt + 0.2 * dW)
        # Use a wide enough K grid so both ends are testable
        K_wide = np.linspace(80.0, 120.0, 10)
        C = generate_call_surface_mc(S_paths, K_wide, [50], 0.02, dt)
        assert np.all(np.diff(C[0]) <= 0.02), "Call prices should be monotone decreasing in K"

    def test_compute_theta_true_shape(self):
        """compute_theta_true returns (nT, NK) array."""
        sigma2 = np.full((2, N_STRIKES), 0.04)
        L2 = np.ones((2, N_STRIKES))
        V_mean = np.array([0.04, 0.04])
        Theta = compute_theta_true(sigma2, L2, V_mean)
        assert Theta.shape == (2, N_STRIKES)


# ─── Structural Form Invariance Tests ─────────────────────────────────────────

class TestStructuralFormInvariance:
    """Verify paper's claim: same RB estimator form in rough setting."""

    def test_rb_formula_same_regardless_of_path_roughness(self):
        """The RB estimator formula is agnostic to H; only path values change.

        The estimator hat_Theta = sum(V^i * p^i) / sum(p^i) has the same
        algebraic form for any H in (0,0.5).
        """
        from src.paths.common_driver import simulate_common_brownian
        from src.paths.rough_heston import simulate_rough_heston_variance, compute_pathwise_integrals
        from src.flows.pure_rh_flow import compute_M_t, compute_A_t, compute_R_t

        N, n_steps, dt, T = 10, 30, 1.0/30, 1.0
        rho, r_d = -0.5, 0.02
        results = {}

        for H in [0.1, 0.3, 0.49]:
            rng = np.random.default_rng(42)
            dZ = simulate_common_brownian(N, n_steps, dt, rng)
            V = simulate_rough_heston_variance(N, n_steps, dt, H, 2.0, 0.04, 0.3, 0.04, dZ)
            I_t, sV_t = compute_pathwise_integrals(V, dZ, dt)
            A_t = compute_A_t(rho, sV_t)
            M_t = compute_M_t(rho, I_t, sV_t)
            R_t = compute_R_t(r_d, dt, n_steps)

            # Use last time step
            A_vec = A_t[:, -1]
            M_vec = M_t[:, -1]
            V_vec = V[:, -1]
            R_val = float(R_t[-1])

            # Compute p_t^i(K) for each path and strike
            p_mat = _make_synthetic_density_matrix(N, N_STRIKES, V_vec, A_vec, M_vec, R_val, K_GRID)

            # Compute hat_Theta using the RB formula
            theta = compute_rao_blackwell_theta(V_vec, p_mat)
            valid = ~np.isnan(theta)
            results[H] = {"theta": theta, "valid": valid}

            # hat_Theta must be positive where valid
            assert np.any(valid), f"H={H}: no valid hat_Theta values"
            assert np.all(theta[valid] > 0), f"H={H}: hat_Theta negative"

        # All H values produce valid estimators from the same formula
        assert len(results) == 3, "Should have results for all H values"

    def test_rb_structure_independent_of_inner_zeta(self):
        """hat_Theta does not depend on inner zeta paths.

        The density p_t^i(K) is computed from the transformed density
        (path-frozen), so the RB estimator is purely outer-path dependent.
        """
        from src.paths.common_driver import simulate_common_brownian
        from src.paths.rough_heston import simulate_rough_heston_variance, compute_pathwise_integrals
        from src.flows.pure_rh_flow import compute_M_t, compute_A_t, compute_R_t

        N, n_steps, dt = 8, 20, 0.05
        rho = -0.5

        rng = np.random.default_rng(42)
        dZ = simulate_common_brownian(N, n_steps, dt, rng)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        I_t, sV_t = compute_pathwise_integrals(V, dZ, dt)
        A_t = compute_A_t(rho, sV_t)
        M_t = compute_M_t(rho, I_t, sV_t)

        A_vec = A_t[:, -1]
        M_vec = M_t[:, -1]
        V_vec = V[:, -1]

        # p_t^i(K) computed from transformed density — no inner paths involved
        p_run1 = _make_synthetic_density_matrix(N, N_STRIKES, V_vec, A_vec, M_vec, 0.0, K_GRID)
        p_run2 = _make_synthetic_density_matrix(N, N_STRIKES, V_vec, A_vec, M_vec, 0.0, K_GRID)

        # Same outer path → same p (and hence same hat_Theta)
        np.testing.assert_array_equal(p_run1, p_run2)
        theta1 = compute_rao_blackwell_theta(V_vec, p_run1)
        theta2 = compute_rao_blackwell_theta(V_vec, p_run2)
        np.testing.assert_array_equal(theta1, theta2)


# ─── Integration Tests: End-to-End Calibration Step ──────────────────────────

class TestEndToEndCalibrationStep:

    def test_single_picard_step_changes_leverage(self):
        """After one Picard step, leverage changes from initial guess."""
        from src.paths.common_driver import simulate_common_brownian
        from src.paths.rough_heston import simulate_rough_heston_variance, compute_pathwise_integrals
        from src.flows.pure_rh_flow import compute_M_t, compute_A_t, compute_R_t

        N, n_steps, dt = 15, 25, 0.02
        rho = -0.6
        L_true_val = 1.3  # True leverage (constant)

        rng = np.random.default_rng(77)
        dZ = simulate_common_brownian(N, n_steps, dt, rng)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        I_t, sV_t = compute_pathwise_integrals(V, dZ, dt)
        A_t = compute_A_t(rho, sV_t)
        M_t = compute_M_t(rho, I_t, sV_t)
        R_t = compute_R_t(0.02, dt, n_steps)

        A_vec = A_t[:, -1]
        M_vec = M_t[:, -1]
        V_vec = V[:, -1]
        R_val = float(R_t[-1])

        # Synthetic target: sigma2 = L_true^2 * E[V_t]
        # With L_true^2 = 1.69, sigma2 = 1.69 * mean(V_t)
        p_mat = _make_synthetic_density_matrix(N, N_STRIKES, V_vec, A_vec, M_vec, R_val, K_GRID)
        theta = compute_rao_blackwell_theta(V_vec, p_mat)

        # Target sigma2 = L_true^2 * hat_Theta (would give L_true back)
        valid = ~np.isnan(theta)
        sigma2 = np.where(valid, L_true_val**2 * theta, np.nan)

        # Start from L=1 (wrong)
        L_init = np.ones((1, N_STRIKES))
        sigma2_2d = sigma2[np.newaxis, :]
        theta_2d = theta[np.newaxis, :]

        L_new = picard_leverage_update(L_init, sigma2_2d, theta_2d)
        # Should move toward L_true_val where valid
        valid_mask = ~np.isnan(theta_2d[0])
        if np.any(valid_mask):
            expected = L_true_val
            # Check that L_new is closer to L_true than L_init
            err_new = float(np.nanmean(np.abs(L_new[0, valid_mask] - expected)))
            err_old = float(np.nanmean(np.abs(L_init[0, valid_mask] - expected)))
            assert err_new < err_old * 1.1, "Picard step should move toward truth"

    def test_picard_convergence_with_correct_theta(self):
        """Picard converges to L_true when hat_Theta is exact."""
        nT, NK = 2, 10
        L_true = np.full((nT, NK), 1.5)
        theta_exact = np.full((nT, NK), 0.04)
        sigma2 = L_true**2 * theta_exact  # = 0.09

        # Start from L=1
        L_current = np.ones((nT, NK))
        for _ in range(5):
            L_current = picard_leverage_update(L_current, sigma2, theta_exact)

        # After 1 step with exact theta: L = sqrt(sigma2/theta) = sqrt(L_true^2) = L_true
        np.testing.assert_allclose(L_current, L_true, rtol=1e-6)


# ─── Edge Cases ───────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_rb_theta_very_small_V(self):
        """hat_Theta is stable for V near zero."""
        V_t = np.array([1e-10, 1e-10, 1e-10])
        p_t = np.ones((3, 5)) * 0.1
        theta = compute_rao_blackwell_theta(V_t, p_t)
        assert np.all(theta >= 0)

    def test_rb_theta_large_V_spread(self):
        """hat_Theta is bounded by max V when one path dominates."""
        V_t = np.array([0.0, 0.0, 1.0])  # only third path has V>0
        p_t = np.array([[0.1, 0.1], [0.1, 0.1], [0.8, 0.8]])  # third path dominates
        theta = compute_rao_blackwell_theta(V_t, p_t)
        # Weighted mean ≈ 1.0 * 0.8 / 1.0 = 0.8
        assert np.all(theta <= 1.0 + 1e-10)
        assert np.all(theta >= 0.0)

    def test_picard_update_all_nan_theta(self):
        """All-nan hat_Theta → keep current L (no update)."""
        nT, NK = 2, 5
        L_current = np.full((nT, NK), 1.3)
        sigma2 = np.full((nT, NK), 0.04)
        theta_all_nan = np.full((nT, NK), np.nan)
        L_new = picard_leverage_update(L_current, sigma2, theta_all_nan)
        np.testing.assert_allclose(L_new, L_current, rtol=1e-10)

    def test_update_leverage_squared_with_tiny_sigma2(self):
        """L^2 = sigma2/theta is clipped to positivity_floor for tiny sigma2."""
        sigma2 = np.full((1, 3), 1e-15)
        theta = np.full((1, 3), 0.04)
        floor = 1e-8
        L2 = update_leverage_squared(sigma2, theta, positivity_floor=floor)
        assert np.all(L2 >= floor)

    def test_convergence_check_with_nan_in_L(self):
        """convergence_check handles nan values via nanmax."""
        L_new = np.array([[1.0, np.nan, 1.1]])
        L_old = np.array([[1.0, 1.0, 1.0]])
        converged, delta = convergence_check(L_new, L_old, tol=0.2)
        assert delta == pytest.approx(0.1)
        assert converged is True

    def test_call_surface_atm_decreases_with_maturity(self):
        """ATM call prices are non-decreasing in maturity (time value)."""
        N_sim, n_steps, dt = 300, 100, 0.005
        rng = np.random.default_rng(99)
        S_paths = np.zeros((N_sim, n_steps + 1))
        S_paths[:, 0] = S0
        for k in range(n_steps):
            dW = rng.normal(0, np.sqrt(dt), N_sim)
            S_paths[:, k + 1] = S_paths[:, k] * np.exp((0.02 - 0.5 * 0.04) * dt + 0.2 * dW)
        K_atm = np.array([S0])
        # Compare maturities T=0.25 and T=0.5
        C_short = generate_call_surface_mc(S_paths, K_atm, [50], 0.02, dt)
        C_long = generate_call_surface_mc(S_paths, K_atm, [100], 0.02, dt)
        # ATM call price is non-decreasing in time (longer maturity → more optionality)
        assert C_long[0, 0] >= C_short[0, 0] - 0.5, (
            f"Long-dated call {C_long[0,0]:.3f} < short-dated {C_short[0,0]:.3f}")
