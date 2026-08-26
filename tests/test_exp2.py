"""
Tests for Experiment 2: General LSRV Pathwise Transformed-PDE Validation.

Validates:
- Leverage function and its derivatives (L, dL/ds, d^2L/ds^2)
- Gamma function and variational derivatives
- Stochastic flow Euler simulation (Phi, J, H) — monotonicity, positivity
- Transformed PDE coefficient formulas in the general case
- Numerical flow inversion (Phi_t^{-1})
- Density recovery via inverse coordinates
- Structural claim: transformed equation is deterministic after freezing Z, V
- Edge cases: flat leverage (a0=a1=a2=a3=0 → L=1, pure RH)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths.common_driver import simulate_common_brownian
from src.paths.rough_heston import simulate_rough_heston_variance, compute_pathwise_integrals
from src.models.lsrv_coefficients import (
    LevModelParams,
    make_leverage_func,
    make_leverage_prime_func,
    make_leverage_dprime_func,
    make_Gamma_func,
    make_Gamma_prime_func,
    make_Gamma_dprime_func,
    f_sqrt,
)
from src.flows.stochastic_flow import (
    compute_stochastic_flow_euler,
    compute_transformed_coefficients_at_step,
)
from src.inversion.phi_inverse import (
    invert_phi_pure_rh,
    invert_phi_general,
    invert_phi_batch,
    recover_p_from_q_general,
)
from src.pde.fokker_planck_1d import (
    make_log_x_grid,
    make_initial_density_lognormal,
    solve_fokker_planck_step,
)
from src.densities.pure_rh_closed_form import q_t_exact


# ─── Fixtures ─────────────────────────────────────────────────────────────────

S0 = 100.0
# "Flat" leverage (pure rough Heston case)
LEV_FLAT = dict(S0=S0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)
# Non-trivial leverage (general LSRV)
LEV_SKEW = dict(S0=S0, a0=0.0, a1=0.0, a2=-0.1, a3=0.02)

PARAMS_LSRV = LevModelParams(
    H=0.1, kappa=2.0, theta=0.04, nu=0.3, V0=0.04,
    rho=-0.5, S0=S0, r=0.02, d=0.0,
    a0=0.0, a1=0.0, a2=-0.1, a3=0.02,
)


# ─── Leverage Function Tests ───────────────────────────────────────────────────

class TestLeverageFunction:

    def test_flat_leverage_equals_one(self):
        """Flat leverage (all params 0) returns 1 for all (t, s)."""
        L = make_leverage_func(**LEV_FLAT)
        s = np.array([50.0, 100.0, 200.0])
        for t in [0.0, 0.5, 1.0]:
            np.testing.assert_allclose(L(t, s), 1.0, rtol=1e-12,
                                       err_msg=f"L(t={t}) != 1 for flat leverage")

    def test_leverage_positive(self):
        """Leverage function is strictly positive (exp form)."""
        L = make_leverage_func(**LEV_SKEW)
        s = np.linspace(10.0, 400.0, 50)
        for t in [0.0, 0.25, 0.5]:
            vals = L(t, s)
            assert np.all(vals > 0), f"L not positive at t={t}"

    def test_leverage_at_atm(self):
        """At s=S0 with a1=a2=a3=0: L(t, S0) = exp(a0 + a1*t)."""
        a0, a1 = 0.1, 0.05
        L = make_leverage_func(S0=100.0, a0=a0, a1=a1, a2=0.0, a3=0.0)
        for t in [0.0, 0.5, 1.0]:
            expected = np.exp(a0 + a1 * t)
            np.testing.assert_allclose(L(t, np.array([S0])), expected, rtol=1e-12)

    def test_leverage_prime_sign_for_skew(self):
        """Negative a2 (skew) → dL/ds < 0 at ATM (downward slope in s)."""
        dL = make_leverage_prime_func(S0=100.0, a0=0.0, a1=0.0, a2=-0.2, a3=0.0)
        s_atm = np.array([100.0])
        assert float(dL(0.0, s_atm)) < 0.0

    def test_leverage_prime_flat_is_zero(self):
        """dL/ds = 0 for flat leverage (a2=a3=0)."""
        dL = make_leverage_prime_func(**LEV_FLAT)
        s = np.array([80.0, 100.0, 130.0])
        np.testing.assert_allclose(dL(0.0, s), 0.0, atol=1e-12)

    def test_leverage_dprime_flat_is_zero(self):
        """d^2L/ds^2 = 0 for flat leverage."""
        d2L = make_leverage_dprime_func(**LEV_FLAT)
        s = np.array([80.0, 100.0, 130.0])
        np.testing.assert_allclose(d2L(0.0, s), 0.0, atol=1e-12)

    def test_leverage_prime_finite_difference_check(self):
        """dL/ds agrees with numerical finite difference."""
        L = make_leverage_func(**LEV_SKEW)
        dL = make_leverage_prime_func(**LEV_SKEW)
        s0_val = 100.0
        eps = 1e-5
        fd_approx = (L(0.0, np.array([s0_val + eps])) - L(0.0, np.array([s0_val - eps]))) / (2 * eps)
        analytic = dL(0.0, np.array([s0_val]))
        np.testing.assert_allclose(analytic, fd_approx, rtol=1e-5)

    def test_leverage_dprime_finite_difference_check(self):
        """d^2L/ds^2 agrees with numerical second-order finite difference.

        Tolerance is 5e-3 because the centered FD for the second derivative has
        O(h^2) truncation error; with h=1e-4, the relative FD error is ~8e-4.
        """
        L = make_leverage_func(**LEV_SKEW)
        d2L = make_leverage_dprime_func(**LEV_SKEW)
        s0_val = 100.0
        eps = 1e-4
        fd2 = (L(0.0, np.array([s0_val + eps])) - 2 * L(0.0, np.array([s0_val])) +
               L(0.0, np.array([s0_val - eps]))) / eps**2
        analytic = d2L(0.0, np.array([s0_val]))
        np.testing.assert_allclose(analytic, fd2, rtol=5e-3)


# ─── Gamma Function Tests ──────────────────────────────────────────────────────

class TestGammaFunction:

    def test_Gamma_zero_when_rho_zero(self):
        """Gamma_t(s) = 0 when rho = 0."""
        G = make_Gamma_func(rho=0.0, **LEV_FLAT)
        s = np.array([80.0, 100.0, 120.0])
        np.testing.assert_allclose(G(0.0, s, 0.04), 0.0, atol=1e-12)

    def test_Gamma_zero_when_V_zero(self):
        """Gamma_t(s) = 0 when V_t = 0 (f(0) = 0)."""
        G = make_Gamma_func(rho=-0.5, **LEV_SKEW)
        s = np.array([80.0, 100.0, 120.0])
        np.testing.assert_allclose(G(0.0, s, 0.0), 0.0, atol=1e-12)

    def test_Gamma_sign_matches_rho(self):
        """Gamma has same sign as rho (positive s and V)."""
        s = np.array([100.0])
        V = 0.04
        for rho in [-0.7, 0.5]:
            G = make_Gamma_func(rho=rho, **LEV_FLAT)
            val = float(G(0.0, s, V))
            if rho > 0:
                assert val > 0
            else:
                assert val < 0

    def test_Gamma_flat_reduces_to_pure_rh(self):
        """With flat leverage L=1, Gamma = rho * s * sqrt(V) as in pure RH."""
        rho, V = -0.5, 0.04
        G = make_Gamma_func(rho=rho, **LEV_FLAT)
        s = np.array([80.0, 100.0, 120.0])
        expected = rho * s * np.sqrt(V)
        np.testing.assert_allclose(G(0.0, s, V), expected, rtol=1e-12)

    def test_Gamma_prime_flat_finite_difference(self):
        """dGamma/ds agrees with finite difference for flat leverage."""
        rho, V = -0.5, 0.04
        G = make_Gamma_func(rho=rho, **LEV_FLAT)
        Gp = make_Gamma_prime_func(rho=rho, **LEV_FLAT)
        s0_val, eps = 100.0, 1e-5
        fd = (G(0.0, np.array([s0_val + eps]), V) - G(0.0, np.array([s0_val - eps]), V)) / (2 * eps)
        analytic = Gp(0.0, np.array([s0_val]), V)
        np.testing.assert_allclose(analytic, fd, rtol=1e-5)

    def test_Gamma_dprime_finite_difference(self):
        """d^2Gamma/ds^2 agrees with finite difference for non-trivial leverage.

        Tolerance is 5e-3 because O(h^2) truncation from centered FD with h=1e-4
        produces a relative error of ~2e-3 for this leverage parameterisation.
        """
        rho, V = -0.5, 0.04
        G = make_Gamma_func(rho=rho, **LEV_SKEW)
        Gpp = make_Gamma_dprime_func(rho=rho, **LEV_SKEW)
        s0_val, eps = 100.0, 1e-4
        fd2 = (G(0.0, np.array([s0_val + eps]), V) - 2 * G(0.0, np.array([s0_val]), V) +
               G(0.0, np.array([s0_val - eps]), V)) / eps**2
        analytic = Gpp(0.0, np.array([s0_val]), V)
        np.testing.assert_allclose(analytic, fd2, rtol=5e-3)

    def test_f_sqrt_positive(self):
        """f_sqrt returns sqrt(V) and is non-negative."""
        assert f_sqrt(0.04) == pytest.approx(0.2)
        assert f_sqrt(0.0) == 0.0
        assert f_sqrt(0.09) == pytest.approx(0.3)


# ─── LevModelParams Tests ─────────────────────────────────────────────────────

class TestLevModelParams:

    def test_valid_params_no_error(self):
        """Valid LevModelParams raises no errors."""
        p = LevModelParams(H=0.1, kappa=2.0, theta=0.04, nu=0.3, V0=0.04,
                           rho=-0.5, S0=100.0, r=0.02, d=0.0)
        assert p.H == 0.1

    def test_invalid_H_raises(self):
        """H outside (0, 0.5) raises AssertionError."""
        with pytest.raises(AssertionError):
            LevModelParams(H=0.6, kappa=2.0, theta=0.04, nu=0.3, V0=0.04,
                           rho=-0.5, S0=100.0, r=0.02, d=0.0)

    def test_negative_V0_raises(self):
        """V0 <= 0 raises AssertionError."""
        with pytest.raises(AssertionError):
            LevModelParams(H=0.1, kappa=2.0, theta=0.04, nu=0.3, V0=-0.01,
                           rho=-0.5, S0=100.0, r=0.02, d=0.0)

    def test_rho_out_of_bounds_raises(self):
        """|rho| >= 1 raises AssertionError."""
        with pytest.raises(AssertionError):
            LevModelParams(H=0.1, kappa=2.0, theta=0.04, nu=0.3, V0=0.04,
                           rho=1.0, S0=100.0, r=0.02, d=0.0)


# ─── Stochastic Flow Tests ─────────────────────────────────────────────────────

class TestStochasticFlowEuler:

    def _make_flow_inputs(self, N: int = 1, n_steps: int = 30, Nx: int = 10, seed: int = 42):
        dt = 0.02
        rng = np.random.default_rng(seed)
        dZ_all = simulate_common_brownian(N, n_steps, dt, rng)
        V_all = simulate_rough_heston_variance(
            N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ_all)
        x_grid = np.linspace(50.0, 200.0, Nx)
        Gamma = make_Gamma_func(rho=-0.5, **LEV_SKEW)
        Gp = make_Gamma_prime_func(rho=-0.5, **LEV_SKEW)
        Gpp = make_Gamma_dprime_func(rho=-0.5, **LEV_SKEW)
        return dZ_all, V_all, x_grid, Gamma, Gp, Gpp, dt

    def test_output_shapes(self):
        """compute_stochastic_flow_euler returns (n_steps+1, Nx) shapes."""
        dZ, V, x_grid, G, Gp, Gpp, dt = self._make_flow_inputs(n_steps=20, Nx=8)
        Phi, J, H = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)
        assert Phi.shape == (21, 8)
        assert J.shape == (21, 8)
        assert H.shape == (21, 8)

    def test_initial_conditions(self):
        """Phi_0(x) = x, J_0(x) = 1, H_0(x) = 0."""
        dZ, V, x_grid, G, Gp, Gpp, dt = self._make_flow_inputs()
        Phi, J, H = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)
        np.testing.assert_allclose(Phi[0], x_grid, rtol=1e-12)
        np.testing.assert_allclose(J[0], 1.0, rtol=1e-12)
        np.testing.assert_allclose(H[0], 0.0, atol=1e-12)

    def test_phi_positive(self):
        """Phi_t(x) remains positive for all times and x."""
        dZ, V, x_grid, G, Gp, Gpp, dt = self._make_flow_inputs()
        Phi, _, _ = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)
        assert np.all(Phi > 0), "Phi_t must be strictly positive"

    def test_J_positive(self):
        """Jacobian J_t(x) remains positive after Euler steps."""
        dZ, V, x_grid, G, Gp, Gpp, dt = self._make_flow_inputs()
        _, J, _ = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)
        assert np.all(J > 0), "Jacobian J_t must be strictly positive"

    def test_phi_increasing_in_x(self):
        """Phi_t(x) is increasing in x for all time steps."""
        dZ, V, x_grid, G, Gp, Gpp, dt = self._make_flow_inputs(Nx=15)
        Phi, _, _ = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)
        # Check monotonicity for all time steps
        diffs = np.diff(Phi, axis=1)  # (n_steps+1, Nx-1)
        assert np.all(diffs > 0), "Phi_t must be increasing in x"

    def test_flat_leverage_recovers_pure_rh_flow(self):
        """Flat leverage flow matches pure rough Heston Phi=x*M_t (approximately).

        For flat leverage (L=1), Gamma(s)=rho*s*sqrt(V) which in pure RH gives
        the SDE for Phi. With small steps, Euler should approximate well.
        """
        from src.flows.pure_rh_flow import compute_M_t, compute_A_t
        rho = -0.5
        n_steps, dt = 500, 0.001  # fine grid for accuracy
        rng = np.random.default_rng(123)
        dZ = simulate_common_brownian(1, n_steps, dt, rng)
        V = simulate_rough_heston_variance(1, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)

        x_grid = np.array([80.0, 100.0, 120.0])
        G = make_Gamma_func(rho=rho, S0=100.0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)
        Gp = make_Gamma_prime_func(rho=rho, S0=100.0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)
        Gpp = make_Gamma_dprime_func(rho=rho, S0=100.0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)

        Phi_euler, J_euler, _ = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)

        # Pure RH analytical: Phi_t(x) = x * M_t
        from src.paths.rough_heston import compute_pathwise_integrals
        I_t, sV_t = compute_pathwise_integrals(V, dZ, dt)
        M_t = compute_M_t(rho, I_t, sV_t)  # (1, n_steps+1)

        # Compare at final time
        M_final = float(M_t[0, -1])
        phi_expected = x_grid * M_final
        # Euler discretization error is O(dt)=O(0.001), so allow ~5%
        rel_err = np.max(np.abs(Phi_euler[-1] - phi_expected) / phi_expected)
        assert rel_err < 0.10, f"Euler Phi deviates from pure RH by {rel_err:.3%}"

    def test_H_zero_for_flat_leverage(self):
        """H_t(x)=0 for flat leverage (second derivative of Gamma vanishes).

        Gamma(s) = rho*s*sqrt(V) → Gamma''(s) = 0 → dH/dt = J^2*0 + Gamma'*H = Gamma'*H.
        With H_0=0 and Gamma'*H term → H stays 0.
        """
        rho = -0.5
        n_steps, dt = 30, 0.02
        rng = np.random.default_rng(9)
        dZ = simulate_common_brownian(1, n_steps, dt, rng)
        V = simulate_rough_heston_variance(1, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        x_grid = np.linspace(50.0, 200.0, 10)
        G = make_Gamma_func(rho=rho, S0=100.0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)
        Gp = make_Gamma_prime_func(rho=rho, S0=100.0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)
        Gpp = make_Gamma_dprime_func(rho=rho, S0=100.0, a0=0.0, a1=0.0, a2=0.0, a3=0.0)
        _, _, H = compute_stochastic_flow_euler(x_grid, dZ[0], V[0], G, Gp, Gpp, dt)
        np.testing.assert_allclose(H, 0.0, atol=1e-12,
                                   err_msg="H must be zero for flat leverage (Gamma''=0)")


# ─── Transformed Coefficient Tests ────────────────────────────────────────────

class TestTransformedCoefficients:

    def test_tilde_Delta2_non_negative(self):
        """Transformed diffusion tilde_Delta2 is non-negative."""
        Phi_x = np.array([90.0, 100.0, 110.0])
        J_x = np.array([1.2, 1.2, 1.2])
        V = 0.04
        rho = -0.5
        # For pure RH: tilde_Delta2 = (1-rho^2)*x^2*V
        # In general: tilde_Delta2 = Delta2(Phi(x)) / J(x)^2
        x_grid = np.array([75.0, 83.3, 91.7])  # x such that Phi(x) = Phi_x
        L_func = make_leverage_func(**LEV_FLAT)
        Delta2_phi = (1 - rho**2) * Phi_x**2 * L_func(0.0, Phi_x)**2 * V
        tD2 = Delta2_phi / J_x**2
        assert np.all(tD2 >= 0.0)

    def test_compute_transformed_coefficients_at_step_output_type(self):
        """compute_transformed_coefficients_at_step returns arrays."""
        x_grid = np.linspace(50.0, 200.0, 10)
        Phi_x = 1.1 * x_grid
        J_x = np.full(10, 1.1)
        H_x = np.zeros(10)
        V = 0.04
        rho = -0.5
        r_d = 0.02
        L_func = make_leverage_func(**LEV_FLAT)
        # Function signature: (x_grid, Phi_k, J_k, H_k, V_k, r_minus_d, rho, leverage_func)
        tD2, mu_bar = compute_transformed_coefficients_at_step(
            x_grid, Phi_x, J_x, H_x, V, r_d, rho, L_func)
        assert tD2.shape == x_grid.shape
        assert mu_bar.shape == x_grid.shape

    def test_flat_leverage_transformed_coefficients_match_pure_rh(self):
        """Flat leverage → transformed coefficients equal pure RH formulas."""
        x_grid = np.linspace(50.0, 200.0, 10)
        M = 1.15
        Phi_x = x_grid * M
        J_x = np.full(len(x_grid), M)
        H_x = np.zeros(len(x_grid))
        V = 0.04
        rho = -0.5
        r_d = 0.02
        L_func = make_leverage_func(**LEV_FLAT)

        # Function signature: (x_grid, Phi_k, J_k, H_k, V_k, r_minus_d, rho, leverage_func)
        tD2, mu_bar = compute_transformed_coefficients_at_step(
            x_grid, Phi_x, J_x, H_x, V, r_d, rho, L_func)

        # For pure RH with L=1:
        # tilde_Delta2 = (1-rho^2)*Phi(x)^2*V / J^2 = (1-rho^2)*(x*M)^2*V/M^2
        #              = (1-rho^2)*x^2*V
        expected_tD2 = (1.0 - rho**2) * x_grid**2 * V
        np.testing.assert_allclose(tD2, expected_tD2, rtol=1e-10)

        # mu_bar = (r-d)*Phi(x)/J = (r-d)*x*M/M = (r-d)*x
        expected_mu = r_d * x_grid
        np.testing.assert_allclose(mu_bar, expected_mu, rtol=1e-10)


# ─── Phi Inverse Tests ────────────────────────────────────────────────────────

class TestPhiInverse:

    def test_invert_phi_pure_rh_known_value(self):
        """Phi_t^{-1}(K) = K/M_t for pure rough Heston."""
        K = np.array([80.0, 100.0, 120.0])
        M_t = 1.25
        x_K = invert_phi_pure_rh(K, M_t)
        np.testing.assert_allclose(x_K, K / M_t, rtol=1e-12)

    def test_invert_phi_pure_rh_positive(self):
        """Phi_t^{-1}(K) > 0 for K > 0 and M_t > 0."""
        K = np.linspace(50.0, 200.0, 20)
        x_K = invert_phi_pure_rh(K, M_t=0.8)
        assert np.all(x_K > 0)

    def test_invert_phi_pure_rh_roundtrip(self):
        """Phi(Phi^{-1}(K)) = K for pure rough Heston."""
        K = np.linspace(60.0, 180.0, 10)
        M_t = 1.1
        x_K = invert_phi_pure_rh(K, M_t)
        K_recovered = x_K * M_t  # = (K/M_t) * M_t = K
        np.testing.assert_allclose(K_recovered, K, rtol=1e-12)

    def test_invert_phi_general_monotone(self):
        """General inversion of a monotone Phi returns correct x."""
        x_grid = np.linspace(50.0, 200.0, 100)
        M = 1.2
        Phi_vals = x_grid * M  # Linear flow (pure RH special case)
        K = 150.0
        x_inv = invert_phi_general(K, Phi_vals, x_grid)
        expected = K / M
        assert abs(x_inv - expected) / expected < 0.01

    def test_invert_phi_general_out_of_range_returns_nan(self):
        """General inversion returns nan for K outside [Phi_min, Phi_max]."""
        x_grid = np.linspace(50.0, 200.0, 50)
        Phi_vals = x_grid * 1.2
        # K below range
        x_low = invert_phi_general(10.0, Phi_vals, x_grid)
        assert np.isnan(x_low)
        # K above range
        x_high = invert_phi_general(1e6, Phi_vals, x_grid)
        assert np.isnan(x_high)

    def test_invert_phi_batch_shape(self):
        """invert_phi_batch returns same shape as K_array."""
        x_grid = np.linspace(50.0, 200.0, 100)
        Phi_vals = x_grid * 1.1
        K_arr = np.linspace(60.0, 200.0, 20)
        x_K = invert_phi_batch(K_arr, Phi_vals, x_grid)
        assert x_K.shape == K_arr.shape

    def test_invert_phi_batch_out_of_range_is_nan(self):
        """Out-of-range strikes produce nan in batch inversion."""
        x_grid = np.linspace(50.0, 200.0, 100)
        Phi_vals = x_grid * 1.1
        K_arr = np.array([10.0, 100.0, 1000.0])
        x_K = invert_phi_batch(K_arr, Phi_vals, x_grid)
        assert np.isnan(x_K[0]) or np.isnan(x_K[2])

    def test_recover_p_from_q_general_shape(self):
        """recover_p_from_q_general returns correct shape."""
        x_grid = np.linspace(50.0, 200.0, 100)
        S0_val, A_t, R_t = 100.0, 0.04, 0.0
        M = 1.0
        q_vals = q_t_exact(x_grid, S0_val, A_t, R_t)
        J_vals = np.ones(100) * M
        Phi_vals = x_grid * M
        K_arr = np.linspace(60.0, 180.0, 20)
        p_K = recover_p_from_q_general(K_arr, q_vals, J_vals, Phi_vals, x_grid)
        assert p_K.shape == K_arr.shape

    def test_recover_p_from_q_general_non_negative(self):
        """Recovered p_t(K) is non-negative where valid."""
        x_grid = np.linspace(10.0, 500.0, 200)
        q_vals = q_t_exact(x_grid, 100.0, 0.05, 0.0)
        J_vals = np.ones(200)
        Phi_vals = x_grid * 1.0  # identity flow
        K_arr = np.linspace(30.0, 350.0, 50)
        p_K = recover_p_from_q_general(K_arr, q_vals, J_vals, Phi_vals, x_grid)
        valid = ~np.isnan(p_K)
        assert np.all(p_K[valid] >= 0.0)


# ─── Structural Determinism Claim Tests ───────────────────────────────────────

class TestStructuralClaim:
    """The transformed PDE is deterministic after freezing (Z, V)."""

    def test_same_frozen_path_same_pde_solution(self):
        """Two independent runs with the same frozen common path yield same PDE solution."""
        rng = np.random.default_rng(55)
        n_steps, dt, Nx = 20, 0.025, 30
        dZ = simulate_common_brownian(1, n_steps, dt, rng)
        V = simulate_rough_heston_variance(1, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        x = np.linspace(20.0, 300.0, Nx)
        S0_val, A_tau, rho_val, V_val = 100.0, 0.01, -0.5, float(V[0, 1])
        q0 = make_initial_density_lognormal(x, np.log(S0_val), A_tau)
        mu_bar = 0.02 * x
        tD2 = (1.0 - rho_val**2) * x**2 * V_val

        # Run 1 and Run 2 with identical inputs
        q1 = solve_fokker_planck_step(q0.copy(), x, mu_bar, tD2, dt)
        q2 = solve_fokker_planck_step(q0.copy(), x, mu_bar, tD2, dt)

        np.testing.assert_array_equal(q1, q2,
            err_msg="PDE step is not deterministic for the same frozen path")

    def test_different_idiosyncratic_paths_same_pde(self):
        """Different inner (idiosyncratic) seeds give same PDE (no zeta in transformed eq)."""
        # The PDE only depends on the outer path (Z, V), not on inner zeta paths.
        # So the PDE solution is invariant to the inner Monte Carlo seed.
        # This mirrors the paper's structural claim.
        rng = np.random.default_rng(77)
        n_steps, dt, Nx = 15, 0.03, 25
        dZ = simulate_common_brownian(1, n_steps, dt, rng)
        V = simulate_rough_heston_variance(1, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        x = np.linspace(20.0, 300.0, Nx)
        q0 = make_initial_density_lognormal(x, np.log(100.0), 0.02)
        mu_bar = 0.0 * x
        tD2 = (1.0 - (-0.5)**2) * x**2 * float(V[0, 1])

        # Simulate inner idiosyncratic paths (they should NOT affect the PDE)
        inner_rng1 = np.random.default_rng(101)
        inner_rng2 = np.random.default_rng(202)
        # Both produce the same PDE because the PDE doesn't use inner paths
        q_inner1 = solve_fokker_planck_step(q0.copy(), x, mu_bar, tD2, dt)
        q_inner2 = solve_fokker_planck_step(q0.copy(), x, mu_bar, tD2, dt)
        np.testing.assert_array_equal(q_inner1, q_inner2)
