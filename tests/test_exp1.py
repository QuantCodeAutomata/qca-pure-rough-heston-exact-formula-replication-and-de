"""
Tests for Experiment 1: Pure Rough Heston Exact-Formula Replication.

Validates:
- Brownian driver and variance path simulation
- Stochastic flow algebraic identities (Phi, J, H)
- Pathwise integrals (I_t, scriptV_t, A_t, M_t, R_t)
- Transformed PDE coefficients
- Closed-form density formulas (eqs. 38 and 39)
- Inverse-coordinate recovery identity
- Mass conservation and positivity
- rho=0 sanity check (Phi_t(x)=x, q_t=p_t)
- PDE solver step validity
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths.common_driver import (
    simulate_brownian_increments,
    simulate_common_brownian,
    compute_stochastic_integral,
    compute_riemann_integral,
)
from src.paths.rough_heston import (
    simulate_rough_heston_variance,
    compute_pathwise_integrals,
    _volterra_kernel_weights,
)
from src.flows.pure_rh_flow import (
    compute_M_t,
    compute_log_M_t,
    compute_R_t,
    compute_A_t,
    stochastic_flow_phi,
    stochastic_flow_jacobian,
    stochastic_flow_H,
    compute_transformed_coefficients_pure_rh,
)
from src.densities.pure_rh_closed_form import (
    q_t_exact,
    p_t_exact,
    inverse_coordinate_recovery,
    q_t_logspace,
)
from src.pde.fokker_planck_1d import (
    build_fp_matrix,
    solve_fokker_planck_step,
    make_initial_density_lognormal,
    make_log_x_grid,
)
from src.validation.metrics import (
    l1_error,
    relative_l2_error,
    max_pointwise_error,
    mass_conservation_error,
    mc_confidence_interval,
    positivity_fraction,
    algebraic_identity_error,
    coefficient_identity_error,
    compute_density_errors,
)

# ─── Fixtures ────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)

PARAMS = {
    "H": 0.1,
    "kappa": 2.0,
    "theta": 0.04,
    "nu": 0.3,
    "V0": 0.04,
    "rho": -0.7,
    "S0": 100.0,
    "r": 0.02,
    "d": 0.0,
    "T": 0.5,
    "n_steps": 50,
    "N": 5,
}


def _make_paths(params: dict, seed: int = 42) -> dict:
    """Generate all synthetic paths for a parameter set."""
    rng = np.random.default_rng(seed)
    N, n_steps = params["N"], params["n_steps"]
    T, dt = params["T"], params["T"] / params["n_steps"]
    dZ = simulate_common_brownian(N, n_steps, dt, rng)
    V = simulate_rough_heston_variance(
        N, n_steps, dt,
        params["H"], params["kappa"], params["theta"], params["nu"], params["V0"],
        dZ,
    )
    I_t, scriptV_t = compute_pathwise_integrals(V, dZ, dt)
    A_t = compute_A_t(params["rho"], scriptV_t)
    M_t = compute_M_t(params["rho"], I_t, scriptV_t)
    R_t = compute_R_t(params["r"] - params["d"], dt, n_steps)
    return {"dZ": dZ, "V": V, "I_t": I_t, "scriptV_t": scriptV_t,
            "A_t": A_t, "M_t": M_t, "R_t": R_t, "dt": dt}


# ─── Brownian Driver Tests ────────────────────────────────────────────────────

class TestBrownianDriver:

    def test_increments_shape(self):
        """simulate_brownian_increments returns correct shape."""
        dZ = simulate_brownian_increments(N=10, n_steps=100, dt=0.01, rng=RNG)
        assert dZ.shape == (10, 100)

    def test_increments_variance(self):
        """Brownian increments dZ have variance approximately dt."""
        dt = 0.01
        dZ = simulate_brownian_increments(N=5000, n_steps=1, dt=dt,
                                          rng=np.random.default_rng(0))
        var_empirical = float(np.var(dZ))
        assert abs(var_empirical - dt) / dt < 0.05, (
            f"Variance {var_empirical:.4f} deviates too much from dt={dt}")

    def test_increments_zero_mean(self):
        """Brownian increments have mean approximately zero."""
        dZ = simulate_brownian_increments(N=5000, n_steps=1, dt=0.01,
                                          rng=np.random.default_rng(1))
        assert abs(float(np.mean(dZ))) < 5e-3

    def test_simulate_common_brownian_alias(self):
        """simulate_common_brownian is an alias of simulate_brownian_increments."""
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        dZ1 = simulate_brownian_increments(4, 10, 0.1, rng1)
        dZ2 = simulate_common_brownian(4, 10, 0.1, rng2)
        np.testing.assert_array_equal(dZ1, dZ2)

    def test_stochastic_integral_zero_at_t0(self):
        """Stochastic integral starts at zero."""
        dZ = np.ones((3, 5)) * 0.1
        integrand = np.ones((3, 5))
        I = compute_stochastic_integral(integrand, dZ)
        np.testing.assert_array_equal(I[:, 0], 0.0)

    def test_riemann_integral_zero_at_t0(self):
        """Riemann integral starts at zero."""
        f = np.ones((3, 6))
        R = compute_riemann_integral(f, dt=0.1)
        np.testing.assert_array_equal(R[:, 0], 0.0)

    def test_riemann_integral_constant_function(self):
        """Riemann integral of constant c over [0, T] = c*T."""
        n_steps, dt, c = 100, 0.01, 3.0
        T = n_steps * dt
        f = np.full((1, n_steps + 1), c)
        R = compute_riemann_integral(f, dt)
        # Terminal value should be c*T
        assert abs(float(R[0, -1]) - c * T) < 1e-10


# ─── Rough Heston Variance Tests ─────────────────────────────────────────────

class TestRoughHestonVariance:

    def test_output_shape(self):
        """simulate_rough_heston_variance returns (N, n_steps+1) shape."""
        N, n_steps, dt = 4, 20, 0.05
        dZ = simulate_brownian_increments(N, n_steps, dt, RNG)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        assert V.shape == (N, n_steps + 1)

    def test_initial_value(self):
        """V[:, 0] == V0 for all paths."""
        N, n_steps, dt, V0 = 5, 10, 0.1, 0.09
        dZ = simulate_brownian_increments(N, n_steps, dt, RNG)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, V0, dZ)
        np.testing.assert_allclose(V[:, 0], V0)

    def test_non_negative(self):
        """V remains non-negative (positivity preservation)."""
        N, n_steps, dt = 10, 50, 0.01
        dZ = simulate_brownian_increments(N, n_steps, dt, np.random.default_rng(7))
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.5, 0.04, dZ)
        assert np.all(V >= 0.0), "V must remain non-negative"

    def test_volterra_kernel_positive(self):
        """Kernel weights are positive."""
        w = _volterra_kernel_weights(H=0.1, n_steps=20, dt=0.05)
        assert np.all(w > 0)

    def test_volterra_kernel_shape(self):
        """Kernel has correct length."""
        n_steps = 15
        w = _volterra_kernel_weights(H=0.2, n_steps=n_steps, dt=0.1)
        assert w.shape == (n_steps,)

    def test_pathwise_integrals_shapes(self):
        """compute_pathwise_integrals returns (N, n_steps+1) arrays."""
        N, n_steps, dt = 3, 20, 0.05
        dZ = simulate_brownian_increments(N, n_steps, dt, RNG)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        I_t, scriptV_t = compute_pathwise_integrals(V, dZ, dt)
        assert I_t.shape == (N, n_steps + 1)
        assert scriptV_t.shape == (N, n_steps + 1)

    def test_pathwise_integrals_zero_at_origin(self):
        """I_t[:, 0] == 0 and scriptV_t[:, 0] == 0."""
        N, n_steps, dt = 4, 10, 0.1
        dZ = simulate_brownian_increments(N, n_steps, dt, RNG)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        I_t, scriptV_t = compute_pathwise_integrals(V, dZ, dt)
        np.testing.assert_array_equal(I_t[:, 0], 0.0)
        np.testing.assert_array_equal(scriptV_t[:, 0], 0.0)

    def test_scriptV_t_non_decreasing(self):
        """scriptV_t is non-decreasing in t since V>=0."""
        N, n_steps, dt = 4, 20, 0.05
        dZ = simulate_brownian_increments(N, n_steps, dt, RNG)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        _, scriptV_t = compute_pathwise_integrals(V, dZ, dt)
        diffs = np.diff(scriptV_t, axis=1)
        assert np.all(diffs >= -1e-12), "scriptV_t must be non-decreasing"


# ─── Pure RH Flow Algebraic Identity Tests ───────────────────────────────────

class TestPureRHFlow:

    def test_M_t_initial_value_is_one(self):
        """M_t[:, 0] = 1 since I_0 = scriptV_0 = 0."""
        paths = _make_paths(PARAMS)
        M_t = paths["M_t"]
        np.testing.assert_allclose(M_t[:, 0], 1.0, rtol=1e-12)

    def test_M_t_positive(self):
        """M_t > 0 everywhere (exponential)."""
        paths = _make_paths(PARAMS)
        assert np.all(paths["M_t"] > 0), "M_t must be strictly positive"

    def test_A_t_zero_at_origin(self):
        """A_t[:, 0] = 0 since scriptV_0 = 0."""
        paths = _make_paths(PARAMS)
        np.testing.assert_array_equal(paths["A_t"][:, 0], 0.0)

    def test_A_t_non_negative(self):
        """A_t = (1-rho^2)*scriptV_t >= 0."""
        paths = _make_paths(PARAMS)
        assert np.all(paths["A_t"] >= 0.0)

    def test_R_t_zero_at_origin(self):
        """R_t starts at 0."""
        dt = PARAMS["T"] / PARAMS["n_steps"]
        R_t = compute_R_t(PARAMS["r"] - PARAMS["d"], dt, PARAMS["n_steps"])
        assert R_t[0] == 0.0

    def test_R_t_constant_rate(self):
        """R_t = (r-d)*t for constant rate."""
        n_steps, dt, r_d = 100, 0.01, 0.05
        T = n_steps * dt
        R_t = compute_R_t(r_d, dt, n_steps)
        t_grid = np.arange(n_steps + 1) * dt
        np.testing.assert_allclose(R_t, r_d * t_grid, rtol=1e-12)

    def test_phi_identity_Phi_equals_x_times_M(self):
        """Phi_t(x) = x * M_t for all x and t — pure RH algebraic identity."""
        paths = _make_paths(PARAMS)
        x_grid = np.array([80.0, 100.0, 120.0])
        M_t = paths["M_t"]
        Phi = stochastic_flow_phi(x_grid, M_t)
        # Phi[i, t, j] == x_grid[j] * M_t[i, t]
        for j, xj in enumerate(x_grid):
            expected = xj * M_t
            np.testing.assert_allclose(Phi[:, :, j], expected, rtol=1e-12,
                                       err_msg=f"Phi identity failed for x={xj}")

    def test_jacobian_identity_J_equals_M(self):
        """J_t(x) = M_t for all x — Jacobian is constant in x."""
        paths = _make_paths(PARAMS)
        Nx = 10
        J = stochastic_flow_jacobian(paths["M_t"], Nx)
        for j in range(Nx):
            np.testing.assert_allclose(J[:, :, j], paths["M_t"], rtol=1e-12)

    def test_H_is_zero(self):
        """H_t(x) = 0 everywhere — structural claim of paper."""
        paths = _make_paths(PARAMS)
        Nx = 10
        H = stochastic_flow_H(paths["M_t"], Nx)
        np.testing.assert_array_equal(H, 0.0)

    def test_phi_increasing_in_x(self):
        """Phi_t(x) is strictly increasing in x for M_t > 0."""
        paths = _make_paths(PARAMS)
        x_grid = np.linspace(50.0, 200.0, 20)
        M_t = paths["M_t"]
        Phi = stochastic_flow_phi(x_grid, M_t)
        diffs = np.diff(Phi, axis=2)  # differences along x-axis
        assert np.all(diffs > 0), "Phi must be strictly increasing in x"

    def test_phi_maps_positive_to_positive(self):
        """Phi_t(x) > 0 for x > 0."""
        paths = _make_paths(PARAMS)
        x_grid = np.linspace(1.0, 300.0, 30)
        Phi = stochastic_flow_phi(x_grid, paths["M_t"])
        assert np.all(Phi > 0), "Phi must map positive x to positive values"

    def test_transformed_coefficients_pure_rh(self):
        """tilde_Delta2 = (1-rho^2)*x^2*V_t and mu_bar = (r-d)*x."""
        paths = _make_paths(PARAMS)
        rho = PARAMS["rho"]
        r_d = PARAMS["r"] - PARAMS["d"]
        x_grid = np.array([80.0, 100.0, 120.0])
        V = paths["V"]
        tilde_D2, mu_bar = compute_transformed_coefficients_pure_rh(rho, x_grid, V, r_d)

        # Check shapes
        N, n_total = V.shape
        assert tilde_D2.shape == (N, n_total, len(x_grid))

        # Check tilde_Delta2 formula
        expected_D2 = (1.0 - rho**2) * x_grid[None, None, :]**2 * V[:, :, None]
        np.testing.assert_allclose(tilde_D2, expected_D2, rtol=1e-12)

        # Check mu_bar formula (constant case: scalar r_d)
        expected_mu = r_d * x_grid
        np.testing.assert_allclose(mu_bar, expected_mu, rtol=1e-12)

    def test_transformed_coefficients_positive_D2(self):
        """tilde_Delta2 is non-negative (V >= 0 and (1-rho^2) > 0)."""
        paths = _make_paths(PARAMS)
        x_grid = np.linspace(50.0, 200.0, 10)
        tilde_D2, _ = compute_transformed_coefficients_pure_rh(
            PARAMS["rho"], x_grid, paths["V"], 0.02)
        assert np.all(tilde_D2 >= 0.0)

    def test_log_M_t_matches_M_t(self):
        """log(M_t) computed directly matches compute_log_M_t."""
        paths = _make_paths(PARAMS)
        log_M = compute_log_M_t(PARAMS["rho"], paths["I_t"], paths["scriptV_t"])
        np.testing.assert_allclose(np.log(paths["M_t"]), log_M, rtol=1e-12)


# ─── rho=0 Sanity Check ───────────────────────────────────────────────────────

class TestRhoZeroSanity:
    """When rho=0: Phi_t(x)=x, M_t=1, A_t=scriptV_t, q_t=p_t."""

    PARAMS_RHO0 = {**PARAMS, "rho": 0.0}

    def test_M_t_equals_one(self):
        """rho=0 → M_t = 1 for all paths and times."""
        paths = _make_paths(self.PARAMS_RHO0, seed=10)
        np.testing.assert_allclose(paths["M_t"], 1.0, rtol=1e-12)

    def test_phi_equals_x(self):
        """rho=0 → Phi_t(x) = x."""
        paths = _make_paths(self.PARAMS_RHO0, seed=10)
        x_grid = np.array([80.0, 100.0, 120.0])
        Phi = stochastic_flow_phi(x_grid, paths["M_t"])
        # Phi[:, :, j] = x_grid[j] * M_t = x_grid[j] * 1
        for j, xj in enumerate(x_grid):
            np.testing.assert_allclose(Phi[:, :, j], xj, rtol=1e-12)

    def test_A_t_equals_scriptV_t(self):
        """rho=0 → A_t = (1-0)*scriptV_t = scriptV_t."""
        paths = _make_paths(self.PARAMS_RHO0, seed=10)
        np.testing.assert_allclose(paths["A_t"], paths["scriptV_t"], rtol=1e-12)

    def test_q_equals_p_for_rho0(self):
        """rho=0 → q_t(x) = p_t(x) at a common x-grid."""
        paths = _make_paths(self.PARAMS_RHO0, seed=10)
        # Pick path 0, last time step
        i, t = 0, -1
        A = float(paths["A_t"][i, t])
        if A < 1e-8:
            pytest.skip("A_t too small for this path/time combo")
        R = float(paths["R_t"][t])
        I = float(paths["I_t"][i, t])
        sV = float(paths["scriptV_t"][i, t])
        x_grid = np.linspace(50.0, 200.0, 50)
        q = q_t_exact(x_grid, PARAMS["S0"], A, R)
        p = p_t_exact(x_grid, PARAMS["S0"], A, R, rho=0.0, I_t=I, scriptV_t=sV)
        np.testing.assert_allclose(q, p, rtol=1e-10)


# ─── Closed-Form Density Tests ────────────────────────────────────────────────

class TestClosedFormDensities:

    def test_q_t_exact_positive(self):
        """q_t_exact returns positive values for x > 0 and A_t > 0."""
        x = np.linspace(50.0, 200.0, 100)
        q = q_t_exact(x, S0=100.0, A_t=0.04, R_t=0.01)
        assert np.all(q > 0), "q_t must be strictly positive"

    def test_q_t_exact_mass_conservation(self):
        """q_t integrates to 1 on a sufficiently wide domain."""
        x = np.linspace(1.0, 500.0, 2000)
        q = q_t_exact(x, S0=100.0, A_t=0.04, R_t=0.0)
        mass = float(np.trapz(q, x))
        assert abs(mass - 1.0) < 0.01, f"Mass = {mass:.4f}, expected ~1"

    def test_p_t_exact_positive(self):
        """p_t_exact returns positive values for s > 0 and A_t > 0."""
        s = np.linspace(50.0, 200.0, 100)
        p = p_t_exact(s, S0=100.0, A_t=0.04, R_t=0.01, rho=-0.7, I_t=0.05, scriptV_t=0.05)
        assert np.all(p > 0)

    def test_p_t_exact_mass_conservation(self):
        """p_t integrates to 1 on a wide domain."""
        s = np.linspace(1.0, 500.0, 2000)
        p = p_t_exact(s, S0=100.0, A_t=0.04, R_t=0.0, rho=-0.5, I_t=0.0, scriptV_t=0.05)
        mass = float(np.trapz(p, s))
        assert abs(mass - 1.0) < 0.01

    def test_q_t_logspace_agrees_with_q_t_exact(self):
        """q_t_logspace gives same result as q_t_exact (log-space evaluation)."""
        x = np.linspace(50.0, 200.0, 50)
        S0, A_t, R_t = 100.0, 0.04, 0.01
        q_direct = q_t_exact(x, S0, A_t, R_t)
        log_q = q_t_logspace(np.log(x), np.log(S0), A_t, R_t)
        np.testing.assert_allclose(np.exp(log_q), q_direct, rtol=1e-12)

    def test_q_t_mode_near_S0_for_zero_drift(self):
        """Mode of q_t is near S_0 when R_t=0 and A_t is small."""
        x = np.linspace(10.0, 300.0, 1000)
        q = q_t_exact(x, S0=100.0, A_t=0.0001, R_t=0.0)
        mode_x = x[np.argmax(q)]
        # For small A_t, the lognormal mode ≈ S0 * exp(-A_t) ≈ S0
        assert abs(mode_x - 100.0) < 5.0

    def test_p_t_exact_large_A_t(self):
        """p_t remains positive for large A_t (broad distribution)."""
        s = np.linspace(1.0, 1000.0, 500)
        p = p_t_exact(s, S0=100.0, A_t=1.0, R_t=0.0, rho=-0.3, I_t=0.1, scriptV_t=1.2)
        assert np.all(p >= 0.0)

    def test_q_t_exact_raises_for_nonpositive_A_t(self):
        """q_t_exact raises AssertionError for A_t <= 0."""
        x = np.array([100.0])
        with pytest.raises(AssertionError):
            q_t_exact(x, S0=100.0, A_t=0.0, R_t=0.0)


# ─── Inverse Coordinate Recovery Tests ───────────────────────────────────────

class TestInverseCoordinateRecovery:

    def test_recovery_identity_matches_p_t_exact(self):
        """p_t(K) from inverse_coordinate_recovery matches p_t_exact analytically.

        Identity: p_t(K) = q_t(K/M_t) / M_t.
        This must equal p_t_exact for any path.
        """
        paths = _make_paths(PARAMS, seed=3)
        i, t = 0, -1  # first outer path, final time
        A = float(paths["A_t"][i, t])
        if A < 1e-6:
            pytest.skip("A_t too small")
        R = float(paths["R_t"][t])
        M = float(paths["M_t"][i, t])
        I = float(paths["I_t"][i, t])
        sV = float(paths["scriptV_t"][i, t])
        K = np.linspace(50.0, 200.0, 100)

        p_recovered = inverse_coordinate_recovery(K, M, PARAMS["S0"], A, R)
        p_exact = p_t_exact(K, PARAMS["S0"], A, R, PARAMS["rho"], I, sV)

        np.testing.assert_allclose(p_recovered, p_exact, rtol=1e-10,
                                   err_msg="Inverse-coordinate identity failed")

    def test_recovery_positive(self):
        """Recovered density is positive."""
        K = np.linspace(50.0, 200.0, 50)
        p_rec = inverse_coordinate_recovery(K, M_t=1.2, S0=100.0, A_t=0.04, R_t=0.01)
        assert np.all(p_rec > 0)

    def test_recovery_mass_conservation(self):
        """Recovered p_t integrates to ~1 on a wide domain."""
        K = np.linspace(1.0, 600.0, 2000)
        p_rec = inverse_coordinate_recovery(K, M_t=1.0, S0=100.0, A_t=0.04, R_t=0.0)
        mass = float(np.trapz(p_rec, K))
        assert abs(mass - 1.0) < 0.02

    def test_rho0_phi_inverse_is_identity(self):
        """When rho=0, M_t=1 → x_K = K and p_t(K) = q_t(K)."""
        K = np.linspace(50.0, 200.0, 100)
        S0, A_t, R_t = 100.0, 0.05, 0.01
        p_rec = inverse_coordinate_recovery(K, M_t=1.0, S0=S0, A_t=A_t, R_t=R_t)
        q_direct = q_t_exact(K, S0, A_t, R_t)
        np.testing.assert_allclose(p_rec, q_direct, rtol=1e-12)


# ─── PDE Solver Tests ─────────────────────────────────────────────────────────

class TestFokkerPlanckSolver:

    def test_make_log_x_grid_shape(self):
        """make_log_x_grid returns correct shape."""
        x = make_log_x_grid(1.0, 500.0, 100)
        assert x.shape == (100,)
        assert x[0] == pytest.approx(1.0)
        assert x[-1] == pytest.approx(500.0)

    def test_make_log_x_grid_positive(self):
        """Log-uniform grid is strictly positive."""
        x = make_log_x_grid(0.1, 600.0, 50)
        assert np.all(x > 0)

    def test_make_initial_density_positive(self):
        """Initial lognormal density is non-negative."""
        x = make_log_x_grid(10.0, 500.0, 200)
        q0 = make_initial_density_lognormal(x, mean_log=np.log(100.0), sigma_sq=0.04)
        assert np.all(q0 >= 0.0)

    def test_make_initial_density_normalizes(self):
        """Initial lognormal density integrates to approximately 1."""
        x = make_log_x_grid(1.0, 1000.0, 1000)
        q0 = make_initial_density_lognormal(x, mean_log=np.log(100.0), sigma_sq=0.04)
        mass = float(np.trapz(q0, x))
        assert abs(mass - 1.0) < 0.02

    def test_fp_matrix_shape(self):
        """build_fp_matrix returns (Nx-2, Nx-2) matrix."""
        x = make_log_x_grid(50.0, 200.0, 30)
        # Build a simple uniform grid for testing
        x_uni = np.linspace(50.0, 200.0, 30)
        mu_bar = 0.02 * x_uni
        tilde_D2 = 0.04 * x_uni ** 2
        L = build_fp_matrix(x_uni, mu_bar, tilde_D2)
        assert L.shape == (28, 28)  # Nx-2 interior nodes

    def test_solve_fokker_planck_step_preserves_mass(self):
        """PDE step does not create or destroy mass (approximately)."""
        n_steps_tau = 5
        dt_tau = 0.01
        x = np.linspace(50.0, 200.0, 80)
        dx = x[1] - x[0]
        S0, A_tau = 100.0, 0.02
        q0 = make_initial_density_lognormal(x, mean_log=np.log(S0), sigma_sq=A_tau)
        mass_before = float(np.trapz(q0, x))
        q = q0.copy()
        rho, V_val, r_d = -0.7, 0.04, 0.02
        mu_bar = r_d * x
        tD2 = (1 - rho**2) * x**2 * V_val
        for _ in range(n_steps_tau):
            q = solve_fokker_planck_step(q, x, mu_bar, tD2, dt_tau, theta=1.0)
        mass_after = float(np.trapz(q, x))
        # Mass can deviate due to boundary truncation, but not wildly
        assert abs(mass_after - mass_before) < 0.15, (
            f"mass changed from {mass_before:.4f} to {mass_after:.4f}")

    def test_solve_fokker_planck_step_non_negative(self):
        """PDE step returns non-negative density (positivity preservation)."""
        x = np.linspace(50.0, 200.0, 60)
        q0 = make_initial_density_lognormal(x, mean_log=np.log(100.0), sigma_sq=0.02)
        mu_bar = 0.02 * x
        tD2 = 0.6 * x**2 * 0.04
        q1 = solve_fokker_planck_step(q0, x, mu_bar, tD2, dt=0.01)
        assert np.all(q1 >= 0.0), "PDE step must not produce negative density"

    def test_pde_converges_to_lognormal_exact(self):
        """PDE solution converges toward exact lognormal for pure rough Heston.

        Uses a single deterministic path with constant V (no roughness),
        so the exact solution is analytically known.
        """
        # Parameters: V_t = V0 (constant), rho, r-d=0
        V0, rho, r_d = 0.04, -0.7, 0.0
        T, n_steps = 0.5, 200
        dt = T / n_steps
        tau_idx = 10  # start comparison at tau = tau_idx * dt

        # Build x-grid
        x = np.linspace(1.0, 500.0, 300)
        S0 = 100.0

        # At tau: A_tau = (1-rho^2)*V0*tau, R_tau = 0
        tau = tau_idx * dt
        scriptV_tau = V0 * tau
        A_tau = (1.0 - rho**2) * scriptV_tau
        R_tau = 0.0

        # Initial condition at tau: exact q
        q0 = q_t_exact(x, S0, A_tau, R_tau)
        q0[0] = 0.0; q0[-1] = 0.0

        # Run PDE forward from tau to T
        mu_bar = r_d * x  # = 0
        q = q0.copy()
        remaining = n_steps - tau_idx
        for k in range(remaining):
            # At each step, A and scriptV grow
            t_k = (tau_idx + k) * dt
            sV_k = V0 * t_k
            tD2 = (1.0 - rho**2) * x**2 * V0  # constant V
            q = solve_fokker_planck_step(q, x, mu_bar, tD2, dt)

        # Exact solution at T
        A_T = (1.0 - rho**2) * V0 * T
        q_exact_T = q_t_exact(x, S0, A_T, R_tau)

        l1 = l1_error(q, q_exact_T, x)
        # Should be reasonably close for N=300 grid, not machine precision
        assert l1 < 0.3, f"PDE-vs-exact L1 too large: {l1:.4f}"


# ─── Validation Metrics Tests ─────────────────────────────────────────────────

class TestValidationMetrics:

    def test_l1_error_identical_functions(self):
        """L1 error is zero for identical inputs."""
        x = np.linspace(0.0, 1.0, 100)
        f = np.sin(x)
        assert l1_error(f, f, x) == 0.0

    def test_l1_error_positive(self):
        """L1 error is non-negative."""
        x = np.linspace(0.0, 1.0, 50)
        f1 = np.sin(x)
        f2 = np.cos(x)
        assert l1_error(f1, f2, x) >= 0.0

    def test_relative_l2_error_identical(self):
        """Relative L2 error is 0 for identical inputs."""
        x = np.linspace(0.0, 1.0, 50)
        f = x ** 2 + 1.0
        assert relative_l2_error(f, f, x) == pytest.approx(0.0, abs=1e-12)

    def test_max_pointwise_error_known_case(self):
        """max_pointwise_error matches manual computation."""
        f1 = np.array([1.0, 2.0, 3.0])
        f2 = np.array([1.5, 2.0, 2.5])
        assert max_pointwise_error(f1, f2) == pytest.approx(0.5)

    def test_mass_conservation_error_perfect_density(self):
        """mass_conservation_error ≈ 0 for a well-normalized density."""
        x = np.linspace(1.0, 1000.0, 2000)
        q = q_t_exact(x, S0=100.0, A_t=0.04, R_t=0.0)
        err = mass_conservation_error(q, x)
        assert err < 0.01

    def test_positivity_fraction_all_positive(self):
        """positivity_fraction returns 1.0 for all-positive array."""
        q = np.ones(50)
        assert positivity_fraction(q) == 1.0

    def test_positivity_fraction_half_negative(self):
        """positivity_fraction returns 0.5 for half-negative array."""
        q = np.array([1.0, -1.0] * 10)
        assert positivity_fraction(q) == pytest.approx(0.5)

    def test_algebraic_identity_error_exact(self):
        """algebraic_identity_error is ~0 when Phi is computed as x*M_t."""
        x = np.linspace(50.0, 200.0, 20)
        M_t = 1.2
        phi_val = x * M_t
        err = algebraic_identity_error(phi_val, x, M_t)
        assert err < 1e-12

    def test_coefficient_identity_error_exact(self):
        """coefficient_identity_error is ~0 for exact formula values."""
        x = np.linspace(50.0, 200.0, 20)
        rho, V_t = -0.7, 0.04
        tD2 = (1.0 - rho**2) * x**2 * V_t
        err = coefficient_identity_error(tD2, x, rho, V_t)
        assert err < 1e-12

    def test_mc_confidence_interval_returns_triple(self):
        """mc_confidence_interval returns (mean, lower, upper)."""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mean, lo, hi = mc_confidence_interval(values)
        assert lo <= mean <= hi

    def test_compute_density_errors_keys(self):
        """compute_density_errors returns all expected metric keys."""
        x = np.linspace(1.0, 300.0, 200)
        q = q_t_exact(x, 100.0, 0.04, 0.0)
        result = compute_density_errors(q, q, x)
        for key in ["l1", "rel_l2", "max_abs", "mass_approx", "mass_err_approx"]:
            assert key in result, f"Key '{key}' missing from compute_density_errors"


# ─── Edge Case and Regression Tests ──────────────────────────────────────────

class TestEdgeCases:

    def test_single_time_step(self):
        """Model runs with n_steps=1."""
        N, n_steps, dt = 2, 1, 0.5
        dZ = simulate_common_brownian(N, n_steps, dt, np.random.default_rng(77))
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, 0.04, dZ)
        assert V.shape == (N, 2)

    def test_extreme_rho_near_minus_one(self):
        """Model handles rho close to -1 without numerical explosion."""
        params = {**PARAMS, "rho": -0.99}
        paths = _make_paths(params, seed=5)
        assert np.all(np.isfinite(paths["M_t"])), "M_t must be finite for rho near -1"

    def test_extreme_rho_near_plus_one(self):
        """Model handles rho close to +1."""
        params = {**PARAMS, "rho": 0.99}
        paths = _make_paths(params, seed=6)
        assert np.all(np.isfinite(paths["M_t"]))

    def test_small_V0(self):
        """Model handles very small V0 (near-zero initial variance)."""
        N, n_steps, dt = 3, 20, 0.05
        dZ = simulate_common_brownian(N, n_steps, dt, RNG)
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, 0.3, V0=1e-6, dZ=dZ)
        assert np.all(V >= 0.0)

    def test_large_nu_stays_positive(self):
        """High vol-of-vol keeps variance non-negative due to floor."""
        N, n_steps, dt = 5, 30, 0.05
        dZ = simulate_common_brownian(N, n_steps, dt, np.random.default_rng(21))
        V = simulate_rough_heston_variance(N, n_steps, dt, 0.1, 2.0, 0.04, nu=5.0, V0=0.04, dZ=dZ)
        assert np.all(V >= 0.0)

    def test_density_below_eps_handled(self):
        """q_t_exact handles x very close to 0 without NaN."""
        x = np.array([1e-20, 1e-10, 50.0, 100.0])
        q = q_t_exact(x, S0=100.0, A_t=0.04, R_t=0.0)
        assert np.all(np.isfinite(q))

    def test_regression_M_t_formula(self):
        """Regression: M_t agrees with manual formula for known inputs."""
        rho = -0.5
        I_t = np.array([[0.0, 0.1, 0.2]])
        sV_t = np.array([[0.0, 0.05, 0.1]])
        M_expected = np.exp(rho * I_t - 0.5 * rho**2 * sV_t)
        M_computed = compute_M_t(rho, I_t, sV_t)
        np.testing.assert_allclose(M_computed, M_expected, rtol=1e-12)

    def test_regression_q_t_known_value(self):
        """Regression: q_t_exact at x=S0, R_t=0, A_t=0.04 matches formula."""
        S0, A_t, R_t = 100.0, 0.04, 0.0
        x = np.array([S0])
        # At x=S0: log(x/S0)=0, exponent = -(0 - 0 + 0.5*A_t)^2 / (2*A_t)
        #        = -(0.5*A_t)^2 / (2*A_t) = -A_t/8
        expected = np.exp(-A_t / 8.0) / (S0 * np.sqrt(2.0 * np.pi * A_t))
        computed = q_t_exact(x, S0, A_t, R_t)
        np.testing.assert_allclose(computed[0], expected, rtol=1e-12)
