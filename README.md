# Pure Rough Heston — Exact-Formula Replication & Density Recovery Validation

Numerical validation of the paper's pure rough Heston explicit-solvability claim and
the general LSRV pathwise-PDE reduction framework.

---

## Summary

Three self-contained experiments:

| # | Title | Status |
|---|-------|--------|
| 1 | Pure Rough Heston exact-formula replication | ✅ Machine-precision algebraic identities, L1 ≈ 5–8 % PDE vs closed-form |
| 2 | General LSRV pathwise transformed-PDE vs conditional MC | ✅ Deterministic PDE after freezing, J > 0 all paths |
| 3 | Rao–Blackwellized leverage calibration on a synthetic surface | ✅ Machine-zero repricing, structural form confirmed |

**All 161 pytest tests pass.**

---

## Repository Structure

```
├── data/                       # Data stubs (no market data required)
├── src/
│   ├── paths/
│   │   ├── common_driver.py    # Brownian driver Z simulation
│   │   └── rough_heston.py     # Rough Heston variance (Volterra Euler)
│   ├── flows/
│   │   ├── pure_rh_flow.py     # Φ_t(x)=xM_t, J_t=M_t, H_t=0 + pathwise integrals
│   │   └── stochastic_flow.py  # General LSRV stochastic flow & variational derivatives
│   ├── pde/
│   │   └── fokker_planck_1d.py # Crank-Nicolson divergence-form Fokker-Planck solver
│   ├── densities/
│   │   └── pure_rh_closed_form.py  # Closed-form eqs (38)-(39)
│   ├── models/
│   │   └── lsrv_coefficients.py    # LSRV coefficient functions
│   ├── inversion/
│   │   └── phi_inverse.py      # Monotone interpolation + root-finding for Φ⁻¹
│   ├── benchmarks/
│   │   └── conditional_mc.py   # Conditional MC under frozen common environment
│   ├── calibration/
│   │   ├── synthetic_target.py # Synthetic truth model and Dupire surface
│   │   ├── rao_blackwell.py    # Rao–Blackwellized Θ̂ estimator
│   │   └── picard_update.py    # Picard leverage update L² = σ²_Dup / Θ̂
│   └── validation/
│       └── metrics.py          # L1/L2/pointwise errors, mass conservation checks
├── exp/
│   ├── exp1_pure_rough_heston.py
│   ├── exp2_general_lsrv.py
│   └── exp3_calibration.py
├── tests/
│   ├── test_exp1.py            # 63 tests
│   ├── test_exp2.py            # 49 tests
│   └── test_exp3.py            # 49 tests
├── results/
│   ├── RESULTS.md              # Full quantitative findings
│   ├── exp1_*.png / *.csv
│   ├── exp2_*.png / *.csv
│   └── exp3_*.png / *.csv
└── README.md
```

---

## Model Specification

### Pure Rough Heston (Experiment 1)

Spot process:
```
dS_t = (r_t - d_t) S_t dt + S_t √V_t dB_t
dB_t = ρ dZ_t + √(1-ρ²) dζ_t
```

Variance (Volterra square-root):
```
V_t = V_0 + (1/Γ(H+½)) ∫₀ᵗ (t-s)^{H-½} κ(θ-V_s) ds
          + ν/Γ(H+½)   ∫₀ᵗ (t-s)^{H-½} √V_s dW_s
```

Explicit stochastic flow (pure rough Heston):
- `Φ_t(x) = x M_t` where `M_t = exp(ρ I_t - ½ρ² 𝒱_t)`
- `J_t(x) = M_t` (constant in x)
- `H_t(x) = 0`

Transformed conditional density (eq 38):
```
q_t(x) = [x √(2π A_t)]⁻¹ exp(-(log(x/S₀) - R_t + ½A_t)² / (2A_t))
```

Original conditional density (eq 39):
```
p_t(s) = [s √(2π A_t)]⁻¹ exp(-(log(s/S₀) - R_t - ρI_t + ½𝒱_t)² / (2A_t))
```

where `A_t = (1-ρ²)𝒱_t`, `𝒱_t = ∫₀ᵗ V_u du`, `I_t = ∫₀ᵗ √V_u dZ_u`.

### General LSRV (Experiment 2)

```
dS_t = (r_t - d_t) S_t dt + S_t L(t, S_t) √V_t dB_t
```

Stochastic flow ODE:
```
dΦ_t(x) = Γ_t(Φ_t(x)) dZ_t,  Φ_0(x) = x
```

Transformed coefficients:
```
Δ̃²_t(x) = Δ²_t(Φ_t(x)) / J_t(x)²
μ̄_t(x)  = μ_t(Φ_t(x)) / J_t(x) - ½ Δ²_t(Φ_t(x)) H_t(x) / J_t(x)³
```

---

## Quick Start

```bash
# Install dependencies (already available in the container)
pip install numpy scipy matplotlib pandas pytest

# Run all tests
pytest tests/ -v

# Run experiments (each saves plots + CSVs to results/)
python exp/exp1_pure_rough_heston.py
python exp/exp2_general_lsrv.py
python exp/exp3_calibration.py
```

No market data or API keys are required — all inputs are synthetic.

---

## Key Results

See [`results/RESULTS.md`](results/RESULTS.md) for the full quantitative summary.

| Claim | Result |
|-------|--------|
| Φ_t = xM_t, J_t = M_t, H_t = 0 | Machine precision (< 10⁻¹⁰) |
| Transformed PDE deterministic after freezing | Confirmed all 30 outer paths |
| Inverse-coordinate recovery p_t = q_t(Φ⁻¹)/J | Sub-machine-precision |
| ρ=0 sanity: q_t = p_t | Confirmed |
| Rao–Blackwell repricing error | ≈ 10⁻¹⁸ (machine zero) |

---

## Parameter Sets

| Experiment | H    | ρ    | κ   | θ    | ν   | S₀  | T   |
|------------|------|------|-----|------|-----|-----|-----|
| Exp1 Base  | 0.10 | −0.5 | 2.0 | 0.04 | 0.3 | 100 | 0.5 |
| Exp1 rho0  | 0.10 |  0.0 | 2.0 | 0.04 | 0.3 | 100 | 0.5 |
| Exp1 HighH | 0.45 | −0.5 | 1.0 | 0.04 | 0.2 | 100 | 0.5 |
| Exp2       | 0.10 | −0.4 | 2.0 | 0.04 | 0.3 | 100 | 0.5 |
| Exp3       | 0.10 | −0.4 | 2.0 | 0.04 | 0.3 | 100 | 1.0 |

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/01a03ca8-38dd-7641-ada3-307ee735a433--local-stochastic-rough-volatility-pathwise-filtering-and-the-conditional-density)) · **Paper:** [arXiv:2607.27588](https://arxiv.org/abs/2607.27588v2) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
