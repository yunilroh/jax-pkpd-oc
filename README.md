# Optimal Chemotherapy Scheduling via PK/PD Modeling and Optimal Control

Python implementation of the optimal control framework for chemotherapy scheduling
using the Simeoni PK/PD tumor growth inhibition model, as described in:

> Y. Roh, S. Choi, Y.D. Jeong, J.H. Byun, I.H. Jung. "Personalized Optimal Dosing Strategies
> for Anticancer Chemotherapy using Mathematical Modeling."
> *The European Physical Journal Plus* (**submitted**).

## Overview

This code solves an optimal control problem to determine the best timing for
chemotherapy administration under a fixed total dose constraint. Key features:

- **Simeoni PK/PD model**: 6-state ODE system modeling two-compartment drug kinetics
  and tumor growth with delayed drug-induced cell death
- **Pontryagin's Maximum Principle**: derives bang-bang optimal control with
  isoperimetric (total dose) constraint
- **Anderson-accelerated forward-backward sweep**: accelerates convergence of the
  iterative optimal control solver using Anderson acceleration with history-based
  extrapolation
- **Virtual patient analysis**: Latin Hypercube Sampling of pharmacokinetic and
  pharmacodynamic parameters to assess robustness across 300 virtual mice

## Installation

Requires Python 3.10+ with JAX.

```bash
pip install -r requirements.txt
```

## Reproducing Results

All figures are generated via scripts. Run from the `jax-pkpd-oc/` directory.

### Step 1: Nominal solution (Fig. 2, Fig. S1, Tables 1 & S1)
```bash
python -m scripts.run_nominal
```
Solves the optimal control problem for reference parameters,
prints Table 1 and Table S1, and saves Fig. 2 and Fig. S1 to `results/figs/nominal/`.

### Step 2: PRCC sensitivity analysis (Fig. 3)
```bash
python -m scripts.run_prcc
```
Runs 10,000 Sobol-sampled simulations and saves Fig. 3 to `results/figs/prcc/`.

### Step 3: Virtual patient cohort
```bash
python -m scripts.run_virtual_cohort
```
Runs all 6 scenarios (3 PK + 3 PD, 50 patients each)
and saves results to `results/scenario_results.hdf5`.

### Step 4: Timing robustness (Fig. 4, Fig. S2)
```bash
python -m scripts.run_timing
```
Loads the HDF5 results and saves Fig. 4 and Fig. S2 to `results/figs/timing/`.

### Step 5: Therapeutic efficacy (Fig. 5, Fig. S3)
```bash
python -m scripts.run_efficacy
```
Loads the HDF5 results and saves Fig. 5 and Fig. S3 to `results/figs/efficacy/`.

## Project Structure

```
jax-pkpd-oc/
├── model/                    # PK/PD model definition
│   ├── parameters.py         # All model constants (single source of truth)
│   ├── equations.py          # Simeoni ODE, adjoint equations, objective functional
│   └── control.py            # Isoperimetric optimal control (ustar, secant method)
│
├── solvers/                  # Numerical solvers
│   ├── optimal_control_aa.py # Anderson-accelerated forward-backward sweep (FBSM)
│   └── secant.py             # Secant root-finder for isoperimetric constraint
│
├── analysis/                 # Analysis utilities
│   ├── qd_solver.py          # Quasi-daily bolus dosing simulator
│   ├── virtual_patients.py   # Sobol quasi-Monte Carlo patient generation
│   ├── estimation.py         # Experimental data loading and baseline simulation
│   └── utils.py              # Post-processing utilities
│
├── scripts/                  # Computation and figure generation
│   ├── run_nominal.py        # Fig. 2, Fig. S1, Tables 1 & S1
│   ├── run_prcc.py           # Fig. 3 (PRCC sensitivity analysis)
│   ├── run_virtual_cohort.py # Run all 6 virtual patient scenarios → HDF5
│   ├── run_timing.py         # Fig. 4, Fig. S2 (timing robustness)
│   └── run_efficacy.py       # Fig. 5, Fig. S3 (therapeutic efficacy)
│
├── data/                     # Experimental data (Simeoni et al.)
│   ├── ctrl.csv              # Control group tumor weights
│   ├── qd11.csv              # QD-treated tumor weights
│   └── conc.csv              # Drug concentration measurements
│
└── results/                  # Generated outputs
    └── figs/                 # Saved figures
```

## Key Algorithms

### Anderson Acceleration (`solvers/optimal_control_aa.py`)

The forward-backward sweep method (FBSM) for optimal control is a fixed-point
iteration that alternates between:
1. Forward integration of state equations with current control
2. Backward integration of adjoint equations with current state
3. Control update from the optimality condition

Anderson acceleration stores `m=5` previous iterates and uses a constrained
least-squares extrapolation to predict a better iterate, with ridge
regularization (1e-6) for numerical stability. A sigmoidal relaxation weight
w(k) ramps from 0.2 to 0.95; in the update rule u <- w*u_old + (1-w)*u_new,
early iterations (small w) take large steps for rapid progress while later
iterations (large w) take small steps to suppress oscillation.

### Isoperimetric Constraint (`model/control.py`, `solvers/secant.py`)

The total dose constraint `integral u(t) dt = Umax` introduces a Lagrange
multiplier C into the Hamiltonian, making the optimal control:

    u*(t) = umax  if  C1 + lambda_1(t) + C < 0
    u*(t) = 0     otherwise

The multiplier C is found by solving F(C) = integral u*(t;C) dt - Umax = 0
using the secant method, implemented as a JIT-compiled scan loop for
compatibility with JAX's transformation system.

## License

This code is provided for academic use. See LICENSE for details.
