"""
Model parameters for the Simeoni PK/PD tumor growth inhibition model.

Drug A-A2780 ovarian carcinoma xenograft system.
Parameters fitted from Simeoni et al. (2004) experimental data.
"""

import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Pharmacokinetic parameters
# ---------------------------------------------------------------------------
k01 = 1.56 * 24        # elimination rate constant [1/d]
k21 = 0.552 * 24       # distribution rate constant (central -> peripheral) [1/d]
k12 = 0.233 * 24       # distribution rate constant (peripheral -> central) [1/d]
V1 = 1960.0            # central volume of distribution [mL/kg]

# ---------------------------------------------------------------------------
# Pharmacodynamic parameters
# ---------------------------------------------------------------------------
k1 = 0.405             # transit compartment rate constant [1/d]
k2 = 3.45e-1           # drug potency (cell kill rate constant) [mL/mug/d]
mu0 = 0.349            # exponential tumor growth rate (lambda_0) [1/d]
mu1 = 0.363            # linear tumor growth rate (lambda_1) [g/d]
psi = 20               # growth switch sharpness exponent [-]

# Initial tumor weight at treatment start (day 9 of experiment).
# This is the model-predicted tumor weight at the time treatment begins,
# NOT the experimental starting weight (w0_experiment = 0.01 g at day 0).
w0 = 0.2312701466291464  # [g]

# Experimental initial tumor weight (day 0 of experiment, used by estim_results)
w0_experiment = 0.01      # [g]

# ---------------------------------------------------------------------------
# Optimal control parameters
# ---------------------------------------------------------------------------
C_p = 5.0              # terminal payoff weight [-]
umax = 60000.0         # maximum dose rate [mug/kg/d] (corresponds to 60 mg/kg bolus)
C1 = 1.0 / umax / 20.0  # running cost weight for control [-]
Umax = 11.0 * umax     # total dose budget (isoperimetric constraint) [mug/kg]

# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------
dt = 0.0005            # integration time step [d]
ts = 0.0               # start time [d]
tf = 24.0              # final time [d]

# Time grid
tt = jnp.linspace(ts, tf, jnp.floor((tf - ts) / dt).astype(jnp.int64) + 1)

# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------
# State: [q1, q2, x1, x2, x3, x4] = [drug central, drug peripheral,
#         proliferating tumor, damage transit 1, damage transit 2, damage transit 3]
ic_s = jnp.array([0.0, 0.0, w0, 0.0, 0.0, 0.0])

# Adjoint terminal condition (from Mayer-type terminal payoff C_p * w(tf))
ic_a = C_p * jnp.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])

# ---------------------------------------------------------------------------
# Virtual patient generation
# ---------------------------------------------------------------------------
# Nominal parameter vector: [k2, mu0, V1, k01, k12]
nominal = [k2, mu0, V1, k01, k12]

# Parameter labels (matching indices in nominal vector)
permuted_pars = ['k2', 'lambda0', 'V1', 'k01', 'k12']

# Parameter display labels for plotting
labels = [r'$k_2$', r'$\lambda_0$', r'$V_1$', r'$k_{01}$', r'$k_{12}$']

# Scenario definitions: pairs of parameter indices to vary together
# PK-only scenarios (Scenarios 1-3 in manuscript)
pk_scenarios = [[0, 2], [0, 3], [2, 3]]   # k2-V1, k2-k01, V1-k01

# PD-inclusive scenarios (Scenarios 4-6 in manuscript)
pd_scenarios = [[0, 1], [1, 2], [1, 3]]   # k2-lambda0, lambda0-V1, lambda0-k01
