"""
Simeoni PK/PD model equations for tumor growth inhibition.

State vector: x = [q1, q2, x1, x2, x3, x4]
  q1: drug amount in central compartment [mg/kg]
  q2: drug amount in peripheral compartment [mg/kg]
  x1: proliferating tumor cells [g]
  x2-x4: damage transit compartments [g]

Parameter vector: par = [k2, mu0, V1, k01, k12]
  (parameters that vary across virtual patients)

Fixed parameters (k21, mu1, psi, k1) are captured via closure.
"""

import jax
import jax.numpy as jnp

from model.parameters import k21, mu1, psi, k1, C1, C_p, tt


def simeoni(x, u, par):
    """Simeoni PK/PD state equations (JAX-compatible).

    Args:
        x: state vector [q1, q2, x1, x2, x3, x4]
        u: drug input rate [mg/kg/d]
        par: patient-specific parameters [k2, mu0, V1, k01, k12]

    Returns:
        dx/dt: time derivatives of state vector
    """
    k2, mu0, V1, k01, k12 = par

    q1, q2, x1, x2, x3, x4 = x
    w = jnp.sum(x[2:])
    c = q1 / V1

    dq1 = -(k01 + k21) * q1 + k12 * q2 + u
    dq2 = k21 * q1 - k12 * q2

    dx1 = mu0 * x1 / (1.0 + ((mu0 / mu1) * w) ** psi) ** (1 / psi) - k2 * c * x1
    dx2 = k2 * c * x1 - k1 * x2
    dx3 = k1 * (x2 - x3)
    dx4 = k1 * (x3 - x4)

    return jnp.stack([dq1, dq2, dx1, dx2, dx3, dx4])


def adjoint(lmd, x, u, par):
    """Adjoint (costate) equations for the optimal control problem.

    Derived from the Hamiltonian H = L(x,u) + lambda^T * f(x,u),
    where the running cost is L = x1+x2+x3+x4 + C1*u (tumor burden + control cost).

    Args:
        lmd: costate vector [lmd1, ..., lmd6]
        x: state vector [q1, q2, x1, x2, x3, x4]
        u: control input (unused in adjoint, included for interface consistency)
        par: patient-specific parameters [k2, mu0, V1, k01, k12]

    Returns:
        dlambda/dt: time derivatives of costate (for backward integration)
    """
    k2, mu0, V1, k01, k12 = par
    K = (mu0 / mu1) ** psi

    lmd1, lmd2, lmd3, lmd4, lmd5, lmd6 = lmd
    x1, x2, x3, x4, x5, x6 = x
    w = x3 + x4 + x5 + x6

    ppx = K * w ** (psi - 1)
    px = (1.0 + ppx * w) ** (1 + 1 / psi)
    hx456 = -mu0 * x3 * ppx / px
    hx3 = mu0 * (1.0 + ppx * (w - x3)) / px

    da1 = (k01 + k21) * lmd1 - k21 * lmd2 + (k2 / V1) * x3 * (lmd3 - lmd4)
    da2 = -k12 * (lmd1 - lmd2)
    da3 = -1.0 - (hx3 - (k2 / V1) * x1) * lmd3 - (k2 / V1) * x1 * lmd4
    da4 = -1.0 - hx456 * lmd3 + k1 * (lmd4 - lmd5)
    da5 = -1.0 - hx456 * lmd3 + k1 * (lmd5 - lmd6)
    da6 = -1.0 - hx456 * lmd3 + k1 * lmd6

    return jnp.stack([da1, da2, da3, da4, da5, da6])


@jax.jit
def compute_J(w, u):
    """Compute the objective functional J(u).

    J(u) = C_p * w(tf) + integral_0^tf [w(t) + C1 * u(t)] dt

    The first term penalizes terminal tumor weight (Mayer term).
    The integral penalizes cumulative tumor burden and control effort (Lagrange term).

    Args:
        w: tumor weight trajectory w(t) = x1(t) + x2(t) + x3(t) + x4(t)
        u: control (dose rate) trajectory u(t)

    Returns:
        scalar objective functional value
    """
    return C_p * w[-1] + jnp.trapz(w + C1 * u, tt)


def simeoni_uncontrolled(y, t, par):
    """Scipy-compatible wrapper for uncontrolled (u=0) Simeoni model.

    Used for computing control group trajectories.

    Args:
        y: state vector
        t: time (unused, autonomous system)
        par: parameter vector [k2, mu0, V1, k01, k12]

    Returns:
        dy/dt as a list (scipy odeint format)
    """
    return simeoni(y, 0.0, par)
