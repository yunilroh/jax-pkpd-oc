"""
Optimal control setup for the isoperimetric-constrained chemotherapy problem.

The optimal control problem is:
    minimize  J(u) = C_p * w(tf) + integral [w(t) + C1 * u(t)] dt
    subject to  integral u(t) dt = Umax  (fixed total dose)
                0 <= u(t) <= umax

Under Pontryagin's Maximum Principle with the isoperimetric constraint,
the Hamiltonian includes a constant multiplier C:
    H = (w + C1*u) + lambda^T * f(x,u) + C*u

The optimal control is bang-bang:
    u*(t) = umax  if  C1 + lambda_1(t) + C < 0
    u*(t) = 0     otherwise

The multiplier C is determined by the constraint integral u*(t) dt = Umax,
which is solved using the secant method.
"""

import jax
import jax.numpy as jnp

from model.parameters import C1, umax, Umax, tt, ic_s, ic_a, dt, ts, tf
from model.equations import simeoni, adjoint, compute_J
from solvers.secant import get_secant
from solvers.optimal_control_aa import OptimalControl_AA


# Secant method tolerance for isoperimetric constraint
_tol = 1e+2
_secant = get_secant(
    lambda C, lmd: jnp.trapz(jnp.where(C1 + lmd + C < 0.0, umax, 0.0), tt) - Umax,
    tol=_tol,
    max_iter=100
)


@jax.jit
def F(C, lmd):
    """Isoperimetric constraint residual.

    Computes integral(u*(t; C)) - Umax, where u*(t; C) is the bang-bang
    control for a given multiplier C.

    Args:
        C: isoperimetric Lagrange multiplier
        lmd: first component of costate trajectory lambda_1(t)

    Returns:
        residual (should be zero at the correct C)
    """
    u = jnp.where(C1 + lmd + C < 0.0, umax, 0.0)
    return jnp.trapz(u, tt) - Umax


@jax.jit
def ustar_iso(x, lmd):
    """Compute the optimal bang-bang control with isoperimetric constraint.

    Given state x(t) and costate lambda(t), finds the Lagrange multiplier C
    via the secant method such that the total dose constraint is satisfied,
    then returns the corresponding bang-bang control.

    Args:
        x: state trajectory [len_t, 6]
        lmd: costate trajectory [len_t, 6]

    Returns:
        optimal control u*(t) as array of shape [len_t]
    """
    lmd_ = lmd[:, 0]
    c0 = 0.0
    c1 = 0.1 * C1
    f0 = F(c0, lmd_)
    f1 = F(c1, lmd_)

    init_val = (c0, c1, f0, f1, lmd_, 10.0 * _tol, 0)
    _, C, _, _, _, _, _ = _secant(init_val)

    return jnp.where(C1 + lmd_ + C < 0.0, umax, 0.0)


def create_oc_problem(max_iter=500):
    """Create and return a configured OptimalControl_AA solver instance.

    Returns:
        OptimalControl_AA: solver with Simeoni model equations, adjoint,
            isoperimetric optimal control, and objective functional.
    """
    return OptimalControl_AA(
        dt=dt, ts=ts, tf=tf,
        ic_s=ic_s, ic_a=ic_a, umax=umax,
        eq_state=simeoni, eq_adj=adjoint,
        ustar=ustar_iso, J=compute_J,
        tol=1.0e-4, max_iter=max_iter, unroll=True
    )
