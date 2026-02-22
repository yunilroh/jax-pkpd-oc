"""
Secant method for solving the isoperimetric constraint.

In the optimal control problem, the total dose constraint
    integral u(t) dt = Umax
introduces a Lagrange multiplier C. The secant method finds C
such that F(C) = integral u*(t; C) dt - Umax = 0.

Two loop strategies are available:
  - 'scan' (default, unroll=True): uses jax.lax.scan with bounded iterations,
    compatible with JIT compilation and reverse-mode differentiation.
  - 'lax' (unroll=False): uses jax.lax.while_loop, more memory-efficient
    but not compatible with reverse-mode autodiff.
"""

import jax
import jax.numpy as jnp


def get_secant(F, tol=1.0e-3, max_iter=1000, unroll=True):
    """Create a JIT-compiled secant root-finder for a scalar equation.

    Args:
        F: callable F(x, lmd) -> scalar residual.
            x is the unknown (Lagrange multiplier C),
            lmd is auxiliary data (costate trajectory).
        tol: convergence tolerance on |F(x)|.
        max_iter: maximum number of secant iterations.
        unroll: if True, use scan-based loop (JIT-friendly);
                if False, use while_loop.

    Returns:
        A JIT-compiled function that takes
            init_val = (x0, x1, f0, f1, lmd, err0, itr0)
        and returns the converged state tuple.
    """

    def body_fun(inputs):
        x0, x1, f0, f1, lmd, _, itr = inputs
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        f2 = F(x2, lmd)
        err = jnp.abs(f2)
        itr += 1
        return x1, x2, f1, f2, lmd, err, itr

    def cond_fun(inputs):
        _, _, _, _, _, err, _ = inputs
        return err > tol

    def while_loop_lax(init_val):
        return jax.lax.while_loop(cond_fun, body_fun, init_val)

    def while_loop_scan(init_val):
        def _iter(val):
            next_val = body_fun(val)
            next_cond = cond_fun(next_val)
            return next_val, next_cond

        def _fun(tup, it):
            val, cond = tup
            return jax.lax.cond(cond, _iter, lambda x: (x, False), val), it

        init = (init_val, cond_fun(init_val))
        return jax.lax.scan(_fun, init, None, length=max_iter)[0][0]

    if unroll:
        fun = jax.jit(while_loop_scan)
    else:
        fun = while_loop_lax

    return fun
