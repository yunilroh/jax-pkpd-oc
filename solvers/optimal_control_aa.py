"""
Anderson-accelerated forward-backward sweep for optimal control.

This module implements the Forward-Backward Sweep Method (FBSM) for
solving two-point boundary value problems arising from Pontryagin's
Maximum Principle, accelerated using Anderson acceleration [1].

Algorithm overview:
    1. Forward sweep: integrate state equations with current control u(t)
    2. Backward sweep: integrate adjoint equations with current state x(t)
    3. Control update: compute new u(t) from optimality condition
    4. Anderson acceleration: extrapolate from history of iterates to
       accelerate convergence of the fixed-point iteration

Key parameters:
    history_size (default=5): number of previous iterates stored for
        Anderson extrapolation. Larger values use more memory but may
        converge faster.
    ridge (default=1e-6): Tikhonov regularization for the Gram matrix
        to avoid ill-conditioned linear systems.
    beta (default=1.0): extrapolation step size. beta=1.0 corresponds
        to standard Anderson mixing.
    relaxation weight: a sigmoidal schedule
        w(k) = 0.2 + 0.75 / (1 + exp(-0.2*(k-20)))
        that ramps from ~0.2 to ~0.95 over iterations. In the update
        rule u <- w*u_old + (1-w)*u_new, small w means large updates
        and large w means small updates. Thus early iterations take
        large steps for rapid progress, while later iterations take
        small steps to suppress oscillation near the fixed point.

The state and adjoint equations are integrated using the classical
4th-order Runge-Kutta method with fixed time step dt.

References:
    [1] D.G.M. Anderson, "Iterative procedures for nonlinear integral
        equations," J. ACM, 12(4):547-560, 1965.
    [2] JAXopt Anderson acceleration implementation,
        https://github.com/google/jaxopt/tree/main (anderson.py).
"""

import functools
import operator
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

NUM_EVAL_DTYPE = 'int32'

tree_map = jax.tree_util.tree_map
tree_reduce = jax.tree_util.tree_reduce
tree_sub = functools.partial(tree_map, operator.sub)


def tree_average(trees, weights):
    """Return the linear combination of a list of pytrees.

    Args:
        trees: pytree of arrays with shape (m, ...)
        weights: array of shape (m,)

    Returns:
        a single pytree that is the weighted sum of all trees
    """
    return tree_map(lambda x: jnp.tensordot(weights, x, axes=1), trees)


def tree_add_scalar_mul(tree_x, scalar, tree_y):
    """Compute tree_x + scalar * tree_y."""
    return tree_map(lambda x, y: x + scalar * y, tree_x, tree_y)


_vdot = functools.partial(jnp.vdot, precision=jax.lax.Precision.HIGHEST)


def _vdot_safe(a, b):
    return _vdot(jnp.asarray(a), jnp.asarray(b))


def tree_vdot(tree_x, tree_y):
    """Compute the inner product <tree_x, tree_y>."""
    vdots = tree_map(_vdot_safe, tree_x, tree_y)
    return tree_reduce(operator.add, vdots)


def minimize_residuals(residual_gram, ridge):
    """Solve the constrained least-squares for Anderson mixing weights.

    Finds weights alpha_i >= 0 such that sum(alpha_i) = 1 and
    sum(alpha_i * r_i) is minimized, where r_i are the residuals.
    Uses a slack variable formulation with ridge regularization.

    Args:
        residual_gram: Gram matrix G[i,j] = <r_i, r_j>, shape (m, m)
        ridge: Tikhonov regularization parameter

    Returns:
        alphas: mixing weights including leading dummy variable
    """
    m = residual_gram.shape[0]
    residual_gram = residual_gram + ridge * jnp.eye(m)
    H = jnp.block([[jnp.zeros((1, 1)), jnp.ones((1, m))],
                    [jnp.ones((m, 1)), residual_gram]])
    c = jnp.zeros((m + 1)).at[0].set(1)
    alphas = jnp.linalg.solve(H, c)
    return alphas


def anderson_step(params_history, residuals_history,
                  residual_gram, ridge, beta):
    """Produce a new Anderson iterate from stored history.

    Args:
        params_history: pytree of shape (m, ...) storing previous iterates
        residuals_history: pytree of shape (m, ...) storing residuals
        residual_gram: Gram matrix of residuals, shape (m, m)
        ridge: regularization parameter
        beta: extrapolation step size

    Returns:
        extrapolated: new parameter estimate
    """
    alphas = minimize_residuals(residual_gram, ridge)
    alphas = alphas[1:]  # drop dummy variable (constraint satisfaction)
    pa = tree_average(params_history, alphas)
    ra = tree_average(residuals_history, alphas)
    extrapolated = tree_add_scalar_mul(pa, beta, ra)
    return extrapolated


def pytree_replace_elem(tree_batched, index, new_elems):
    """Replace element at position index in a batched pytree."""
    at_set = lambda x, elem: x.at[index].set(elem)
    return tree_map(at_set, tree_batched, new_elems)


def update_history(pos, params_history, residuals_history,
                   residual_gram, extrapolated, residual):
    """Update the Anderson acceleration history with a new iterate."""
    params_history = pytree_replace_elem(params_history, pos, extrapolated)
    residuals_history = pytree_replace_elem(residuals_history, pos, residual)
    new_row = jax.vmap(tree_vdot, in_axes=(0, None))(residuals_history, residual)
    residual_gram = residual_gram.at[pos, :].set(new_row)
    residual_gram = residual_gram.at[:, pos].set(new_row)
    error = jnp.sqrt(residual_gram[pos, pos])
    return params_history, residuals_history, residual_gram, error


class AndersonState(NamedTuple):
    """State of the Anderson-accelerated iteration.

    Attributes:
        iter_num: current iteration number
        error: L2 norm of current residual
        params_history: circular buffer of previous iterates
        residuals_history: circular buffer of residuals
        residual_gram: Gram matrix of stored residuals
        J_arr: objective functional values at each iteration
        err_arr: error values at each iteration
        aux: auxiliary data from the fixed-point function
        num_fun_eval: total number of function evaluations
    """
    iter_num: int
    error: float
    params_history: Any
    residuals_history: Any
    residual_gram: jnp.ndarray
    J_arr: jnp.ndarray
    err_arr: jnp.ndarray
    aux: Optional[Any] = None
    num_fun_eval: int = 0


class OptStep(NamedTuple):
    """A single optimization step result."""
    params: Any
    state: Any


class OptimalControl_AA:
    """Anderson-accelerated optimal control solver.

    Solves the two-point boundary value problem arising from Pontryagin's
    Maximum Principle using the forward-backward sweep method (FBSM),
    accelerated with Anderson acceleration.

    Args:
        dt: integration time step
        ts: start time
        tf: final time
        ic_s: initial condition for state equations
        ic_a: terminal condition for adjoint equations
        umax: maximum control value
        eq_state: state equation function f(x, u, par)
        eq_adj: adjoint equation function g(lmd, x, u, par)
        ustar: optimal control function u*(x, lmd)
        J: objective functional J(w, u)
        tol: convergence tolerance
        max_iter: maximum iterations
        unroll: if True, use scan-based loop for JIT compatibility
    """

    def __init__(self, dt, ts, tf, ic_s, ic_a, umax,
                 eq_state, eq_adj, ustar, J,
                 tol=1.0e-4, max_iter=10000, unroll=True):
        self.dt = dt
        self.ts = ts
        self.tf = tf
        self.len_t = jnp.floor((tf - ts) / dt).astype(jnp.int64) + 1
        self.len_t = self.len_t.item()
        self.t = jnp.linspace(ts, tf, self.len_t)
        self.ic_s = ic_s
        self.ic_a = ic_a
        self.umax = umax
        self.n_s = ic_s.shape[0]
        self.eq_state = eq_state
        self.eq_adj = eq_adj
        self.ustar = ustar
        self.J = J
        self.tol = tol
        self.max_iter = max_iter

        # Anderson acceleration hyperparameters
        self.history_size = 5
        self.ridge = 1.0e-6
        self.beta = 1.0

        # Build solvers
        self.fwd_solver = self.get_fwd_solver(self.dt, self.len_t, self.ic_s)
        self.bwd_solver = self.get_bwd_solver(self.dt, self.len_t, self.ic_a)
        self.fixed_pt_fun = self.get_fixed_pt_fun(tol=tol)
        self.run = self.get_runner()

    def get_fwd_solver(self, dt, len_t, ic_s):
        """Build a JIT-compiled forward state integrator (RK4)."""

        @jax.jit
        def fwd_solver(par, u_f):
            def fwd_step(carry, x):
                par, u, x_cur, i = carry
                u_cur = u.at[i].get()
                u_new = u.at[i + 1].get()
                u_h = 0.5 * (u_cur + u_new)

                k1 = self.eq_state(x_cur, u_cur, par)
                k2 = self.eq_state(x_cur + 0.5 * dt * k1, u_h, par)
                k3 = self.eq_state(x_cur + 0.5 * dt * k2, u_h, par)
                k4 = self.eq_state(x_cur + dt * k3, u_new, par)

                x_new = x_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return (par, u, x_new, i + 1), x_new

            carry = (par, u_f, ic_s, 0)
            _, xs = jax.lax.scan(fwd_step, carry, None, len_t - 1)
            return jnp.vstack([ic_s[None, :], xs])

        return fwd_solver

    def get_bwd_solver(self, dt, len_t, ic_a):
        """Build a JIT-compiled backward adjoint integrator (RK4)."""

        @jax.jit
        def bwd_solver(par, x_b, u_b):
            def bwd_step(carry, i):
                par, x, u, lmd_cur = carry
                u_cur = u.at[i].get()
                u_new = u.at[i - 1].get()
                u_h = 0.5 * (u_cur + u_new)
                x_cur = x.at[i].get()
                x_new = x.at[i - 1].get()
                x_h = 0.5 * (x_cur + x_new)

                k1 = self.eq_adj(lmd_cur, x_cur, u_cur, par)
                k2 = self.eq_adj(lmd_cur - 0.5 * dt * k1, x_h, u_h, par)
                k3 = self.eq_adj(lmd_cur - 0.5 * dt * k2, x_h, u_h, par)
                k4 = self.eq_adj(lmd_cur - dt * k3, x_new, u_new, par)

                lmd_new = lmd_cur - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return (par, x, u, lmd_new), lmd_new

            carry = (par, x_b, u_b, ic_a)
            _, ys = jax.lax.scan(bwd_step, carry, jnp.arange(len_t - 1, 0, -1))
            return jnp.vstack([ys[::-1], ic_a[None, :]])

        return bwd_solver

    def get_fixed_pt_fun(self, tol, w0=0.95, ep0=1.0e-6):
        """Build the fixed-point map for FBSM iteration.

        The relaxation weight follows a sigmoidal schedule:
            w(k) = 0.2 + 0.75 / (1 + exp(-0.2*(k-20)))
        In the update rule u <- w*u_old + (1-w)*u_new, w ramps from
        ~0.2 to ~0.95. Early iterations (small w) take large steps
        for rapid progress, while later iterations (large w) take
        small steps to suppress oscillation near the fixed point.
        """

        def fixed_pt_fun(u, par, itr):
            x_new = self.fwd_solver(par, u)
            lmd_new = self.bwd_solver(par, x_new, u)
            u_new = self.ustar(x_new, lmd_new)

            u_1norm = jnp.sum(jnp.abs(u), axis=0)
            ep1 = ep0 * (1.0 + u_1norm)
            err_new = jnp.sum(jnp.abs(u - u_new), axis=0) / (u_1norm + ep1)

            # Sigmoidal relaxation weight schedule
            w = 0.2 + 0.75 / (1.0 + jnp.exp(-0.2 * (itr - 20)))
            u_new = w * u + (1.0 - w) * u_new

            J_new = self.J(jnp.sum(x_new[:, 2:], axis=1), u_new)
            err1 = tol * jnp.sum(jnp.abs(u_new), axis=0) - jnp.sum(jnp.abs(u - u_new), axis=0)

            return u_new, (J_new, err1, err_new)

        return fixed_pt_fun

    def init_state(self, init_params, par) -> AndersonState:
        """Initialize the Anderson acceleration state."""
        m = self.history_size
        params_history = tree_map(
            lambda x: jnp.tile(x, [m] + [1] * x.ndim), init_params)
        residuals_history = tree_map(jnp.zeros_like, params_history)
        residual_gram = jnp.zeros((m, m))

        _, aux = self.fixed_pt_fun(init_params, par, 0)

        J_arr = jnp.zeros((self.max_iter,))
        err_arr = jnp.zeros((self.max_iter,))
        J_arr = J_arr.at[0].set(aux[0])
        err_arr = err_arr.at[0].set(10 ** 6.0)

        return AndersonState(
            iter_num=jnp.asarray(0),
            error=jnp.asarray(jnp.inf),
            params_history=params_history,
            residuals_history=residuals_history,
            residual_gram=residual_gram,
            aux=aux,
            J_arr=J_arr,
            err_arr=err_arr,
            num_fun_eval=jnp.array(1, NUM_EVAL_DTYPE))

    def update(self, params, state, par) -> OptStep:
        """Perform one iteration of Anderson-accelerated FBSM."""
        iter_num = state.iter_num
        is_not_init = jnp.greater_equal(iter_num, self.history_size)

        def perform_anderson_step(t):
            _, state = t
            extrapolated = anderson_step(
                state.params_history, state.residuals_history,
                state.residual_gram, self.ridge, self.beta)
            return extrapolated

        def use_param(t):
            return t[0]

        extrapolated = jax.lax.cond(
            is_not_init,
            perform_anderson_step,
            use_param,
            operand=(params, state))

        params_history = state.params_history
        residuals_history = state.residuals_history
        residual_gram = state.residual_gram
        J_arr = state.J_arr
        err_arr = state.err_arr

        pos = jnp.mod(state.iter_num, self.history_size)
        next_params, aux = self.fixed_pt_fun(extrapolated, par, state.iter_num + 1)

        residual = tree_sub(next_params, extrapolated)
        ret = update_history(pos, params_history, residuals_history,
                             residual_gram, extrapolated, residual)
        params_history, residuals_history, residual_gram, error = ret

        J_arr = J_arr.at[state.iter_num + 1].set(aux[0])
        err_arr = err_arr.at[state.iter_num + 1].set(aux[2])

        next_state = AndersonState(
            iter_num=state.iter_num + 1,
            error=error,
            params_history=params_history,
            residuals_history=residuals_history,
            residual_gram=residual_gram,
            aux=aux,
            J_arr=J_arr,
            err_arr=err_arr,
            num_fun_eval=state.num_fun_eval + 1)

        return OptStep(params=next_params, state=next_state)

    def get_runner(self):
        """Build the main optimization loop."""

        def body_fun(inputs):
            (params, state), par = inputs
            return self.update(params, state, par), par

        def cond_fun(inputs):
            _, state = inputs[0]
            return state.aux[1] < 0.0

        def while_loop_scan(init_val):
            def _iter(val):
                next_val = body_fun(val)
                next_cond = cond_fun(next_val)
                return next_val, next_cond

            def _fun(tup, it):
                val, cond = tup
                return jax.lax.cond(cond, _iter, lambda x: (x, False), val), it

            init = (init_val, cond_fun(init_val))
            return jax.lax.scan(_fun, init, None, length=self.max_iter)[0][0]

        while_fun = jax.jit(while_loop_scan)

        def run(par):
            """Run the optimization for a given parameter vector.

            Args:
                par: patient-specific parameters [k2, mu0, V1, k01, k12]

            Returns:
                OptStep: (params, state) tuple with converged solution
            """
            init_u = jnp.where(self.t < self.dt, self.umax, 0.0)
            state = self.init_state(init_u, par)
            opt_step = self.update(init_u, state, par)
            init_val = (opt_step, par)
            many_step = while_fun(init_val)[0]
            return many_step

        return run

    def postprocess(self, res, par):
        """Extract final trajectories from the converged solution.

        Args:
            res: OptStep from run()
            par: parameter vector used in the optimization

        Returns:
            w_star: optimal tumor weight trajectory
            u_star: optimal control trajectory
            q_star: optimal drug concentration trajectory (central compartment)
            J_star: optimal objective functional value
            J_arr: objective functional history over iterations
            is_conv: 1 if converged, 0 if max_iter reached
            err_arr: error history over iterations
        """
        u, state = res

        x = self.fwd_solver(par, u)
        lmd = self.bwd_solver(par, x, u)
        u_star = self.ustar(x, lmd)
        x_star = self.fwd_solver(par, u_star)

        w_star = jnp.sum(x_star[:, 2:], axis=1)
        q_star = x_star[:, 0]
        J_star = self.J(w_star, u_star)

        is_conv = int(state.iter_num < self.max_iter)

        print('Iteration: {:04d} | Error: {:.4f}'.format(state.iter_num, state.aux[1]))

        return w_star, u_star, q_star, J_star, state.J_arr, is_conv, state.err_arr
