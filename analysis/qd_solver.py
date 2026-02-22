"""
Quasi-daily (QD) dosing schedule solver.

Simulates the Simeoni model under piecewise-constant bolus dosing schedules
(e.g., once-daily, weekly) by integrating the ODE between administration
times using JAX's adaptive ODE solver (Dormand-Prince).
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.ode import odeint as jodeint

from model.parameters import w0, dt as default_dt


def generate_schedule(adm_arr, end_time, dt=None):
    """Generate a piecewise integration schedule for bolus dosing.

    Divides [0, end_time] into sub-intervals defined by administration
    times, with each sub-interval discretized uniformly.

    Args:
        adm_arr: array of administration times [d]
        end_time: final simulation time [d]
        dt: time step for discretization (default: model dt)

    Returns:
        schedule: tuple (tspans, N_split, N_time) where
            tspans[i] = linspace from interval i start to end
            N_split = number of intervals
            N_time = points per interval
    """
    if dt is None:
        dt = default_dt

    arr = jnp.append(adm_arr, end_time)
    arr = jnp.append(0.0, arr)

    N_time = jnp.max(jnp.floor((arr[1:] - arr[:-1]) / dt)).astype(jnp.int64).item() + 1
    tspans = (lambda a, b: jnp.linspace(a, b, num=N_time))(arr[:-1], arr[1:]).T
    N_split = tspans.shape[0]

    return (tspans, N_split, N_time)


def get_qd_solver(schedule, dydt, init_dose=True, dose_max=60000.0):
    """Create a JIT-compiled solver for bolus dosing schedules.

    Integrates the uncontrolled Simeoni ODE between administration times,
    adding a bolus dose at each administration.

    Args:
        schedule: tuple from generate_schedule()
        dydt: ODE right-hand side function f(y, t, par)
        init_dose: if True, apply first dose at t=0
        dose_max: dose amount per administration [mug/kg]

    Returns:
        solver: JIT-compiled function (carry, par) -> (carry, w(t), q(t))
            where w(t) is tumor weight and q(t) is drug amount in central
            compartment, both interpolated to uniform time grid.
    """
    tspans, N_split, N_time = schedule

    output_dt = 0.0005
    end_time = schedule[0][-1][-1]
    output_n = jnp.floor(end_time / output_dt).astype(jnp.int64).item() + 1
    output_time = jnp.linspace(0.0, end_time, output_n)

    pred_time = jnp.append(jnp.array((0.0,)), schedule[0][:, 1:].reshape(-1))

    Dose = np.array([dose_max, 0.0, 0.0, 0.0, 0.0, 0.0])
    if init_dose:
        ic_s = jnp.array([0.0, 0.0, w0, 0.0, 0.0, 0.0]) + Dose
    else:
        ic_s = jnp.array([0.0, 0.0, w0, 0.0, 0.0, 0.0])

    sol_reserved = jnp.zeros((N_split, N_time - 1, 6))
    init_val = (sol_reserved, ic_s)

    @jax.jit
    def ode_solver(carry, par):
        def body_fun(i, state):
            sol_cur, IC_cur = state
            sol = jodeint(dydt, IC_cur, tspans[i], par, rtol=1e-9, atol=1e-9)
            IC_next = sol.at[-1, :].get() + Dose
            sol_next = sol_cur.at[i].set(sol.at[1:, :].get())
            return (sol_next, IC_next)

        sols, _ = jax.lax.fori_loop(0, N_split, body_fun, init_val)

        sol = jnp.vstack([ic_s[None, :], sols.reshape(-1, 6)])
        wt = jnp.sum(sol.at[:, 2:].get(), axis=1)

        wt = jnp.interp(output_time, pred_time, wt)
        qt = jnp.interp(output_time, pred_time, sol[:, 0])

        return carry, wt, qt

    return ode_solver
