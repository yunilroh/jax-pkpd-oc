"""
Utility functions for post-processing optimal control results.
"""

import numpy as np
import jax.numpy as jnp

from model.parameters import C_p, tt, Umax, C1


def extract_on_intervals(u):
    """Extract dosing on/off intervals from a bang-bang control signal.

    Identifies contiguous blocks where u > 0 (active dosing) and returns
    their start and end indices.

    Args:
        u: control signal array (bang-bang: either umax or 0)

    Returns:
        on_intervals: list of [start_idx, end_idx] pairs for active dosing blocks
    """
    n = len(u)
    t_indp = np.arange(n - 1)
    t_indn = np.arange(n - 1) + 1
    u_diff = np.asarray(u[1:] - u[:-1])

    on_start = t_indn[u_diff > 0]
    on_end = t_indp[u_diff < 0]

    if len(on_start) == len(on_end):
        if u[0] > 0:
            on_start = np.append(np.array([0]), on_start)
            on_end = np.append(on_end, np.array([n - 1]))
        else:
            pass  # off at start and end — intervals already correct
    elif len(on_start) > len(on_end):
        on_end = np.append(on_end, np.array([n - 1]))
    else:
        on_start = np.append(np.array([0]), on_start)

    on_intervals = []
    for s, f in zip(on_start, on_end):
        on_intervals.append([s, f])

    return on_intervals


def compute_3_metrics(w):
    """Compute three treatment outcome metrics.

    Args:
        w: tumor weight trajectory w(t)

    Returns:
        w_T: terminal tumor weight w(tf)
        burden: cumulative tumor burden integral w(t) dt
        J: objective functional C_p * w(tf) + integral w(t) + C1*u(t) dt
    """
    w_T = w[-1]
    burden = jnp.trapz(w, tt)
    J = C_p * w_T + burden + Umax*C1
    return w_T, burden, J
