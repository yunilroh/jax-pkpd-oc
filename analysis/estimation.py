"""
Experimental data loading and baseline simulation.

Loads tumor weight and drug concentration data from the Simeoni et al.
Drug A-A2780 xenograft experiment, and runs a baseline once-daily (QD)
dosing simulation using scipy's odeint for comparison.
"""

import os
import numpy as np
import pandas as pd
from scipy.integrate import odeint

from model.parameters import (k01, k21, k12, V1, k1, k2,
                               mu0 as lambda0, mu1 as lambda1,
                               psi, w0_experiment)


def estim_results(data_dir=None):
    """Load experimental data and compute baseline QD simulation.

    Args:
        data_dir: path to directory containing ctrl.csv, qd11.csv, conc.csv.
                  Defaults to ./data/ relative to pk_pd_oc root.

    Returns:
        df_all: dict with experimental data
            {'w_un': {'time', 'val'}, 'w_tr': {'time', 'val'}, 'conc': {'time', 'val'}}
        t: time array shifted to treatment start (day 0 = treatment start)
        w_un: uncontrolled (no treatment) tumor weight trajectory
        wt: baseline QD-treated tumor weight trajectory
        ct: baseline QD drug concentration trajectory
    """
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    t_tr = 9.0  # treatment starts at day 9 of experiment

    df_ctrl = pd.read_csv(os.path.join(data_dir, "ctrl.csv"), sep=",", encoding="utf-8", index_col=0)
    df_qd11 = pd.read_csv(os.path.join(data_dir, "qd11.csv"), sep=",", encoding="utf-8", index_col=0)
    df_conc = pd.read_csv(os.path.join(data_dir, "conc.csv"), sep=",", encoding="utf-8", index_col=0)

    df_all = {
        'w_un': {'time': df_ctrl['time'].values - t_tr, 'val': df_ctrl['weight'].values},
        'w_tr': {'time': df_qd11['time'].values - t_tr, 'val': df_qd11['weight'].values},
        'conc': {'time': df_conc['time'].values, 'val': df_conc['conc'].values / 1000.0}
    }

    # Scipy ODE for baseline simulation (no drug input, closed-form dosing)
    def simeoni_scipy(y, t):
        q1, q2, x1, x2, x3, x4 = y
        w = sum(y[2:])
        c = q1 / V1

        dq1 = -(k01 + k21) * q1 + k12 * q2
        dq2 = k21 * q1 - k12 * q2
        dx1 = lambda0 * x1 / (1 + ((lambda0 / lambda1) * w) ** psi) ** (1 / psi) - k2 * c * x1
        dx2 = k2 * c * x1 - k1 * x2
        dx3 = k1 * (x2 - x3)
        dx4 = k1 * (x3 - x4)
        return [dq1, dq2, dx1, dx2, dx3, dx4]

    ts = 0.0
    tf = 33.0
    dt = 0.0005
    t = np.linspace(ts, tf, np.floor((tf - ts) / dt).astype(np.int64) + 1)

    t_pts = np.arange(8.0, 21.0)
    t_pts[0] = ts
    t_pts[-1] = tf

    Dose = np.array([60000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    IC = np.array([0.0, 0.0, w0_experiment, 0.0, 0.0, 0.0])

    # Uncontrolled growth
    sol_un = odeint(simeoni_scipy, IC, t)
    w_un = np.sum(sol_un[:, 2:], axis=1)

    # QD baseline: 11 daily bolus doses starting at day 8
    sols = [IC[None, :]]
    for tt0, tt1 in zip(t_pts[:-1], t_pts[1:]):
        tspan = np.linspace(tt0, tt1, np.floor((tt1 - tt0) / dt).astype(np.int64) + 1)
        sol = odeint(simeoni_scipy, IC, tspan)
        IC = sol[-1] + Dose
        sols.append(sol[1:])

    sol_tr = np.vstack(sols)
    ct = sol_tr[:, 0] / V1
    wt = np.sum(sol_tr[:, 2:], axis=1)

    return df_all, t - t_tr, w_un, wt, ct
