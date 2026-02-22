"""
Partial Rank Correlation Coefficient (PRCC) sensitivity analysis.

Produces manuscript Fig. 3.

Generates 10,000 parameter sets via Sobol quasi-Monte Carlo sampling
(+/-20% around nominal values for all 8 PK/PD parameters), simulates
QD dosing for each set, and computes PRCC of terminal tumor weight
with respect to each parameter. Identifies the most influential
parameters for subsequent virtual cohort scenarios.

Fig. 3: bar chart of PRCC values for k01, k21, k12, V1, k1, k2,
    lambda0, lambda1.

Output directory: results/figs/prcc/

Usage:
    python -m scripts.run_prcc
"""
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
from jax.experimental.ode import odeint as jodeint
import chaospy as cp

from model.parameters import (k01, k21, k12, V1, k1, k2,
                               mu0 as lambda0, mu1 as lambda1,
                               psi, w0)
from analysis.qd_solver import generate_schedule

random.seed(0)
np.random.seed(0)

plt.rc('font', family='Helvetica', size= 15)
plt.rcParams.update({"text.latex.preamble": r'\usepackage{sfmath}'})


def compute_prcc(df_rank_p:pd.DataFrame, yy):
    # yy = df_rank_y['metric'].values # (N,)
    idxx = df_rank_p.columns.values

    def reg_func(_x, _y):
        return np.linalg.pinv(_x).dot(_y)

    prcc_list = []
    pval_list = []
    for ii in idxx:
        xj = df_rank_p.drop(ii, axis=1).values
        xj = np.c_[np.ones(len(xj)), xj] # (N,k)
        hat_p = reg_func(xj, df_rank_p[ii].values) # (k,)
        hat_y = reg_func(xj, yy) # (k,)
        F1 = df_rank_p[ii].values - xj.dot(hat_p) # (N,)
        G1 = yy - xj.dot(hat_y) # (N,)

        p_corr, pvalue = stats.pearsonr(F1, G1)
        prcc_list.append(p_corr)
        pval_list.append(pvalue)

    return prcc_list, pval_list


def compute_prccs(dff:pd.DataFrame, pars:list, aggregate_metrics:list):
    df_rank_p = pd.DataFrame()
    for par in pars:
        df_rank_p[par] = dff[par].rank(method='min', ascending=False)

    df_rank_y = pd.DataFrame()
    for metrics in aggregate_metrics:
        df_rank_y[metrics] = dff[metrics].rank(method='min', ascending=False)

    prcc_list = []
    pval_list = []
    for metrics in aggregate_metrics:
        prccs, pvals = compute_prcc(df_rank_p, df_rank_y[metrics].values)
        prcc_list.append(prccs)
        pval_list.append(pvals)

    return prcc_list, pval_list


def generate_parametersets_global_sensitivity(nominal, len_permut, permuted_pars, n_sims):
    samples = cp.generate_samples(order = n_sims,
                                  domain = len(permuted_pars),
                                  rule = 'sobol')
    par_list = []
    for par_i, par in enumerate(permuted_pars):
        par_list.append(nominal[par_i] * ((1-len_permut/2) + len_permut * samples[par_i, :]))

    return jnp.array(par_list).T


def get_ode_solver(schedule):

    tspans, N_split, N_time = schedule

    output_dt = 0.001
    end_time = schedule[0][-1][-1]
    output_n = jnp.floor(end_time/output_dt).astype(jnp.int64).item() + 1
    output_time = jnp.linspace(0.0, end_time, output_n)

    pred_time = jnp.append(jnp.array((0.0,)), schedule[0][:,1:].reshape(-1))
    
    Dose = np.array([60000., 0., 0., 0., 0., 0.])
    ic_s = jnp.array([0., 0., w0, 0., 0., 0.]) + Dose
    
    sol_reserved = jnp.zeros((N_split,N_time-1,6))
    init_val = (sol_reserved, ic_s)

    def dydt(x, t, par):
    
        k01, k21, k12, V1, k1, k2, lambda0, lambda1 = par
            
        q1, q2, x1, x2, x3, x4 = x
        w = jnp.sum(x[2:])
        c = q1/V1

        dq1 = -(k01 + k21)*q1 + k12*q2
        dq2 = k21*q1 - k12*q2 
    
        dx1 = lambda0*x1/( 1.0 + ((lambda0/lambda1)*w)**psi )**(1/psi) - k2*c*x1
        dx2 = k2*c*x1 - k1*x2
        dx3 = k1*(x2 - x3)
        dx4 = k1*(x3 - x4)

        return jnp.stack([dq1, dq2, dx1, dx2, dx3, dx4])
    
    @jax.jit
    def ode_solver(carry, par):
  
        def body_fun(i, state):

            sol_cur, IC_cur = state
            
            sol = jodeint(dydt, IC_cur, tspans[i], par)
            IC_next = sol.at[-1,:].get() + Dose
            sol_next = sol_cur.at[i].set(sol.at[1:,:].get())
            return (sol_next, IC_next)
        
        sols,_ = jax.lax.fori_loop(0, N_split, body_fun, init_val)
        sol = jnp.vstack([ic_s[None,:], sols.reshape(-1,6)])

        ct = sol.at[:,0].get()/par.at[3].get()
        wt = jnp.sum(sol.at[:,2:].get(), axis=1)

        ct = jnp.interp(output_time, pred_time, ct)
        wt = jnp.interp(output_time, pred_time, wt)
        
        return carry, jnp.stack([ct, wt])

    return ode_solver

# Plot Fig3
def main():
    save_dir = './results/figs/prcc'
    os.makedirs(save_dir, exist_ok=True)
    save_name = os.path.join(save_dir, 'fig3')
    
    nominal = [k01, k21, k12, V1, k1, k2, lambda0, lambda1]
    permuted_pars = ['k01', 'k21', 'k12', 'V1',
                    'k1', 'k2', 'lambda0', 'lambda1']
    labels=[r'$k_{01}$', r'$k_{21}$',r'$k_{12}$',r'$V_1$',r'$k_1$',r'$k_2$',r'$\lambda_0$',r'$\lambda_1$']
    len_permut = 0.4 
    n_sims = 10000

    par_arr = generate_parametersets_global_sensitivity(nominal, len_permut, permuted_pars, n_sims)

    dt = 0.001
    tf = 14.0 
    schedule = generate_schedule(adm_arr=jnp.arange(1,11), end_time=tf, dt=dt)

    ode_solver = get_ode_solver(schedule)
    _, sols = jax.lax.scan(ode_solver, 0, par_arr)
    wts = sols[:,1,:]

    df = pd.DataFrame(data=par_arr, columns=permuted_pars)
    df['w'] = wts[:,-1]
    prcc_list, pval_list = compute_prccs(df, permuted_pars, ['w'])


    fig = plt.figure(dpi=300)
    ax = fig.add_subplot(1,1,1)
    ax.bar(np.arange(len(prcc_list[0])), prcc_list[0])
    ax.set_ylim(-1.,1.)
    ax.set_xticks(np.arange(len(prcc_list[0])), labels=labels, usetex=True)
    plt.tight_layout()
    plt.savefig(f'{save_name}.png', bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    main()