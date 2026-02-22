"""
Robustness analysis of optimal dosing timing across virtual patients.

Produces manuscript Fig. 4 and Supplementary Fig. S2.

Loads the precomputed virtual cohort results from
results/scenario_results.hdf5 and visualizes how the optimal dosing
start day varies across parameter perturbations.

Fig. 4 (PK scenarios 1-3, varying k2, V1, k01):
    - Fig. 4a: grouped bar chart of coefficient of variation (CV) for
      input parameters vs. output start day
    - Fig. 4b: heatmap of optimal dosing schedules (150 virtual mice)

Fig. S2 (PD scenarios 4-6, varying k2, lambda0, V1, k01):
    - Fig. S2a: CV bar chart including lambda0
    - Fig. S2b: dosing schedule heatmap (150 virtual mice)

Prerequisite: run scripts/run_virtual_cohort.py first.

Output directory: results/figs/timing/

Usage:
    python -m scripts.run_timing
"""
import os
import random
import numpy as np

import matplotlib.pyplot as plt

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp

import h5py

from model.parameters import (nominal, k2, mu0, V1, k01, dt, tt)
from model.control import create_oc_problem
from analysis.utils import extract_on_intervals

random.seed(0)
np.random.seed(0)

plt.rc('font', family='Helvetica', size= 15)
plt.rcParams.update({"text.latex.preamble": r'\usepackage{sfmath, amsmath}'})


def plot_par_cv(parameters, cv_values, colors, k, loc, save_name):

    fig = plt.figure(dpi=300)
    ax = fig.add_subplot(1,1,1)

    x = np.arange(len(parameters))
    width = 0.25

    bars1 = ax.bar(x - width, cv_values[0], width, label=f'Scenario {1+k}', color=colors[0])
    bars2 = ax.bar(x, cv_values[1], width, label=f'Scenario {2+k}', color=colors[1])
    bars3 = ax.bar(x + width, cv_values[2], width, label=f'Scenario {3+k}', color=colors[2])
    bars = [bars1, bars2, bars3]
    for ii in range(3):
        for bar, val in zip(bars[ii], cv_values[ii]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=10)

    ax.set_ylabel('Coefficient of Variation (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(parameters,usetex=True)
    ax.legend(fontsize=12, loc=loc)
    ax.set_title('Input vs Output Variation')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylim(0, cv_values.max() * 1.2)
    plt.tight_layout()
    plt.savefig(f'{save_name}.png', bbox_inches='tight')
    plt.close()



def plot_timing(dict_sc, tt, k, save_name):

    all_u_opts = []
    for ii in range(3):
        sc = dict_sc[f'scenario_{ii+1+k}']
        u_opts = sc['u_opt']
        all_u_opts.append(u_opts)
    
    inj_days = jax.vmap(lambda u: jnp.interp(0.1*jnp.arange(241.),tt,u))(jnp.vstack(all_u_opts)).T

    fig = plt.figure(figsize=(6.4,4.8),dpi=300)
    ax = fig.add_subplot(1,1,1)
    im = ax.imshow(inj_days, aspect='auto', origin='lower')

    ax.set_ylabel('Time (days)', fontsize=15)
    ticks = np.array([0, 4, 5, 10, 15, 16, 20, 24])
    ax.set_yticks(ticks*10)
    ax.set_yticklabels([f'{label}' for label in ticks], fontsize=13)
    ax.set_xlabel('Virtual mouse ID', fontsize=15)
    ax.axvline(x=49.5, color='white', linewidth=2, linestyle='--')
    ax.axvline(x=99.5, color='white', linewidth=2, linestyle='--')

    ax.set_title('Optimal dosing schedules across parameter variations', pad=10)

    cbar = fig.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label('Dosing rate (mg/kg/day)', fontsize=11)
    cbar.set_ticks([0, 60000.])
    cbar.set_ticklabels(['0', '60'], fontsize=11)

    ax.text(25, 11, f'Scenario {1+k}', color='white', ha='center', fontsize=12)
    ax.text(75, 11, f'Scenario {2+k}', color='white', ha='center', fontsize=12)
    ax.text(125, 11, f'Scenario {3+k}', color='white', ha='center', fontsize=12)

    plt.tight_layout()
    plt.savefig(f'{save_name}.png', bbox_inches='tight')
    plt.close()


def main():

    par = jnp.array(nominal)
    problem = create_oc_problem(max_iter=500)
    res = problem.run(par=par)
    _, u_star, _, _, _, _, _ = problem.postprocess(res, par)
    t_rep = extract_on_intervals(u_star)[0][0]*dt

    save_dir = './results/figs/timing'
    os.makedirs(save_dir, exist_ok=True)

    hdf5_path = 'results/scenario_results.hdf5'

    dict_sc = {}
    with h5py.File(hdf5_path, 'r') as f:
        for grp_name in f:
            dict_sc[grp_name] = {}
            for dset_name in f[grp_name]:
                dict_sc[grp_name][dset_name] = np.array(f[grp_name][dset_name])

    colors = ['#4169E1', '#FF7F50', '#3CB371', '#DAA520', '#FF1493', '#2F4F4F']

    # Plot Fig4a
    parameters = [r'$k_2$', r'$V_1$', r'$k_{01}$', 'Start day']

    cv_values = []
    for i in range(3):
        grp_name = f'scenario_{i+1}'

        u_opts = dict_sc[grp_name]['u_opt']
        start_times = []
        for jj in range(u_opts.shape[0]):
            start_times.append(extract_on_intervals(u_opts[jj])[0][0] * dt) 

        par_ii = dict_sc[grp_name]['par'][:,[0,2,3]]
        cv = [100.*(par_ii[:,0].max()-par_ii[:,0].min())/k2,
            100.*(par_ii[:,1].max()-par_ii[:,1].min())/V1,
            100.*(par_ii[:,2].max()-par_ii[:,2].min())/k01,
            100.*(max(start_times)-min(start_times))/t_rep
        ]
        cv_values.append(cv)
    cv_values = np.asarray(cv_values)

    plot_par_cv(parameters, cv_values, colors[:3], 0, loc='upper right', save_name=os.path.join(save_dir, 'fig4a'))

    # Plot Fig4b
    plot_timing(dict_sc, tt, 0, save_name=os.path.join(save_dir, 'fig4b'))


    # Plot FigS2a
    parameters = [r'$k_2$', r'$\lambda_0$', r'$V_1$', r'$k_{01}$', 'Start day']
    
    cv_values = []
    for i in range(3):
        grp_name = f'scenario_{i+4}'

        u_opts = dict_sc[grp_name]['u_opt']
        start_times = []
        for jj in range(u_opts.shape[0]):
            start_times.append(extract_on_intervals(u_opts[jj])[0][0] * dt) 

        par_ii = dict_sc[grp_name]['par'][:,[0,1,2,3]]
        cv = [100.*(par_ii[:,0].max()-par_ii[:,0].min())/k2,
            100.*(par_ii[:,1].max()-par_ii[:,1].min())/mu0,
            100.*(par_ii[:,2].max()-par_ii[:,2].min())/V1,
            100.*(par_ii[:,3].max()-par_ii[:,3].min())/k01,
            100.*(max(start_times)-min(start_times))/t_rep
        ]
        cv_values.append(cv)
    cv_values = np.asarray(cv_values)

    plot_par_cv(parameters, cv_values, colors[3:], 3, loc='center right', save_name=os.path.join(save_dir, 'figs2a'))

    # Plot Fig S2b
    plot_timing(dict_sc, tt, 3, save_name=os.path.join(save_dir, 'figs2b'))


if __name__ == "__main__":
    main()
