"""
Therapeutic efficacy analysis of optimal vs. baseline dosing.

Produces manuscript Fig. 5 and Supplementary Fig. S3.

Loads the precomputed virtual cohort results from
results/scenario_results.hdf5 and compares the relative tumor burden
reduction (J_r) between QD baseline and personalized optimal dosing
for each virtual mouse.

Fig. 5 (PK scenarios 1-3):
    - Left column: scatter plots of J_r(optimal) colored by efficacy,
      with axes showing the two varied parameters per scenario
    - Right column: paired jitter + box plots comparing J_r(baseline)
      vs. J_r(optimal)

Fig. S3 (PD scenarios 4-6): same layout as Fig. 5.

Prerequisite: run scripts/run_virtual_cohort.py first.

Output directory: results/figs/efficacy/

Usage:
    python -m scripts.run_efficacy
"""
import os
import random
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

import jax
jax.config.update('jax_enable_x64', True)

import h5py

from model.parameters import labels

random.seed(0)
np.random.seed(0)

plt.rc('font', family='Helvetica', size= 15)
plt.rcParams.update({"text.latex.preamble": r'\usepackage{sfmath, amsmath}'})

def scatter_J(par_arr, J_ratio_o, num_permut, cmap, vmin, vmax, save_name):

    fig = plt.figure(figsize=(6,5), dpi=300)
    ax = fig.add_subplot(1,1,1)

    cs = ax.scatter(par_arr[:,num_permut[0]], par_arr[:,num_permut[1]], c=J_ratio_o, marker='o', s=120, linewidth=0, cmap=cmap, vmin=vmin, vmax=vmax)
    
    ax.set_xlabel(labels[num_permut[0]], usetex=True, fontsize=15)
    ax.set_ylabel(labels[num_permut[1]], usetex=True, fontsize=15)
    fig.colorbar(cs,fraction=0.046, pad=0.04, format="%03.1f")

    plt.tight_layout()
    plt.savefig(f'{save_name}.png', bbox_inches='tight')
    plt.close()


def plot_jitter_sp(y_list, sigma, save_name):

    fig = plt.figure(dpi=300)
    ax = fig.add_subplot(1,1,1)

    xs = []
    ys = []
    for i in range(len(y_list)):
        y_i = y_list[i]
        x_i = 1 + i + sigma*np.random.randn(len(y_i))
        xs.append(x_i)
        ys.append(y_i)


    for i in range(len(y_list)):
        ax.scatter(xs[i], ys[i],
                   color='k', s=15, linewidth=0)
        
    for i in range(len(xs[0])):
        ax.plot([xs[0][i],xs[1][i]],[ys[0][i],ys[1][i]], color='grey', alpha=0.5)
    
        
    ax.boxplot(y_list, widths=0.7, labels=['Baseline', 'Optimal'])    
    ax.grid(False)
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylabel(r'$\mathcal{J}_r$')
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    
    plt.tight_layout()
    plt.savefig(f'{save_name}.png', bbox_inches='tight')
    plt.close()


def plot_efficacy(dict_sc, cmap, vmin, vmax, k, save_name):
    for i in range(3):
        grp_name = f'scenario_{i+1+k}'
        print(f'====== {grp_name} =====')

        # Left Column
        j_min = min(dict_sc[grp_name]['J_r_opt'])
        j_max = max(dict_sc[grp_name]['J_r_opt'])
        print(f'J_opt in [{j_min:.2f}, {j_max:.2f}]')
        scatter_J(dict_sc[grp_name]['par'], dict_sc[grp_name]['J_r_opt'], dict_sc[grp_name]['num_permut'], cmap=cmap, vmin=vmin, vmax=vmax, save_name=f'{save_name}_{2*i}')

        # Right Column
        j_basline = np.median(dict_sc[grp_name]['J_r_base'])
        j_optimal = np.median(dict_sc[grp_name]['J_r_opt'])
        j_improve = 100*(np.mean(dict_sc[grp_name]['J_r_opt']/dict_sc[grp_name]['J_r_base'])-1)
        print(f'Baseline: {j_basline:.2f}, Optimal: {j_optimal:.2f}, Mean improvement: {j_improve:.2f}')
        
        plot_jitter_sp([dict_sc[grp_name]['J_r_base'], dict_sc[grp_name]['J_r_opt']], sigma=0.1, save_name=f'{save_name}_{2*i+1}')


def main():
    save_dir = './results/figs/efficacy'
    os.makedirs(save_dir, exist_ok=True)

    hdf5_path = 'results/scenario_results.hdf5'

    dict_sc = {}
    with h5py.File(hdf5_path, 'r') as f:
        for grp_name in f:
            dict_sc[grp_name] = {}
            for dset_name in f[grp_name]:
                dict_sc[grp_name][dset_name] = np.array(f[grp_name][dset_name])

    # Plot Fig5
    plot_efficacy(dict_sc, cmap='PiYG', vmin=41.0, vmax=55.0, k=0, save_name=os.path.join(save_dir, 'fig5'))

    # Plot FigS3
    plot_efficacy(dict_sc, cmap=sns.color_palette("magma", as_cmap=True), vmin=49.0, vmax=59.0, k=3, save_name=os.path.join(save_dir, 'figs3'))


if __name__ == "__main__":
    main()
