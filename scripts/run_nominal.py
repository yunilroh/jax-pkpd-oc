"""
Solve the optimal control problem for nominal parameters and compare
dosing strategies.

Produces manuscript Fig. 2, Supplementary Fig. S1, Table 1, and Table S1.

Fig. 2: Comparison of four dosing timing strategies (control, early,
    late, optimal) under continuous infusion.
    - Fig. 2a: tumor weight and cumulative burden trajectories
    - Fig. 2b: bar chart of terminal weight, cumulative burden, and
      objective functional J(u)

Fig. S1: Comparison of three delivery modes (continuous, daily bolus,
    weekly bolus) across three timing windows (early, optimal, late),
    all with the same total dose (660,000 mug/kg).
    - Panels 0-2: tumor weight trajectories
    - Panels 3-5: drug concentration profiles

Table 1:  Terminal weight, cumulative burden, and J(u) for four timing
    strategies (printed to stdout).

Table S1: Objective functional J(u) for 9 dosing configurations
    (3 timing windows x 3 delivery modes, printed to stdout).

Output directory: results/figs/nominal/

Usage:
    python -m scripts.run_nominal
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp

from model.parameters import nominal, tt, umax, V1, tf, dt, C1, C_p
from model.equations import simeoni, compute_J
from model.control import create_oc_problem
from analysis.estimation import estim_results
from analysis.qd_solver import get_qd_solver, generate_schedule
from analysis.utils import compute_3_metrics

plt.rc('font', family='Helvetica', size= 15)
plt.rcParams.update({"text.latex.preamble": r'\usepackage{sfmath, amsmath}'})

# Color scheme
colors = {
        'control': '#808080',     
        'baseline': '#FF8C00',    
        'optimal': '#DC143C',      
        'early': '#4682B4',        
        'late': '#9370DB',        
        'daily': '#2CA02C',
        'weekly': '#8C564B'
}

styles = {
        'control': '-',
        'baseline': '-',
        'optimal': '-',
        'early': '--',
        'late': ':',
        'daily': '-',
        'weekly': '-'
}

widths = {
        'control': 2.0,
        'baseline': 2.0,
        'optimal': 3.5,
        'early': 3.0,
        'late': 3.0,
        'daily': 2.0,
        'weekly': 2.0
}


def plot_fig2a(t, df_all, w_list, t_star_s, t_star_e, save_name):

    timing_s = [[9.2, 91.],
                [9.7, 94.],
                [10.2, 97.]]
    timing_e = [[9.5, 93.],
                [10.0, 96.],
                [10.5, 99.]]

    for i in range(2):
        fig = plt.figure(dpi=300)
        ax = fig.add_subplot(1,1,1)
        
        if i==0:
            ax.plot(t, w_list[0][i], color=colors['control'], 
            linestyle=styles['control'], linewidth=widths['control'])
            ax.plot(t, w_list[1][i], color=colors['baseline'],
                    linestyle=styles['baseline'], linewidth=widths['baseline'])
            ax.plot(df_all['w_un']['time'], df_all['w_un']['val'], 's', color=colors['control'], markersize=7)
            ax.plot(df_all['w_tr']['time'], df_all['w_tr']['val'], 'v', color=colors['baseline'], markersize=7)
            ax.plot([],[],'s-', color=colors['control'], label='Control')
            ax.plot([],[],'v-', color=colors['baseline'], label='QD baseline')
        else:
            ax.plot(t, w_list[0][i], color=colors['control'], 
            linestyle=styles['control'], linewidth=widths['control'], label='Control')
            ax.plot(t, w_list[1][i], color=colors['baseline'],
                    linestyle=styles['baseline'], linewidth=widths['baseline'], label='QD baseline')

        ax.plot(t, w_list[2][i], color=colors['early'],
                linestyle=styles['early'], linewidth=widths['early'], label='Early dosing')   
        ax.plot(t, w_list[3][i], color=colors['late'],
                linestyle=styles['late'], linewidth=widths['late'], label='Late dosing')
        ax.plot(t, w_list[4][i], color=colors['optimal'],
                linestyle=styles['optimal'], linewidth=widths['optimal'], label='Optimal')

        ax.fill_between([0.0, 11.0], [timing_s[0][i], timing_s[0][i]], [timing_e[0][i], timing_e[0][i]], color=colors['early'], alpha=0.9)
        ax.fill_between([t_star_s, t_star_e], [timing_s[1][i], timing_s[1][i]], [timing_e[1][i], timing_e[1][i]], color=colors['optimal'], alpha=0.9)
        ax.fill_between([13.0, 24.0], [timing_s[2][i], timing_s[2][i]], [timing_e[2][i], timing_e[2][i]], color=colors['late'], alpha=0.9)

        ax.set_xlim([0, 25])
        ax.legend(loc='center left')
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_major_formatter('{x:.0f}')
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_xlabel('Time (days)')

        if i==0:
            ax.set_ylabel('Tumor weight (g)')
            ax.set_yticks(jnp.arange(10))
            ax.set_ylim([0,11])
        else:
            ax.set_ylabel('Cumulative burden (g·days)')
            ax.set_ylim([0,100])


        plt.tight_layout()
        plt.savefig(f'{save_name}_{i}.png', bbox_inches='tight')
        plt.close()


def plot_fig2b(metrics, save_name):
    x_list = ['Baseline', 'Early', 'Late', 'Optimal']
    color_list = [colors[id.lower()] for id in x_list]
    title_list = ['Terminal weight', 'Cumulative burden', 'Objective functional']

    fig = plt.figure(figsize=(13, 4), dpi=300)

    for i in range(3):
        ax = fig.add_subplot(1,3,i+1)
        ax.bar(x_list, metrics[:,i], color = color_list)
        idx_min_sch = np.argmin(metrics[:,i])
        ax.plot(idx_min_sch, 1.1*metrics[idx_min_sch,i], '*', color = 'k', markersize=15)
        ax.set_title(title_list[i])
        ax.spines[['right', 'top']].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{save_name}.png', bbox_inches='tight')


def plot_figs1(t, w_ctrl, w_base, df_all, list_w, t_data, ct, list_c, save_name):

    labels = ['Early', 'Optimal', 'Late']

    for i in range(3):
        fig = plt.figure(dpi=300)
        ax = fig.add_subplot(1,1,1)

        ax.plot(t, w_ctrl, color=colors['control'], 
                linestyle=styles['control'], linewidth=widths['control'])
        ax.plot(t, w_base, color=colors['baseline'],
                linestyle=styles['baseline'], linewidth=widths['baseline'])
        ax.plot(df_all['w_un']['time'], df_all['w_un']['val'], 's', color=colors['control'], markersize=7)
        ax.plot(df_all['w_tr']['time'], df_all['w_tr']['val'], 'v', color=colors['baseline'], markersize=7)
        ax.plot([],[],'s-', color=colors['control'], label='Control')
        ax.plot([],[],'v-', color=colors['baseline'], label='QD baseline')

        ax.plot(t, list_w[i][0], color=colors[labels[i].lower()],
            linestyle=styles[labels[i].lower()], linewidth=widths[labels[i].lower()], label=f'{labels[i]} conti')
        ax.plot(t, list_w[i][1], color=colors['daily'],
                linestyle=styles['daily'], linewidth=widths['daily'], label=f'{labels[i]} daily')
        ax.plot(t, list_w[i][2], color=colors['weekly'],
                linestyle=styles['weekly'], linewidth=widths['weekly'], label=f'{labels[i]} weekly')
        
        ax.set_xlim([0, 25])
        ax.legend(loc='upper left')
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_major_formatter('{x:.0f}')
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_xlabel('Time (days)')
        ax.set_ylabel('Tumor weight (g)')
        ax.set_yticks(np.arange(10))
        ax.set_ylim([0,9])

        plt.tight_layout()
        plt.savefig(f'{save_name}_{i}.png', bbox_inches='tight')
        plt.close()

        
        fig = plt.figure(dpi=300)
        ax = fig.add_subplot(1,1,1)

        ax.plot(t_data, ct, color=colors['baseline'],
                linestyle=styles['baseline'], linewidth=widths['baseline'])
        ax.plot(df_all['conc']['time'], df_all['conc']['val'], 'v', color=colors['baseline'], markersize=7)
        ax.plot([],[],'v-', color=colors['baseline'], label='QD baseline')

        ax.plot(t, list_c[i][0], color=colors[labels[i].lower()],
                linestyle=styles[labels[i].lower()], linewidth=widths[labels[i].lower()], label=f'{labels[i]} conti')
        ax.plot(t, list_c[i][1], color=colors['daily'],
                linestyle=styles['daily'], linewidth=widths['daily'], label=f'{labels[i]} daily')
        ax.plot(t, list_c[i][2], color=colors['weekly'],
                linestyle=styles['weekly'], linewidth=widths['weekly'], label=f'{labels[i]} weekly')

        ax.set_xlim([0, 25])
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_major_formatter('{x:.0f}')
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_xlabel('Time (days)')
        ax.set_ylabel('Conc ($\mu$g/mL)')
        ax.set_ylim([0.0001, 300.0])
        
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(f'{save_name}_{i+3}.png', bbox_inches='tight')
        plt.close()



def main():
    par = jnp.array(nominal)

    # ---- Solve optimal control problem ----
    problem = create_oc_problem(max_iter=500)
    res = problem.run(par=par)
    w_star, u_star, q_star, J_star, J_arr, is_conv, err_arr = problem.postprocess(res, par)

    print(f'\n=== Nominal Optimal Control Results ===')
    print(f'J* = {J_star:.3f}')
    print(f'Converged: {bool(is_conv)}')
    print(f'Total dose: {jnp.trapz(u_star, tt):.0f} mug/kg')

    # ---- Comparison strategies ----
    # Early dosing: days 0-11
    u_early = umax * jnp.where(tt <= 11.0, 1.0, 0.0)
    x_early = problem.fwd_solver(par, u_early)
    w_early = jnp.sum(x_early[:, 2:], axis=1)

    # Late dosing: days 13-24
    u_late = umax * jnp.where(tt >= 13.0, 1.0, 0.0)
    x_late = problem.fwd_solver(par, u_late)
    w_late = jnp.sum(x_late[:, 2:], axis=1)

    # Load experimental data and baseline QD
    df_all, t_data, w_un, wt, ct = estim_results()

    idx_tr = t_data > -0.5 * dt
    w_ctrl = w_un[idx_tr]
    w_base = wt[idx_tr]
    c_base = ct[idx_tr]

    print(f'\n=== Strategy Comparison (Table 1) ===')
    print(f'QD baseline: w(T) = {w_base[-1]:.3f}, burden = {jnp.trapz(w_base, tt):.3f}, J = {jnp.trapz(w_base, tt) + C1 * 11.0 * 60000.0 + C_p * w_base[-1]:.3f}')
    print(f'Early      : w(T) = {w_early[-1]:.3f}, burden = {jnp.trapz(w_early, tt):.3f}, J = {compute_J(w_early, u_early):.3f}')
    print(f'Late       : w(T) = {w_late[-1]:.3f}, burden = {jnp.trapz(w_late, tt):.3f}, J = {compute_J(w_late, u_late):.3f}')
    print(f'Optimal    : w(T) = {w_star[-1]:.3f}, burden = {jnp.trapz(w_star, tt):.3f}, J = {J_star:.3f}')


    # Plot Fig2a
    save_dir = './results/figs/nominal'
    os.makedirs(save_dir, exist_ok=True)
    save_name = os.path.join(save_dir, 'fig2a')

    w_list = [[w, jax.lax.cumsum(w)*dt] for w in [w_ctrl, w_base, w_early, w_late, w_star]]
    t_star_s = jnp.min(tt[u_star > 0.0])
    t_star_e = jnp.max(tt[u_star > 0.0])
    plot_fig2a(tt, df_all, w_list, t_star_s, t_star_e, save_name=save_name)

    # Plot Fig2b
    save_name = os.path.join(save_dir, 'fig2b')

    ws = [w_base, w_early, w_late, w_star]
    metrics = np.array([compute_3_metrics(w) for w in ws])
    plot_fig2b(metrics, save_name=save_name)

    # ---- Dosing pattern comparison (Comment 2) ----
    adm_num = 11
    simeoni_ = lambda y, t, par: simeoni(y, 0, par)

    # Optimal-window daily dosing
    adm_arr_o = tt[u_star > 0.0][0] + jnp.arange(adm_num)
    schedule_o = generate_schedule(adm_arr_o, tf, dt)
    qd_solver_o = get_qd_solver(schedule_o, simeoni_, init_dose=False)
    _, ww_star, qq_star = qd_solver_o(0, par)

    # Late-window daily dosing
    adm_arr_l = tt[u_late > 0.0][0] + jnp.arange(adm_num)
    schedule_l = generate_schedule(adm_arr_l, tf, dt)
    qd_solver_l = get_qd_solver(schedule_l, simeoni_, init_dose=False)
    _, ww_late, qq_late = qd_solver_l(0, par)

    # Weekly bolus dosing (2 doses of 330,000 mg/kg each)
    adm_arr_e_w = jnp.array((7.0,))
    adm_arr_o_w = tt[u_star > 0.0][0] + 7.0 * jnp.arange(2)
    adm_arr_l_w = tt[u_late > 0.0][0] + 7.0 * jnp.arange(2)

    schedule_e_w = generate_schedule(adm_arr_e_w, tf, dt)
    schedule_o_w = generate_schedule(adm_arr_o_w, tf, dt)
    schedule_l_w = generate_schedule(adm_arr_l_w, tf, dt)

    qd_solver_e_w = get_qd_solver(schedule_e_w, simeoni_, init_dose=True, dose_max=330000.0)
    qd_solver_o_w = get_qd_solver(schedule_o_w, simeoni_, init_dose=False, dose_max=330000.0)
    qd_solver_l_w = get_qd_solver(schedule_l_w, simeoni_, init_dose=False, dose_max=330000.0)

    _, ww_early_w, qq_early_w = qd_solver_e_w(0, par)
    _, ww_star_w, qq_star_w = qd_solver_o_w(0, par)
    _, ww_late_w, qq_late_w = qd_solver_l_w(0, par)

    dose_total = 11.0 * 60000.0
    print(f'\n=== Dosing Pattern Comparison (Table S1) ===')
    print(f'Early    conti: J = {compute_J(w_early, u_early):.3f}')
    print(f'Early    daily: J = {jnp.trapz(w_base, tt) + C1 * dose_total + C_p * w_base[-1]:.3f}')
    print(f'Early   weekly: J = {jnp.trapz(ww_early_w, tt) + C1 * dose_total + C_p * ww_early_w[-1]:.3f}')
    print(f'Optimal  conti: J = {J_star:.3f}')
    print(f'Optimal  daily: J = {jnp.trapz(ww_star, tt) + C1 * dose_total + C_p * ww_star[-1]:.3f}')
    print(f'Optimal weekly: J = {jnp.trapz(ww_star_w, tt) + C1 * dose_total + C_p * ww_star_w[-1]:.3f}')
    print(f'Late     conti: J = {compute_J(w_late, u_late):.3f}')
    print(f'Late     daily: J = {jnp.trapz(ww_late, tt) + C1 * dose_total + C_p * ww_late[-1]:.3f}')
    print(f'Late    weekly: J = {jnp.trapz(ww_late_w, tt) + C1 * dose_total + C_p * ww_late_w[-1]:.3f}')


    # Plot FigS1
    save_name = os.path.join(save_dir, 'figs1')

    list_w = [[w_early, w_base, ww_early_w],
              [w_star, ww_star, ww_star_w], 
              [w_late, ww_late, ww_late_w]]
    list_c = [[x_early[:,0]/V1, c_base, qq_early_w/V1],
              [q_star/V1, qq_star/V1, qq_star_w/V1],
              [x_late[:,0]/V1, qq_late/V1, qq_late_w/V1]]
    plot_figs1(tt, w_ctrl, w_base, df_all, list_w, t_data, ct, list_c, save_name=save_name)


if __name__ == "__main__":
    main()
