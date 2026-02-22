"""
Run virtual patient cohort analysis for all 6 scenarios.

Scenarios 1-3 (PK heterogeneity):
  1: k2 vs V1      2: k2 vs k01     3: V1 vs k01

Scenarios 4-6 (PD heterogeneity):
  4: k2 vs lambda0  5: lambda0 vs V1  6: lambda0 vs k01

For each scenario, 50 virtual mice are generated and individually optimized.
Results are saved to results/scenario_results.hdf5.

Usage:
    python  -m scripts.run_virtual_cohort
"""

import random
import numpy as np
import h5py

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
from jax.experimental.ode import odeint as jodeint

from model.parameters import (nominal, permuted_pars, ic_s, tt, C_p,
                               pk_scenarios, pd_scenarios, tf, dt)
from model.equations import simeoni
from model.control import create_oc_problem
from analysis.virtual_patients import generate_parametersets_global_sensitivity
from analysis.qd_solver import get_qd_solver, generate_schedule
from analysis.utils import extract_on_intervals

random.seed(0)
np.random.seed(0)


def main():
    n_sims = 50
    len_permut = 0.4

    # Setup solvers
    problem_aa = create_oc_problem(max_iter=500)

    # QD baseline solver (days 0-10 dosing)
    adm_num = 11
    adm_arr = jnp.arange(1,adm_num)
    schedule = generate_schedule(adm_arr, tf, dt)
    simeoni_ = lambda y, t, par: simeoni(y, 0, par)
    qd_solver = get_qd_solver(schedule, simeoni_)

    # Vmapped J metric
    J_metric_fun = jax.vmap(lambda w: jnp.trapz(w, tt) + C_p * w[-1], in_axes=0)

    # All 6 scenarios
    all_scenarios = pk_scenarios + pd_scenarios
    scenario_names = [f'scenario_{i+1}' for i in range(6)]

    dict_sc = {}

    for ii, num_permut in enumerate(all_scenarios):
        name = scenario_names[ii]
        print(f'\n=== {name}: {permuted_pars[num_permut[0]]} vs {permuted_pars[num_permut[1]]} ===')

        par_arr = generate_parametersets_global_sensitivity(
            nominal, len_permut, permuted_pars, n_sims, num_permut)

        u_list, w_list, conv_list = [], [], []
        on_intervals_list = []
        wi_list, wqd_list = [], []

        for jj in range(n_sims):
            # Personalized optimization
            res = problem_aa.run(par=par_arr[jj])
            w_star, u_star, q_star, J_star, J_arr, is_conv, err_arr = \
                problem_aa.postprocess(res, par_arr[jj])

            conv_list.append(is_conv)
            w_list.append(w_star)
            u_list.append(u_star)
            on_intervals_list.append(extract_on_intervals(u_star))

            # Uncontrolled trajectory
            xi = jodeint(simeoni_, ic_s, tt, par_arr[jj], rtol=1e-9, atol=1e-9)
            wi = jnp.sum(xi[:, 2:], axis=1)
            wi_list.append(wi)

            # QD baseline trajectory
            _, wqd, _ = qd_solver(0, par_arr[jj])
            wqd_list.append(wqd)

        # Compute J ratio metrics
        J_c = J_metric_fun(jnp.asarray(wi_list))
        J_q = J_metric_fun(jnp.asarray(wqd_list))
        J_o = J_metric_fun(jnp.asarray(w_list))
        J_ratio_o = 100.0 * (1.0 - J_o / J_c)
        J_ratio_q = 100.0 * (1.0 - J_q / J_c)

        n_conv = sum(conv_list)
        print(f'Converged: {n_conv}/{n_sims}')

        dict_sc[name] = {
            'num_permut': num_permut,
            'par': par_arr,
            'w_opt': w_list,
            'u_opt': u_list,
            'w_ctrl': wi_list,
            'w_base': wqd_list,
            'J_r_opt': J_ratio_o,
            'J_r_base': J_ratio_q,
        }

    # Save to HDF5
    output_path = 'results/scenario_results.hdf5'
    print(f'\nSaving results to {output_path}...')
    with h5py.File(output_path, 'w') as f:
        for grp_name in dict_sc:
            grp = f.create_group(grp_name)
            for dset_name in dict_sc[grp_name]:
                grp.create_dataset(dset_name, data=dict_sc[grp_name][dset_name])

    print('Done.')


if __name__ == "__main__":
    main()
