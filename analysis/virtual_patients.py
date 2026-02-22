"""
Virtual patient cohort generation via quasi-Monte Carlo sampling.

Generates parameter sets for virtual patient analysis by varying selected
model parameters using Sobol quasi-random sequences (via chaospy).
"""

import jax.numpy as jnp
import chaospy as cp


def generate_parametersets_global_sensitivity(nominal, len_permut, permuted_pars,
                                              n_sims, num_permut):
    """Generate virtual patient parameter sets via Sobol quasi-Monte Carlo.

    For each parameter index in num_permut, samples are drawn from a
    parameter-specific range around the nominal value:
      - k2: [0.625, 0.875] * nominal  (reduced potency direction)
      - k01, V1, lambda0: [1.125, 1.375] * nominal  (suboptimal exposure direction)
      - others: [0.8, 1.2] * nominal

    Args:
        nominal: list of nominal parameter values [k2, mu0, V1, k01, k12]
        len_permut: variation range scale (e.g., 0.4 for +/-20%)
        permuted_pars: list of parameter names corresponding to nominal indices
        n_sims: number of virtual patients to generate
        num_permut: list of parameter indices to vary (e.g., [0, 2] for k2 and V1)

    Returns:
        par_arr: array of shape (n_sims, len(nominal)) with varied parameter sets
    """
    par_arr = jnp.tile(jnp.array(nominal), (n_sims, 1))

    # Sobol quasi-random sampling for uniform coverage
    samples = cp.generate_samples(
        order=n_sims,
        domain=len(num_permut),
        rule='sobol'
    )

    for s_i, par_i in enumerate(num_permut):
        if permuted_pars[par_i] == 'k2':
            # k2 varied in [0.625, 0.875] * nominal (reduced potency)
            new_par = jnp.array(nominal[par_i] * (0.75 + 0.25 * (samples[s_i, :] - 0.5)))
        elif permuted_pars[par_i] in ('k01', 'V1', 'lambda0'):
            # k01, V1, lambda0 varied in [1.125, 1.375] * nominal (suboptimal exposure)
            new_par = jnp.array(nominal[par_i] * (1.25 + 0.25 * (samples[s_i, :] - 0.5)))
        else:
            # Other parameters: symmetric +/- variation
            new_par = jnp.array(nominal[par_i] * ((1 - len_permut / 2) + len_permut * samples[s_i, :]))

        par_arr = par_arr.at[:, par_i].set(new_par)

    return par_arr
