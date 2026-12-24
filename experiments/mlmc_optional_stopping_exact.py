"""Exact repeated-look coverage of fixed-n one-sided binomial bounds.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_optional_stopping_exact.py
Binomial convolution sums all count paths; p is scanned on a finite grid.
"""
import numpy as np
from scipy.stats import binom
from mlmc_all_level_bounds import upper_table


def failure_probabilities(p, tables, step):
    # Alive paths have never crossed; discard paths the first time p > upper.
    alive = np.array([1.0])
    transition = binom.pmf(np.arange(step + 1), step, p)
    crossing = 0.0
    for upper in tables:
        alive = np.convolve(alive, transition)
        bad = p > upper
        crossing += alive[bad].sum()
        alive[bad] = 0.0
    assert abs(crossing + alive.sum() - 1) < 1e-11
    return crossing


def main():
    step, looks, alpha = 10, 20, 0.05
    ns = step * np.arange(1, looks + 1)
    unadjusted = [upper_table(n, alpha) for n in ns]
    adjusted = [upper_table(n, alpha / looks) for n in ns]
    ps = np.linspace(0.005, 0.995, 199)
    results = np.array([[p, failure_probabilities(p, unadjusted, step),
                         failure_probabilities(p, adjusted, step)] for p in ps])
    print('looks', looks, 'n_min', ns[0], 'n_max', ns[-1], 'grid', len(ps))
    for j, name in [(1, 'unadjusted'), (2, 'bonferroni')]:
        i = np.argmax(results[:, j])
        print(name, 'max_on_grid', f'{results[i,j]:.9g}', 'p', f'{results[i,0]:.9g}',
              'at_p_0.5', f'{results[99,j]:.9g}')
    # At a predetermined sample size, ordinary CP has error at most alpha.
    print('fixed_final_max_on_grid', f'{max(binom.cdf(np.flatnonzero(p > unadjusted[-1])[-1], ns[-1], p) if np.any(p > unadjusted[-1]) else 0 for p in ps):.9g}')


if __name__ == '__main__':
    main()
