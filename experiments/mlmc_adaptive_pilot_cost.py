"""Fixed versus sequential MLMC pilot allocation in a binary toy model.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_adaptive_pilot_cost.py data/mlmc_level_reference.csv
Reference probabilities are finite-sample estimates, held fixed in the simulation.
"""
import argparse
import numpy as np
from mlmc_all_level_bounds import upper_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('--reps', type=int, default=10000)
    args = parser.parse_args()
    ref = np.genfromtxt(args.reference, delimiter=',', names=True)
    assert len(ref) == 41 and np.array_equal(ref['level'], np.arange(41))
    assert np.all(ref['total'] == ref['total'][0])
    p = ref['count'] / ref['total']
    assert np.all((0 <= p) & (p < 1)) and args.reps > 1
    levels, looks, step, eps = 41, 20, 100, 0.005
    c = np.arange(1, levels + 1, dtype=float)
    w = 0.99 ** c
    true_v = w**2 * p * (1-p)
    tables = [upper_table(step * i, 0.05 / (levels * looks)) for i in range(1, looks + 1)]
    fixed_table = upper_table(step * looks, 0.05 / levels)
    rng = np.random.default_rng(28000000)
    k = np.zeros((args.reps, levels), dtype=np.int64)
    active = np.ones(args.reps, dtype=bool)
    previous = np.full(args.reps, np.inf)
    results = {name: np.zeros((args.reps, 4)) for name in ('adaptive', 'fixed_adjusted', 'fixed')}
    any_miss = np.zeros(args.reps, dtype=bool)

    def evaluate(n, table):
        u = table[k]
        q = np.minimum(u, 0.5)
        bound = w**2 * q * (1-q)
        total = np.sum(np.sqrt(bound * c), axis=1)
        m = np.maximum(1, np.ceil(2 / eps**2 * np.sqrt(bound / c) * total[:, None])).astype(np.int64)
        cost = n * c.sum() + np.sum(m * c, axis=1)
        risk = np.sum(true_v / m, axis=1)
        covered = np.all(p <= u, axis=1)
        assert np.all(risk[covered] <= eps**2 / 2 * (1 + 1e-12))
        return np.column_stack((risk, cost, np.full(args.reps, n), ~covered))

    for i, table in enumerate(tables, start=1):
        k += rng.binomial(step, p, size=k.shape)
        out = evaluate(i * step, table)
        any_miss |= out[:, 3].astype(bool)
        stop = active & ((out[:, 1] >= previous) | (i == looks))
        results['adaptive'][stop] = out[stop]
        active[stop] = False
        previous = out[:, 1]
    assert not active.any()
    results['fixed_adjusted'] = out
    results['fixed'] = evaluate(step * looks, fixed_table)
    print('reference_n', int(ref['total'][0]), 'pilots', args.reps, 'family_miss', f'{any_miss.mean():.9g}')
    print('policy conditional_rmse mean_cost mean_pilot selected_miss risk_exceed')
    for name, a in results.items():
        print(name, *(f'{v:.9g}' for v in (np.sqrt(a[:, 0].mean()), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), (a[:, 0] > eps**2 / 2).mean())))
    print('adaptive_stop_counts', *[f'{int(n)}:{int(np.sum(results["adaptive"][:,2] == n))}' for n in range(step, step*looks+1, step)])
    difference = results['adaptive'][:, 1] - results['fixed'][:, 1]
    print('adaptive_minus_fixed_cost', f'{difference.mean():.9g}', 'paired_se', f'{difference.std(ddof=1)/np.sqrt(args.reps):.9g}')


if __name__ == '__main__':
    main()
