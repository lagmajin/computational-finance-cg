"""Fixed pilot-size sweep with simultaneous binomial confidence bounds.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_pilot_size_sweep.py data/mlmc_level_reference.csv
Each pilot size must be selected independently of its own data for its stated coverage.
"""
import argparse
import numpy as np
from mlmc_all_level_bounds import upper_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('--reps', type=int, default=10000)
    parser.add_argument('--eps', type=float, default=0.005)
    args = parser.parse_args()
    ref = np.genfromtxt(args.reference, delimiter=',', names=True)
    assert len(ref) == 41 and np.array_equal(ref['level'], np.arange(41))
    assert np.all(ref['total'] == ref['total'][0]) and args.reps > 1
    p = ref['count'] / ref['total']
    assert np.all((0 <= p) & (p < 1))
    sizes = (100, 200, 500, 1000, 2000, 4000, 8000, 16000, 32000)
    c = np.arange(1, 42, dtype=float)
    w = 0.99 ** c
    true_v = w**2 * p * (1-p)
    eps = args.eps
    assert np.isfinite(eps) and eps > 0
    rng = np.random.default_rng(29000000)
    k = np.zeros((args.reps, len(p)), dtype=np.int64)
    prev = 0
    costs = {}
    print('reference_n', int(ref['total'][0]), 'pilots', args.reps, 'epsilon', eps)
    print('n conditional_rmse mean_cost pilot_cost bound_miss risk_exceed')
    for n in sizes:
        k += rng.binomial(n - prev, p, size=k.shape)
        prev = n
        u = upper_table(n, 0.05 / len(p))[k]
        q = np.minimum(u, 0.5)
        bound = w**2 * q * (1-q)
        total = np.sum(np.sqrt(bound*c), axis=1)
        m = np.maximum(1, np.ceil(2/eps**2 * np.sqrt(bound/c) * total[:, None])).astype(np.int64)
        risk = np.sum(true_v / m, axis=1)
        covered = np.all(p <= u, axis=1)
        assert np.all(risk[covered] <= eps**2 / 2 * (1 + 1e-12))
        cost = n * c.sum() + np.sum(m*c, axis=1)
        costs[n] = cost
        print(n, *(f'{v:.9g}' for v in (np.sqrt(risk.mean()), cost.mean(), n*c.sum(), (~covered).mean(), (risk > eps**2/2).mean())))
    best = min(sizes, key=lambda n: costs[n].mean())
    diff = costs[best] - costs[2000]
    print('best_in_sweep', best, 'difference_from_2000', f'{diff.mean():.9g}', 'paired_se', f'{diff.std(ddof=1)/np.sqrt(args.reps):.9g}')


if __name__ == '__main__':
    main()
