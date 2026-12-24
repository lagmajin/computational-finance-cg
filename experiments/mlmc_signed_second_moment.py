"""Fixed-pilot MLMC variance bounds for a synthetic signed bounded variable weight.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_signed_second_moment.py data/mlmc_level_reference.csv
The reference escape probabilities are estimates, treated as fixed in this experiment.
"""
import argparse
import numpy as np
from mlmc_all_level_bounds import upper_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('--reps', type=int, default=3000)
    args = parser.parse_args()
    ref = np.genfromtxt(args.reference, delimiter=',', names=True)
    assert len(ref) == 41 and np.array_equal(ref['level'], np.arange(41))
    assert np.all(ref['total'] == ref['total'][0])
    p = ref['count'] / ref['total']
    assert np.all((0 <= p) & (p < 1))
    n = 2000
    levels = len(p)
    c = np.arange(1, levels + 1, dtype=float)
    B = 0.99 ** c
    true_v = B**2 * p / 3
    eps = 0.005
    target2 = eps**2 / 2
    cp = upper_table(n, 0.05 / levels)
    cp_split = upper_table(n, 0.025 / levels)
    rng = np.random.default_rng(27000000)
    results = {name: [] for name in ('plugin', 'support_cp', 'second_moment', 'intersection', 'oracle')}
    for start in range(0, args.reps, 16):
        size = (min(16, args.reps - start), levels, n)
        hit = rng.random(size) < p[None, :, None]
        x = hit * rng.random(size) * (2 * rng.integers(0, 2, size=size) - 1) * B[None, :, None]
        k = np.count_nonzero(x, axis=2)
        second = ((x / B[None, :, None]) ** 2).mean(axis=2)
        def support(table):
            return B**2 * table[k]
        def moment(alpha):
            # Bernstein lower-tail inequality and Var(Z) <= E[Z] for 0 <= Z <= 1.
            t = np.log(1 / alpha)
            a = 2 * t / n
            b = t / (3 * n)
            u = ((np.sqrt(a) + np.sqrt(a + 4 * (second + b))) / 2) ** 2
            return B**2 * np.minimum(1, u)
        bounds = {
            'plugin': np.var(x, axis=2, ddof=1),
            'support_cp': support(cp),
            'second_moment': moment(0.05 / levels),
            'intersection': np.minimum(support(cp_split), moment(0.025 / levels)),
            'oracle': np.broadcast_to(true_v, k.shape),
        }
        for name, used in bounds.items():
            covered = np.all(true_v <= used + 1e-18, axis=1)
            S = np.sum(np.sqrt(used * c), axis=1)
            M = np.maximum(1, np.ceil(2 / eps**2 * np.sqrt(used / c) * S[:, None])).astype(np.int64)
            risk = np.sum(true_v / M, axis=1)
            if name in ('support_cp', 'second_moment', 'intersection', 'oracle'):
                assert np.all(risk[covered] <= target2 * (1 + 1e-12))
            cost = n * c.sum() + np.sum(M * c, axis=1)
            results[name].append(np.column_stack((risk, cost, ~covered, risk > target2)))
    print('reference_n', int(ref['total'][0]), 'pilots', args.reps, 'levels', levels, 'target_sd', f'{np.sqrt(target2):.9g}')
    print('policy conditional_rmse mean_cost any_variance_bound_miss risk_exceed_fraction')
    for name, parts in results.items():
        a = np.concatenate(parts)
        print(name, *(f'{v:.9g}' for v in (np.sqrt(np.mean(a[:, 0])), np.mean(a[:, 1]), np.mean(a[:, 2]), np.mean(a[:, 3]))))


if __name__ == '__main__':
    main()
