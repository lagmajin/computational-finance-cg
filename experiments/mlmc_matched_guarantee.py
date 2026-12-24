"""Compare fixed pilot sizes with a common variance guarantee and approximate matched risk.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_matched_guarantee.py data/mlmc_level_reference_independent.csv data/mlmc_level_reference.csv
Calibration treats an estimated training probability vector as known; it is not an operational tuner.
"""
import argparse
import numpy as np
from mlmc_all_level_bounds import upper_table


def read_reference(path):
    ref = np.genfromtxt(path, delimiter=',', names=True)
    assert len(ref) == 41 and np.array_equal(ref['level'], np.arange(41))
    assert np.all(ref['total'] == ref['total'][0])
    p = ref['count'] / ref['total']
    assert np.all((0 <= p) & (p < 1))
    return p


def simulate(p, sizes, tables, reps, seed, epsilons):
    c = np.arange(1, 42, dtype=float)
    w = 0.99 ** c
    v = w**2 * p * (1-p)
    rng = np.random.default_rng(seed)
    k = np.zeros((reps, 41), dtype=np.int64)
    results = {}
    previous = 0
    for n in sizes:
        k += rng.binomial(n - previous, p, size=k.shape)
        previous = n
        u = tables[n][k]
        q = np.minimum(u, 0.5)
        bound = w**2 * q * (1-q)
        total = np.sum(np.sqrt(bound*c), axis=1)
        eps = epsilons[n]
        m = np.maximum(1, np.ceil(2/eps**2 * np.sqrt(bound/c) * total[:, None])).astype(np.int64)
        risk = np.sum(v / m, axis=1)
        covered = np.all(p <= u, axis=1)
        assert np.all(risk[covered] <= eps**2/2 * (1+1e-12))
        cost = n*c.sum()+np.sum(m*c, axis=1)
        results[n] = (risk, cost, covered)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('training_reference')
    parser.add_argument('evaluation_reference')
    args = parser.parse_args()
    train_p, eval_p = map(read_reference, (args.training_reference, args.evaluation_reference))
    sizes = (500, 1000, 2000, 4000, 8000, 16000)
    tables = {n: upper_table(n, 0.05/41) for n in sizes}
    eps_base = 0.005
    target = 0.0018
    training = simulate(train_p, sizes, tables, 10000, 33000000, {n: eps_base for n in sizes})
    epsilons = {n: min(eps_base, eps_base * target / np.sqrt(training[n][0].mean())) for n in sizes}
    evaluation = simulate(eval_p, sizes, tables, 30000, 34000000, epsilons)
    print('training 10000 evaluation 30000 common_epsilon', eps_base, 'target_conditional_rmse', target)
    print('pilot_n allocated_epsilon conditional_rmse mean_cost cost_se bound_miss risk_exceed_common')
    for n in sizes:
        risk, cost, covered = evaluation[n]
        assert np.all(risk[covered] <= eps_base**2/2 * (1+1e-12))
        print(n, *(f'{x:.9g}' for x in (epsilons[n], np.sqrt(risk.mean()), cost.mean(), cost.std(ddof=1)/np.sqrt(len(cost)), (~covered).mean(), (risk>eps_base**2/2).mean())))
    for n in sizes:
        d = evaluation[n][1] - evaluation[2000][1]
        print('cost_minus_2000', n, f'{d.mean():.9g}', 'paired_se', f'{d.std(ddof=1)/np.sqrt(len(d)):.9g}')


if __name__ == '__main__':
    main()
