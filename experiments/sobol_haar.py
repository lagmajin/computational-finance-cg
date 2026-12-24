"""Randomized Sobol with chronological or Haar-ordered Gaussian increments.

Run: OPENBLAS_NUM_THREADS=1 python3 experiments/sobol_haar.py
Requires NumPy and SciPy. No fitted reference or external data is used.
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc


def haar_matrix(n):
    assert n > 0 and n & (n - 1) == 0
    rows = [np.ones(n) / np.sqrt(n)]
    width = n
    while width > 1:
        for start in range(0, n, width):
            row = np.zeros(n)
            row[start:start + width // 2] = 1 / np.sqrt(width)
            row[start + width // 2:start + width] = -1 / np.sqrt(width)
            rows.append(row)
        width //= 2
    mat = np.array(rows)
    assert np.allclose(mat @ mat.T, np.eye(n), atol=1e-14)
    return mat


def integrands(z, transform):
    n = z.shape[1]
    w = np.cumsum(z @ transform, axis=1) / np.sqrt(n)
    return np.column_stack((w.mean(axis=1), np.exp(w).mean(axis=1), (w[:, -1] > 0).astype(float)))


def main():
    n, reps = 16, 64
    haar = haar_matrix(n)
    identity = np.eye(n)
    truth = np.array((0.0, np.exp(np.arange(1, n + 1) / (2 * n)).mean(), 0.5))
    print('truth', ' '.join(f'{v:.10g}' for v in truth))
    print('N method linear_rmse exp_rmse digital_rmse')
    for power in (6, 8, 10, 12):
        N = 2**power
        errors = {name: [] for name in ('MC', 'Sobol-time', 'Sobol-Haar')}
        for seed in range(64):
            mc = np.random.default_rng(20000 + seed).standard_normal((N, n))
            u = qmc.Sobol(d=n, scramble=True, seed=10000 + seed).random_base2(power)
            # Sobol coordinates can include zero; clipping avoids infinite normals.
            z = ndtri(np.clip(u, np.finfo(float).eps, 1 - np.finfo(float).eps))
            for label, x, T in [('MC', mc, identity), ('Sobol-time', z, identity), ('Sobol-Haar', z, haar)]:
                errors[label].append(integrands(x, T).mean(axis=0) - truth)
        for label, values in errors.items():
            rms = np.sqrt(np.mean(np.asarray(values)**2, axis=0))
            print(N, label, *(f'{v:.8g}' for v in rms))


if __name__ == '__main__':
    main()
