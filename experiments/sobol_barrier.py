"""Discrete barrier probabilities with chronological and Haar Sobol paths.

OPENBLAS_NUM_THREADS=1 python3 experiments/sobol_barrier.py
Requires NumPy and SciPy. The reference is a one-dimensional Markov recursion
on Gauss-Legendre nodes, not the continuous-monitoring barrier probability.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix


def reference(height, order, steps=16, lower=-8.0):
    nodes, weights = leggauss(order)
    x = (height - lower) * nodes / 2 + (height + lower) / 2
    w = weights * ((height - lower) / 2)
    dt = 1 / steps
    density = np.exp(-x*x/(2*dt)) / np.sqrt(2*np.pi*dt)
    delta = x[:, None] - x[None, :]
    K = np.exp(-delta*delta/(2*dt)) / np.sqrt(2*np.pi*dt)
    for _ in range(steps-1):
        density = K @ (w*density)
    return w @ density


def main():
    n, reps = 16, 128
    thresholds = np.array([0.25, 0.8, 1.5])
    ref = np.array([reference(h, 512) for h in thresholds])
    ref_low = np.array([reference(h, 256) for h in thresholds])
    assert np.max(abs(ref-ref_low)) < 1e-9
    print('thresholds', *thresholds)
    print('reference', *(f'{v:.10g}' for v in ref))
    print('quadrature_difference', f'{np.max(abs(ref-ref_low)):.3g}')
    print('N method rmse_h025 rmse_h080 rmse_h150')
    H = haar_matrix(n)
    for power in (6,8,10,12):
        N=2**power
        errors={k:[] for k in ('MC','Sobol-time','Sobol-Haar')}
        for seed in range(reps):
            mc=np.random.default_rng(42000+seed).standard_normal((N,n))
            u=qmc.Sobol(d=n,scramble=True,seed=41000+seed).random_base2(power)
            z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
            for name,increment in (('MC',mc),('Sobol-time',z),('Sobol-Haar',z@H)):
                path=np.cumsum(increment,axis=1)/np.sqrt(n)
                result=(path.max(axis=1)[:,None] < thresholds).mean(axis=0)
                errors[name].append(result-ref)
        for name,vals in errors.items():
            err=np.asarray(vals)
            rms=np.sqrt(np.mean(err**2,axis=0))
            print(N,name,*(f'{v:.8g}' for v in rms))
    # A path that crosses between observation times is outside this estimator.

if __name__ == '__main__':
    main()
