"""Continuous Brownian barrier via conditional bridge probabilities.

Run: PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/sobol_continuous_barrier.py
Requires NumPy and SciPy. No paths between grid points are sampled.
"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix


def survival(path, height):
    n=path.shape[1]
    previous=np.column_stack((np.zeros(len(path)),path[:,:-1]))
    # Clamping either gap to zero makes any observed boundary hit contribute 0.
    product=np.maximum(height-previous,0)*np.maximum(height-path,0)
    return np.prod(-np.expm1(-2*n*product),axis=1)


def main():
    n,reps=16,128
    h=np.array([0.25,0.8,1.5])
    truth=2*ndtr(h)-1
    assert np.isclose(survival(np.zeros((1,n)),0.8)[0], (-np.expm1(-2*n*0.8**2))**n, rtol=1e-14)
    crossing=np.zeros((1,n));crossing[0,3]=1
    assert survival(crossing,0.8)[0] == 0
    print('truth',*(f'{v:.10g}' for v in truth))
    print('N method rmse_h025 rmse_h080 rmse_h150')
    H=haar_matrix(n)
    for power in (6,8,10,12):
        N=2**power
        errors={k:[] for k in ('MC','Sobol-time','Sobol-Haar')}
        for seed in range(reps):
            mc=np.random.default_rng(62000+seed).standard_normal((N,n))
            u=qmc.Sobol(d=n,scramble=True,seed=61000+seed).random_base2(power)
            z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
            for name,inc in (('MC',mc),('Sobol-time',z),('Sobol-Haar',z@H)):
                path=np.cumsum(inc,axis=1)/np.sqrt(n)
                estimates=np.array([survival(path,b).mean() for b in h])
                errors[name].append(estimates-truth)
        for name,values in errors.items():
            rmse=np.sqrt(np.mean(np.asarray(values)**2,axis=0))
            print(N,name,*(f'{v:.8g}' for v in rmse))

if __name__=='__main__':
    main()
