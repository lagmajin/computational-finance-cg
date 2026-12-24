"""Continuous Brownian survival below a linearly moving upper boundary.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/linear_boundary.py
Requires NumPy and SciPy. Brownian bridge correction is exact for each segment.
"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from sobol_continuous_barrier import survival


def truth(a,b):
    assert a > 0
    return ndtr(a+b) - np.exp(-2*a*b)*ndtr(b-a)


def corrected(path,a,b):
    n=path.shape[1]
    assert a > 0
    t=np.arange(n+1)/n
    previous=np.column_stack((np.zeros(len(path)),path[:,:-1]))
    left=np.maximum(a+b*t[:-1]-previous,0)
    right=np.maximum(a+b*t[1:]-path,0)
    return np.prod(-np.expm1(-2*n*left*right),axis=1)


def main():
    n,reps,a=16,128,0.8
    slopes=np.array([-0.4,0.0,0.4])
    ref=np.array([truth(a,b) for b in slopes])
    H=haar_matrix(n)
    zero=np.zeros((1,n));assert np.allclose(corrected(zero,a,0),survival(zero,a))
    assert np.isclose(truth(a,0),2*ndtr(a)-1)
    print('slopes',*slopes)
    print('truth',*(f'{v:.10g}' for v in ref))
    print('N method bias_down bias_flat bias_up rmse_down rmse_flat rmse_up')
    for power in (8,10,12):
        N=2**power
        errors={k:[] for k in ('MC-discrete','MC-corrected','Sobol-time','Sobol-Haar')}
        for seed in range(reps):
            mc=np.random.default_rng(82000+seed).standard_normal((N,n))
            u=qmc.Sobol(d=n,scramble=True,seed=81000+seed).random_base2(power)
            z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
            for name,inc in (('MC',mc),('Sobol-time',z),('Sobol-Haar',z@H)):
                path=np.cumsum(inc,axis=1)/np.sqrt(n)
                estimate=np.array([corrected(path,a,b).mean() for b in slopes])
                errors['MC-corrected' if name=='MC' else name].append(estimate-ref)
                if name=='MC':
                    t=np.arange(1,n+1)/n
                    discrete=np.array([(path < a+b*t).all(axis=1).mean() for b in slopes])
                    errors['MC-discrete'].append(discrete-ref)
        for name,values in errors.items():
            e=np.array(values)
            print(N,name,*(f'{v:.8g}' for v in np.r_[e.mean(axis=0),np.sqrt(np.mean(e**2,axis=0))]))

if __name__=='__main__':
    main()
