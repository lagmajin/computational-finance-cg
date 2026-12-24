"""Piecewise-linear bounds for Brownian survival below a quadratic boundary.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_boundary_bounds.py
The bounds are exact conditional on grid endpoints; sample means have error.
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from sobol_continuous_barrier import survival


def linear_survival(path,bounds):
    n=path.shape[1]
    assert len(bounds)==n+1 and bounds[0]>0
    previous=np.column_stack((np.zeros(len(path)),path[:,:-1]))
    left=np.maximum(bounds[:-1]-previous,0)
    right=np.maximum(bounds[1:]-path,0)
    return np.prod(-np.expm1(-2*n*left*right),axis=1)


def experiment():
    N=4096; reps=64; a=0.8
    print('n curvature delta lower upper gap gap_se lower_se upper_se')
    for n in (8,16,32):
        H=haar_matrix(n);t=np.arange(n+1)/n
        values={c:[] for c in (1.0,4.0)}
        for seed in range(reps):
            u=qmc.Sobol(d=n,scramble=True,seed=91000+seed).random_base2(12)
            z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
            path=np.cumsum(z@H,axis=1)/np.sqrt(n)
            for c in values:
                nodes=a+c*t*(1-t)
                delta=c/(4*n*n)
                lo=linear_survival(path,nodes)
                hi=linear_survival(path,nodes+delta)
                assert np.all(lo<=hi+1e-14)
                values[c].append((lo.mean(),hi.mean(),(hi-lo).mean()))
        for c,v in values.items():
            v=np.asarray(v);means=v.mean(axis=0);se=v.std(axis=0,ddof=1)/np.sqrt(reps)
            print(n,c,f'{c/(4*n*n):.9g}',*(f'{v:.9g}' for v in means),f'{se[2]:.3g}',f'{se[0]:.3g}',f'{se[1]:.3g}')
    # With no curvature, the two bounds coincide with the constant-boundary code.
    zero=np.zeros((1,16)); assert np.allclose(linear_survival(zero,np.full(17,a)),survival(zero,a))

if __name__=='__main__':
    experiment()
