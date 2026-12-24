"""Curvature sweep for a fixed-coefficient mean-height Sobol control.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_control_curvature.py
Per-scramble variance, not an equal-cost performance measurement.
"""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival


def main():
    n=16; a=0.8; N=4096; reps=512
    curvatures=(0.1,0.25,0.5,1.0,1.5,2.0,3.0,4.0)
    H=haar_matrix(n);t=np.arange(n+1)/n
    data={c:[] for c in curvatures}
    for seed in range(2500000,2500000+reps):
        u=qmc.Sobol(d=n,scramble=True,seed=seed).random_base2(12)
        z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
        path=np.cumsum(z@H,axis=1)/np.sqrt(n)
        for c in curvatures:
            lower=linear_survival(path,a+c*t*(1-t)).mean()
            height=a+c/6
            control=linear_survival(path,np.full(n+1,height)).mean()
            adjusted=lower-control+(2*ndtr(height)-1)
            data[c].append((lower,adjusted,control))
    print('curvature control_height variance_ratio boot_low boot_high correlation beta_descriptive')
    for c,values in data.items():
        v=np.array(values);ratio=np.var(v[:,1],ddof=1)/np.var(v[:,0],ddof=1)
        rng=np.random.default_rng(2900000)
        boots=[]
        for _ in range(5000):
            ix=rng.integers(0,reps,size=reps)
            boots.append(np.var(v[ix,1],ddof=1)/np.var(v[ix,0],ddof=1))
        lo,hi=np.quantile(boots,[0.025,0.975])
        corr=np.corrcoef(v[:,0],v[:,2])[0,1]
        beta=np.cov(v[:,0],v[:,2],ddof=1)[0,1]/np.var(v[:,2],ddof=1)
        print(c,*(f'{x:.9g}' for x in (a+c/6,ratio,lo,hi,corr,beta)))

if __name__=='__main__':
    main()
