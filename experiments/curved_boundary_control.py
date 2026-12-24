"""Use an analytically known constant boundary as a control variate.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_boundary_control.py
Coefficient is fixed at 1. Both endpoints share the control and random paths.
"""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival


def main():
    a=0.8; exact=2*ndtr(a)-1; reps=64
    print('n c direct_lower cv_lower se_direct se_cv ratio upper_direct upper_cv gap corr beta_descriptive')
    for n in (8,16,32):
        H=haar_matrix(n);t=np.arange(n+1)/n
        records={c:[] for c in (1.0,4.0)}
        for seed in range(reps):
            u=qmc.Sobol(d=n,scramble=True,seed=111000+seed).random_base2(12)
            z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
            path=np.cumsum(z@H,axis=1)/np.sqrt(n)
            control=linear_survival(path,np.full(n+1,a))
            for c in records:
                nodes=a+c*t*(1-t);delta=c/(4*n*n)
                lower=linear_survival(path,nodes);upper=linear_survival(path,nodes+delta)
                adjusted_lower=exact+np.mean(lower-control)
                adjusted_upper=exact+np.mean(upper-control)
                assert adjusted_lower<=adjusted_upper+1e-14
                assert np.isclose(adjusted_upper-adjusted_lower,np.mean(upper-lower),atol=1e-14)
                records[c].append((lower.mean(),adjusted_lower,upper.mean(),adjusted_upper,control.mean()))
        for c,arr in records.items():
            v=np.array(arr);se=v.std(axis=0,ddof=1)/np.sqrt(reps)
            corr=np.corrcoef(v[:,0],v[:,4])[0,1]
            beta=np.cov(v[:,0],v[:,4],ddof=1)[0,1]/np.var(v[:,4],ddof=1)
            print(n,c,*(f'{x:.9g}' for x in (v[:,0].mean(),v[:,1].mean(),se[0],se[1],se[1]/se[0],v[:,2].mean(),v[:,3].mean(),(v[:,3]-v[:,1]).mean(),corr,beta)))
    # Point-level MC correlations are not the correlations between Sobol estimates.
    n=16; rng=np.random.default_rng(250000); t=np.arange(n+1)/n
    path=np.cumsum(rng.standard_normal((200_000,n)),axis=1)/np.sqrt(n)
    control=linear_survival(path,np.full(n+1,a))
    for c in (1.0,4.0):
        lower=linear_survival(path,a+c*t*(1-t))
        print('point_mc',n,c,'correlation',f'{np.corrcoef(lower,control)[0,1]:.9g}')
if __name__=='__main__':
    main()
