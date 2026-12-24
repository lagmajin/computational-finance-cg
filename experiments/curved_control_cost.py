"""Time the pilot-trained control and the direct randomized Sobol estimator.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_control_cost.py
Times include Sobol setup, path generation, and evaluation; no upper bound is computed.
"""
from time import perf_counter
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival

N=16; A=0.8; H=haar_matrix(N); T=np.arange(N+1)/N; MU=2*ndtr(A)-1


def sample(seed,c,with_control):
    start=perf_counter()
    u=qmc.Sobol(d=N,scramble=True,seed=seed).random_base2(12)
    z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
    path=np.cumsum(z@H,axis=1)/np.sqrt(N)
    lower=linear_survival(path,A+c*T*(1-T)).mean()
    control=linear_survival(path,np.full(N+1,A)).mean() if with_control else 0.0
    return lower,control,perf_counter()-start


def main():
    for c in (1.0,4.0):
        sample(9,c,False); sample(9,c,True)
        rows=[]
        for batch in range(8):
            seedbase=310000+batch*1000
            pilot=np.array([sample(seedbase+j,c,True) for j in range(16)])
            beta=np.cov(pilot[:,0],pilot[:,1],ddof=1)[0,1]/np.var(pilot[:,1],ddof=1)
            direct=[];control=[]
            for j in range(64):
                seed=seedbase+100+j
                # Alternate timing order; both methods use identical points.
                if (j+batch)%2:
                    v=sample(seed,c,True); d=sample(seed,c,False)
                else:
                    d=sample(seed,c,False); v=sample(seed,c,True)
                assert np.isclose(d[0],v[0],rtol=0,atol=1e-14)
                direct.append(d);control.append(v)
            direct=np.array(direct);control=np.array(control)
            adjusted=control[:,0]-beta*(control[:,1]-MU)
            varratio=np.var(adjusted,ddof=1)/np.var(direct[:,0],ddof=1)
            direct_time=direct[:,2].sum()
            control_time=pilot[:,2].sum()+control[:,2].sum()
            timeratio=control_time/direct_time
            rows.append((beta,varratio,timeratio,varratio*timeratio,direct_time,control_time))
            print('batch',batch,'c',c,*(f'{x:.9g}' for x in rows[-1]))
        values=np.array(rows)
        print('summary',c,'mean_var_ratio',f'{values[:,1].mean():.9g}',
              'mean_time_ratio',f'{values[:,2].mean():.9g}',
              'mean_product',f'{values[:,3].mean():.9g}',
              'min_product',f'{values[:,3].min():.9g}',
              'max_product',f'{values[:,3].max():.9g}',
              'wins',int(np.sum(values[:,3]<1)),
              'median_direct_s',f'{np.median(values[:,4]):.9g}',
              'median_control_s',f'{np.median(values[:,5]):.9g}')

if __name__=='__main__':
    main()
