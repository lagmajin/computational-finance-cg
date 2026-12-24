"""Near-time comparison of pilot-selected control versus direct estimation.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_select_cost.py
Costs include point and path generation; pilot decision and final aggregation excluded.
"""
from time import perf_counter
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival

N=16; A=0.8; H=haar_matrix(N); T=np.arange(N+1)/N


def sample(seed,c,with_control):
    start=perf_counter()
    u=qmc.Sobol(d=N,scramble=True,seed=seed).random_base2(12)
    z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
    path=np.cumsum(z@H,axis=1)/np.sqrt(N)
    lower=linear_survival(path,A+c*T*(1-T)).mean()
    adjusted=lower
    if with_control:
        height=A+c/6
        adjusted-=linear_survival(path,np.full(N+1,height)).mean()-(2*ndtr(height)-1)
    return lower,adjusted,perf_counter()-start


def main():
    print('c batch selected direct_mean selected_mean direct_time selected_time')
    for c in (1.0,2.0):
        sample(9,c,False);sample(9,c,True)
        rows=[]
        for batch in range(32):
            base=4000000+batch*1000
            pilot=np.array([sample(base+j,c,True) for j in range(16)])
            selected=int(np.var(pilot[:,1],ddof=1)<np.var(pilot[:,0],ddof=1))
            direct=[];adaptive=[]
            for j in range(96):
                seed=base+100+j
                if j<64 and (j+batch)%2:
                    v=sample(seed,c,bool(selected));d=sample(seed,c,False)
                else:
                    d=sample(seed,c,False)
                    v=sample(seed,c,bool(selected)) if j<64 else None
                direct.append(d)
                if v is not None:
                    assert np.isclose(d[0],v[0],rtol=0,atol=1e-14)
                    adaptive.append(v)
            direct=np.array(direct);adaptive=np.array(adaptive)
            row=(selected,direct[:,0].mean(),adaptive[:,1].mean(),direct[:,2].sum(),pilot[:,2].sum()+adaptive[:,2].sum())
            rows.append(row)
            print(c,batch,*(f'{x:.9g}' for x in row))
        v=np.array(rows);vd=np.var(v[:,1],ddof=1);vs=np.var(v[:,2],ddof=1)
        rng=np.random.default_rng(4900000)
        ix=rng.integers(0,len(v),size=(10000,len(v)))
        ratios=np.var(v[ix,2],axis=1,ddof=1)/np.var(v[ix,1],axis=1,ddof=1)
        print('summary',c,'selected',int(v[:,0].sum()),'var_ratio',f'{vs/vd:.9g}',
              'boot_lo_hi',*(f'{x:.9g}' for x in np.quantile(ratios,[0.025,0.975])),
              'sd_direct',f'{np.sqrt(vd):.9g}','sd_selected',f'{np.sqrt(vs):.9g}',
              'direct_median',f'{np.median(v[:,3]):.9g}', 'selected_median',f'{np.median(v[:,4]):.9g}',
              'time_ratio_mean',f'{np.mean(v[:,4]/v[:,3]):.9g}',
              'time_ratio_range',f'{np.min(v[:,4]/v[:,3]):.9g}',f'{np.max(v[:,4]/v[:,3]):.9g}')

if __name__=='__main__':
    main()
