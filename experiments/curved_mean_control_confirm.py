"""Independent near-time confirmation of fixed mean-height control.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_mean_control_confirm.py
Chosen after prior results; default 32 new batches. Time excludes final aggregation.
"""
import argparse
from time import perf_counter
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival

N=16; A=0.8; C=1.0; H=haar_matrix(N); T=np.arange(N+1)/N
CONTROL=A+C/6; MU=2*ndtr(CONTROL)-1


def sample(seed,with_control):
    start=perf_counter()
    u=qmc.Sobol(d=N,scramble=True,seed=seed).random_base2(12)
    z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
    path=np.cumsum(z@H,axis=1)/np.sqrt(N)
    lower=linear_survival(path,A+C*T*(1-T)).mean()
    adjusted=lower
    if with_control:
        adjusted-=linear_survival(path,np.full(N+1,CONTROL)).mean()-MU
    return lower,adjusted,perf_counter()-start


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batches",type=int,default=32)
    parser.add_argument("--base",type=int,default=1300000)
    args=parser.parse_args()
    assert args.batches >= 2
    sample(9,False);sample(9,True)
    rows=[]
    print('batch direct_mean control_mean direct_seconds control_seconds within_variance_ratio')
    for batch in range(args.batches):
        base=args.base+batch*1000
        direct=[];controlled=[]
        for j in range(80):
            seed=base+j
            if j<64 and (j+batch)%2:
                v=sample(seed,True);d=sample(seed,False)
            else:
                d=sample(seed,False)
                v=sample(seed,True) if j<64 else None
            direct.append(d)
            if v is not None:
                assert np.isclose(d[0],v[0],rtol=0,atol=1e-14)
                controlled.append(v)
        direct=np.array(direct);controlled=np.array(controlled)
        within=np.var(controlled[:,1],ddof=1)/np.var(direct[:64,0],ddof=1)
        row=(direct[:,0].mean(),controlled[:,1].mean(),direct[:,2].sum(),controlled[:,2].sum(),within)
        rows.append(row)
        print(batch,*(f'{x:.9g}' for x in row))
    v=np.array(rows);vd=np.var(v[:,0],ddof=1);vc=np.var(v[:,1],ddof=1)
    print('summary','var_direct',f'{vd:.9g}','var_control',f'{vc:.9g}','ratio',f'{vc/vd:.9g}',
          'sd_direct',f'{np.sqrt(vd):.9g}','sd_control',f'{np.sqrt(vc):.9g}',
          'time_ratio_mean',f'{np.mean(v[:,3]/v[:,2]):.9g}',
          'time_ratio_min',f'{np.min(v[:,3]/v[:,2]):.9g}','time_ratio_max',f'{np.max(v[:,3]/v[:,2]):.9g}',
          'direct_median_s',f'{np.median(v[:,2]):.9g}','control_median_s',f'{np.median(v[:,3]):.9g}',
          'diff_mean',f'{np.mean(v[:,1]-v[:,0]):.9g}',
          'diff_se',f'{np.std(v[:,1]-v[:,0],ddof=1)/np.sqrt(len(v)):.9g}',
          'within_ratio_mean',f'{v[:,4].mean():.9g}','within_ratio_min',f'{v[:,4].min():.9g}',
          'within_ratio_max',f'{v[:,4].max():.9g}')
    rng=np.random.default_rng(1900000)
    idx=rng.integers(0,len(v),size=(20_000,len(v)))
    ratios=np.var(v[idx,1],axis=1,ddof=1)/np.var(v[idx,0],axis=1,ddof=1)
    print('bootstrap_ratio_2.5_50_97.5',*(f'{x:.9g}' for x in np.quantile(ratios,[0.025,0.5,0.975])))

if __name__=='__main__':
    main()
