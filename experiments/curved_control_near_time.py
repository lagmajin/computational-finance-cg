"""Compare direct and pilot-controlled means at approximately matched CPU time.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_control_near_time.py
Time excludes coefficient calculation and final aggregation.
"""
import numpy as np
from curved_control_cost import sample, MU


def main():
    print('c batch beta direct_mean control_mean direct_seconds control_seconds')
    for c in (1.0,4.0):
        sample(9,c,False); sample(9,c,True)
        rows=[]
        for batch in range(24):
            base=510000+batch*1000
            pilot=np.array([sample(base+j,c,True) for j in range(16)])
            beta=np.cov(pilot[:,0],pilot[:,1],ddof=1)[0,1]/np.var(pilot[:,1],ddof=1)
            direct=[];controlled=[]
            for j in range(96):
                seed=base+100+j
                if j<64 and (j+batch)%2:
                    v=sample(seed,c,True); d=sample(seed,c,False)
                else:
                    d=sample(seed,c,False)
                    v=sample(seed,c,True) if j<64 else None
                direct.append(d)
                if v is not None:
                    assert np.isclose(d[0],v[0],atol=1e-14,rtol=0)
                    controlled.append(v)
            direct=np.array(direct);controlled=np.array(controlled)
            dmean=direct[:,0].mean()
            cmean=np.mean(controlled[:,0]-beta*(controlled[:,1]-MU))
            dt=direct[:,2].sum();ct=pilot[:,2].sum()+controlled[:,2].sum()
            rows.append((dmean,cmean,dt,ct))
            print(c,batch,*(f'{x:.9g}' for x in (beta,dmean,cmean,dt,ct)))
        vals=np.array(rows)
        vd=np.var(vals[:,0],ddof=1);vc=np.var(vals[:,1],ddof=1)
        print('summary',c,'variance_direct',f'{vd:.9g}','variance_control',f'{vc:.9g}',
              'variance_ratio',f'{vc/vd:.9g}','sd_direct',f'{np.sqrt(vd):.9g}',
              'sd_control',f'{np.sqrt(vc):.9g}', 'time_ratio_mean',f'{np.mean(vals[:,3]/vals[:,2]):.9g}',
              'direct_time_median',f'{np.median(vals[:,2]):.9g}','control_time_median',f'{np.median(vals[:,3]):.9g}',
              'mean_difference',f'{np.mean(vals[:,1]-vals[:,0]):.9g}',
              'difference_se',f'{np.std(vals[:,1]-vals[:,0],ddof=1)/np.sqrt(len(vals)):.9g}')

if __name__=='__main__':
    main()
