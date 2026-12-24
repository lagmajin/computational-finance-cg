"""Paired per-scramble variance and cost for the fixed mean-height control.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_mean_control_scrambles.py
The 80-vs-64 ratio is inferred from independent-scramble variance, not timed batches.
"""
import numpy as np
from curved_mean_control_confirm import sample


def main():
    sample(9,False);sample(9,True)
    rows=[]
    for i in range(2048):
        seed=1700000+i
        if i%2:
            v=sample(seed,True);d=sample(seed,False)
        else:
            d=sample(seed,False);v=sample(seed,True)
        assert np.isclose(d[0],v[0],atol=1e-14,rtol=0)
        rows.append((d[0],v[1],d[2],v[2]))
    r=np.array(rows);vd=np.var(r[:,0],ddof=1);vc=np.var(r[:,1],ddof=1)
    per_ratio=vc/vd; agg_ratio=per_ratio*80/64
    rng=np.random.default_rng(1900000)
    boot=[]
    for _ in range(5000):
        idx=rng.integers(0,len(r),size=len(r))
        boot.append(np.var(r[idx,1],ddof=1)/np.var(r[idx,0],ddof=1)*80/64)
    print('samples',len(r),'per_scramble_ratio',f'{per_ratio:.9g}',
          'inferred_80_64_ratio',f'{agg_ratio:.9g}',
          'bootstrap_2.5_97.5',*(f'{x:.9g}' for x in np.quantile(boot,[0.025,0.975])))
    print('mean_direct_ms',f'{1000*r[:,2].mean():.9g}',
          'mean_control_ms',f'{1000*r[:,3].mean():.9g}',
          'predicted_total_time_ratio_64_80',f'{64*r[:,3].mean()/(80*r[:,2].mean()):.9g}',
          'median_direct_ms',f'{1000*np.median(r[:,2]):.9g}',
          'median_control_ms',f'{1000*np.median(r[:,3]):.9g}')
    diff=r[:,1]-r[:,0]
    print('mean_correction',f'{diff.mean():.9g}','correction_se',f'{diff.std(ddof=1)/np.sqrt(len(diff)):.9g}')

if __name__=='__main__':
    main()
