"""Compare fixed per-level pilot allocation under a fixed total sample count.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_pilot_level_allocation.py data/mlmc_level_reference.csv
Each allocation is fixed before seeing the pilot; reference probabilities are estimated.
"""
import argparse
import numpy as np
from mlmc_all_level_bounds import upper_table


def pilot_counts(weights, budget):
    exact = budget * weights / weights.sum()
    counts = np.floor(exact).astype(int)
    left = budget - counts.sum()
    counts[np.argsort(-(exact-counts))[:left]] += 1
    assert counts.sum() == budget and np.all(counts > 0)
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('--reps', type=int, default=30000)
    args=parser.parse_args()
    ref=np.genfromtxt(args.reference, delimiter=',', names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0]) and args.reps>1
    p=ref['count']/ref['total']; assert np.all((0<=p)&(p<1))
    c=np.arange(1,42,dtype=float); w=0.99**c; true_v=w*w*p*(1-p)
    sizes={name:pilot_counts(c**exponent,82000) for name,exponent in
           (('uniform',0),('deep_sqrt',0.5),('deep_linear',1),('shallow_sqrt',-0.5),('shallow_linear',-1))}
    unique=sorted(set(np.concatenate(list(sizes.values()))))
    tables={n:upper_table(int(n),0.05/41) for n in unique}
    rng=np.random.default_rng(35000000)
    counts={name:np.zeros((args.reps,41),dtype=np.int64) for name in sizes}
    # Nested binomial increments give each candidate the same iid prefix at each level.
    for l in range(41):
        running=np.zeros(args.reps,dtype=np.int64); prev=0
        for n in sorted({int(s[l]) for s in sizes.values()}):
            running += rng.binomial(n-prev,p[l],size=args.reps); prev=n
            for name, shape in sizes.items():
                if shape[l]==n: counts[name][:,l]=running
    eps=0.005; results={}
    print('reference_n',int(ref['total'][0]),'reps',args.reps,'pilot_budget',82000)
    print('policy n_0 n_40 conditional_rmse mean_cost pilot_cost bound_miss risk_exceed')
    for name,n in sizes.items():
        u=np.column_stack([tables[n[l]][counts[name][:,l]] for l in range(41)])
        q=np.minimum(u,.5); v=w*w*q*(1-q)
        S=np.sum(np.sqrt(v*c),axis=1)
        M=np.maximum(1,np.ceil(2/eps**2*np.sqrt(v/c)*S[:,None])).astype(np.int64)
        risk=np.sum(true_v/M,axis=1); covered=np.all(p<=u,axis=1)
        assert np.all(risk[covered]<=eps**2/2*(1+1e-12))
        cost=np.sum(n*c)+np.sum(M*c,axis=1)
        results[name]=cost
        print(name,n[0],n[-1],*(f'{x:.9g}' for x in (np.sqrt(risk.mean()),cost.mean(),np.sum(n*c),(~covered).mean(),(risk>eps**2/2).mean())))
    for name,cost in results.items():
        d=cost-results['uniform']
        print('cost_minus_uniform',name,f'{d.mean():.9g}','paired_se',f'{d.std(ddof=1)/np.sqrt(args.reps):.9g}')


if __name__=='__main__':
    main()
