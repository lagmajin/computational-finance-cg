"""Fixed allocations of a family-wise error budget for binomial MLMC bounds.

OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_alpha_allocation.py data/mlmc_level_reference.csv
Requires NumPy and SciPy. Sample-selection of weights is not covered.
"""
import argparse
import numpy as np
from scipy.special import betaincinv


def table(n,alpha):
    k=np.arange(n)
    upper=np.column_stack((betaincinv(k[None,:]+1,n-k[None,:],1-alpha[:,None]),np.ones(len(alpha))))
    assert np.all(np.isfinite(upper)) and np.all(np.diff(upper,axis=1)>=0)
    assert np.allclose(upper[:,0],-np.expm1(np.log(alpha)/n),rtol=1e-10,atol=1e-14)
    return upper


def main():
    parser=argparse.ArgumentParser();parser.add_argument('reference');args=parser.parse_args()
    ref=np.genfromtxt(args.reference,delimiter=',',names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0])
    p=ref['count']/ref['total'];assert np.all((0<=p)&(p<1))
    C=np.arange(1,42,dtype=float);w=0.99**C;true_v=w*w*p*(1-p)
    weights={'uniform':np.ones(41),'sqrt_cost':np.sqrt(C),'cost':C,
             'deep_exp':2**((C-1)/10),'inverse_cost':1/C}
    alpha={name:0.05*v/v.sum() for name,v in weights.items()}
    assert all(np.isclose(v.sum(),0.05,rtol=1e-14) for v in alpha.values())
    tables={name:table(2000,v) for name,v in alpha.items()}
    n=2000;eps=0.005;target2=eps**2/2;reps=100000
    rng=np.random.default_rng(26000000);results={name:[] for name in weights}
    for start in range(0,reps,10000):
        b=min(10000,reps-start);k=rng.binomial(n,p,size=(b,41))
        for name in weights:
            u=tables[name][np.arange(41)[None,:],k]
            q=np.minimum(u,0.5);bound=w*w*q*(1-q)
            covered=np.all(p[None,:]<=u,axis=1)
            S=np.sum(np.sqrt(bound*C),axis=1)
            M=np.maximum(1,np.ceil(2/eps**2*np.sqrt(bound/C)*S[:,None])).astype(np.int64)
            risk=np.sum(true_v/M,axis=1);nominal=np.sum(bound/M,axis=1)
            assert np.all(risk[covered]<=target2*(1+1e-12))
            cost=n*C.sum()+np.sum(M*C,axis=1)
            results[name].append(np.column_stack((risk,cost,~covered,risk>target2,nominal)))
    print('policy alpha_first alpha_last conditional_rmse mean_cost any_bound_miss risk_exceed')
    combined={name:np.concatenate(parts) for name,parts in results.items()}
    baseline=combined['uniform'][:,1]
    for name,v in combined.items():
        diff=v[:,1]-baseline
        print(name,*(f'{x:.9g}' for x in (alpha[name][0],alpha[name][-1],np.sqrt(np.mean(v[:,0])),np.mean(v[:,1]),np.mean(v[:,2]),np.mean(v[:,3]))),
              'paired_cost_difference',f'{diff.mean():.9g}','paired_se',f'{diff.std(ddof=1)/np.sqrt(reps):.9g}')

if __name__=='__main__':
    main()
