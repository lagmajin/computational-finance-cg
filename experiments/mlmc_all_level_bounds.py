"""Simultaneous fixed-sample Bernoulli variance bounds for all MLMC levels.

OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_all_level_bounds.py data/mlmc_level_reference.csv
Requires NumPy and SciPy. Fixed reference probabilities are estimates.
"""
import argparse
import numpy as np
from scipy.special import betaincinv


def upper_table(n,alpha):
    k=np.arange(n)
    upper=np.r_[betaincinv(k+1,n-k,1-alpha),1.0]
    assert np.all(np.isfinite(upper)) and np.all(np.diff(upper)>=0)
    assert np.isclose(upper[0],-np.expm1(np.log(alpha)/n),rtol=1e-11)
    return upper


def main():
    parser=argparse.ArgumentParser();parser.add_argument('reference');args=parser.parse_args()
    ref=np.genfromtxt(args.reference,delimiter=',',names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0])
    p=ref['count']/ref['total'];assert np.all((0<=p)&(p<1))
    C=np.arange(1,42,dtype=float);w=0.99**C;true_v=w*w*p*(1-p)
    pilot=2000;eps=0.005;target2=eps**2/2;reps=100000
    upper=upper_table(pilot,0.05/len(p))
    rng=np.random.default_rng(24000000)
    names=('plugin','zero_family','all_family')
    results={name:[] for name in names};uncovered=[]
    for start in range(0,reps,10000):
        b=min(10000,reps-start);k=rng.binomial(pilot,p,size=(b,len(p)))
        phat=k/pilot;vhat=w*w*phat*(1-phat)*pilot/(pilot-1)
        p_upper=upper[k]
        # If p is bounded above by u, max p(1-p) for p∈[0,u] occurs at min(u,1/2).
        q=np.minimum(p_upper,0.5);vbound=w*w*q*(1-q)
        all_covered=np.all(p[None,:]<=p_upper,axis=1)
        uncovered.append(~all_covered)
        for name in names:
            if name=='plugin':used=vhat
            elif name=='zero_family':used=np.where(k==0,vbound,vhat)
            else:used=vbound
            S=np.sum(np.sqrt(used*C),axis=1)
            M=np.maximum(1,np.ceil(2/eps**2*np.sqrt(used/C)*S[:,None])).astype(np.int64)
            risk=np.sum(true_v/M,axis=1)
            nominal=np.sum(used/M,axis=1)
            if name=='all_family':
                assert np.all(risk[all_covered]<=target2*(1+1e-12))
            cost=pilot*C.sum()+np.sum(M*C,axis=1)
            results[name].append(np.column_stack((risk,nominal,cost,(risk>target2))))
    print('reference_n',int(ref['total'][0]),'pilots',reps,'levels',len(p),'target_sd',f'{np.sqrt(target2):.9g}', 'any_p_upper_miss',f'{np.mean(np.concatenate(uncovered)):.9g}')
    print('policy conditional_rmse nominal_sd mean_cost exceed_fraction')
    for name,parts in results.items():
        a=np.concatenate(parts)
        print(name,*(f'{x:.9g}' for x in (np.sqrt(np.mean(a[:,0])),np.mean(np.sqrt(a[:,1])),np.mean(a[:,2]),np.mean(a[:,3]))))
    print('bound_zero',f'{upper[0]:.9g}','bound_one',f'{upper[1]:.9g}','bound_all_hits',f'{upper[-1]:.9g}')

if __name__=='__main__':
    main()
