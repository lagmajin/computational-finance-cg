"""Compare pre-fixed, split-selected, and multiplicity-adjusted alpha plans.

OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_alpha_select.py data/mlmc_level_reference.csv
The reference probabilities are estimated and treated as fixed.
"""
import argparse
import numpy as np
from mlmc_alpha_allocation import table


def main():
    parser=argparse.ArgumentParser();parser.add_argument('reference');args=parser.parse_args()
    ref=np.genfromtxt(args.reference,delimiter=',',names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0])
    p=ref['count']/ref['total'];assert np.all((0<=p)&(p<1))
    C=np.arange(1,42,dtype=float);w=.99**C;true_v=w*w*p*(1-p)
    weights=[np.ones(41),np.sqrt(C),C,2**((C-1)/10),1/C]
    alpha=[.05*v/v.sum() for v in weights]
    assert all(np.isclose(a.sum(),.05,rtol=1e-14) for a in alpha)
    half=[table(2000,a) for a in alpha]
    full=[table(4000,a) for a in alpha]
    adjusted=[table(4000,a/len(alpha)) for a in alpha]
    eps=.005;target2=eps**2/2;reps=100000; rng=np.random.default_rng(27000000)
    names=('fixed_uniform','fixed_sqrt','split_select','same_adjust','same_naive')
    result={name:[] for name in names};choices={name:np.zeros(5,dtype=int) for name in names}

    def evaluate(k,lookups):
        u=lookups[np.arange(41)[None,:],k]
        q=np.minimum(u,.5);bound=w*w*q*(1-q)
        S=np.sum(np.sqrt(bound*C),axis=1)
        M=np.maximum(1,np.ceil(2/eps**2*np.sqrt(bound/C)*S[:,None])).astype(np.int64)
        risk=np.sum(true_v/M,axis=1)
        cost=4000*C.sum()+np.sum(M*C,axis=1)
        covered=np.all(p[None,:]<=u,axis=1)
        assert np.all(risk[covered]<=target2*(1+1e-12))
        return np.column_stack((risk,cost,~covered,risk>target2))

    for start in range(0,reps,2000):
        b=min(2000,reps-start)
        k1=rng.binomial(2000,p,size=(b,41));k2=rng.binomial(2000,p,size=(b,41));kt=k1+k2
        result['fixed_uniform'].append(evaluate(kt,full[0]));choices['fixed_uniform'][0]+=b
        result['fixed_sqrt'].append(evaluate(kt,full[1]));choices['fixed_sqrt'][1]+=b
        for name,selection_k,selection_tables,final_k,final_tables in (
            ('split_select',k1,half,k2,half),
            ('same_adjust',kt,adjusted,kt,adjusted),
            ('same_naive',kt,full,kt,full),
        ):
            candidates=np.stack([evaluate(selection_k,t) for t in selection_tables],axis=1)
            selected=np.argmin(candidates[:,:,1],axis=1)
            choices[name]+=np.bincount(selected,minlength=5)
            out=np.empty((b,4))
            for i in range(5):
                mask=selected==i
                if np.any(mask):out[mask]=evaluate(final_k[mask],final_tables[i])
            result[name].append(out)
    print('strategy conditional_rmse mean_cost any_bound_miss risk_exceed choices_uniform_sqrt_cost_deep_inverse')
    for name in names:
        v=np.concatenate(result[name])
        print(name,*(f'{x:.9g}' for x in (np.sqrt(v[:,0].mean()),v[:,1].mean(),v[:,2].mean(),v[:,3].mean())),','.join(map(str,choices[name])))
    # A synthetic sanity check shows selection is not hard-coded to one plan.
    # These arbitrary probability vectors do not describe the box scene.
    test_rng=np.random.default_rng(123)
    fake_p=test_rng.beta(.2,5,size=(2000,41))
    fake_k=test_rng.binomial(2000,fake_p)
    fake_cost=[]
    for lookup in half:
        u=lookup[np.arange(41)[None,:],fake_k]
        q=np.minimum(u,.5);bound=w*w*q*(1-q)
        S=np.sum(np.sqrt(bound*C),axis=1)
        M=np.maximum(1,np.ceil(2/eps**2*np.sqrt(bound/C)*S[:,None]))
        fake_cost.append(np.sum(M*C,axis=1))
    fake_choices=np.bincount(np.argmin(fake_cost,axis=0),minlength=5)
    assert np.count_nonzero(fake_choices)>1
    print('synthetic_sanity_choices',','.join(map(str,fake_choices)))

if __name__=='__main__':
    main()
