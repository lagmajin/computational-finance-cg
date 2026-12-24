"""Compare zero-event allocation remedies under a binary escape model.

First generate data/mlmc_level_reference.csv using mlmc_level_reference.jl.
OPENBLAS_NUM_THREADS=1 python3 experiments/mlmc_zero_policy_sweep.py data/mlmc_level_reference.csv
All risks assume independent future samples and fixed estimated probabilities.
"""
import argparse
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('reference')
    args=parser.parse_args()
    ref=np.genfromtxt(args.reference,delimiter=',',names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0])
    p=ref['count']/ref['total'];assert np.all((p>=0)&(p<1))
    C=np.arange(1,42,dtype=float);w=0.99**C;true_v=w*w*p*(1-p)
    pilot=2000;eps=0.005;target=eps/np.sqrt(2);nrep=100000
    policies=('plugin','floor50','floor100','floor500','zero95','zero_family95')
    acc={name:[] for name in policies};rng=np.random.default_rng(23000000)
    for start in range(0,nrep,10000):
        b=min(10000,nrep-start);k=rng.binomial(pilot,p,size=(b,len(p)))
        assert not np.any(k==pilot)
        phat=k/pilot; vhat=w*w*phat*(1-phat)*pilot/(pilot-1)
        for name in policies:
            if name in ('zero95','zero_family95'):
                alpha=0.05 if name=='zero95' else 0.05/len(p)
                pu=-np.expm1(np.log(alpha)/pilot)
                assert pu<0.5
                used=np.where(k==0,w*w*pu*(1-pu),vhat)
            else:
                used=vhat
            S=np.sum(np.sqrt(used*C),axis=1)
            floor={'floor50':50,'floor100':100,'floor500':500}.get(name,1)
            M=np.maximum(floor,np.ceil(2/eps**2*np.sqrt(used/C)*S[:,None])).astype(np.int64)
            risk=np.sum(true_v/M,axis=1)
            cost=pilot*C.sum()+np.sum(M*C,axis=1)
            acc[name].append(np.column_stack((risk,cost,np.sum(M,axis=1),np.sqrt(risk)>target)))
    print(f'reference_n={int(ref["total"][0])} p31={p[31]:.9g} p40={p[40]:.9g} pilots={nrep} target={target:.9g}')
    print('policy conditional_rmse exceed_fraction mean_cost mean_production')
    for name,parts in acc.items():
        a=np.concatenate(parts)
        print(name,*(f'{x:.9g}' for x in (np.sqrt(np.mean(a[:,0])),np.mean(a[:,3]),np.mean(a[:,1]),np.mean(a[:,2]))))
    for name,alpha in (('zero95',0.05),('zero_family95',0.05/41)):
        print('zero_hit_upper',name,f'{-np.expm1(np.log(alpha)/pilot):.9g}')

if __name__=='__main__':
    main()
