"""Conditional MLMC variance under an independently measured binary escape model.

OPENBLAS_NUM_THREADS=1 julia --project=. experiments/mlmc_level_reference.jl > data/mlmc_level_reference.csv
python3 experiments/mlmc_conditional_risk.py data/mlmc_level_reference.csv
Requires NumPy. Reference probabilities are estimates and treated as fixed.
"""
import argparse
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('--pilots',type=int,default=100000)
    args=parser.parse_args()
    ref=np.genfromtxt(args.reference,delimiter=',',names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0])
    p=ref['count']/ref['total'];assert np.all((p>=0)&(p<1))
    C=np.arange(1,42,dtype=float);weight=0.99**C; true_v=weight**2*p*(1-p)
    pilot=2000;eps=0.005;target=eps/np.sqrt(2)
    pu=-np.expm1(np.log(0.05)/pilot); upper_v=weight**2*pu*(1-pu)
    rng=np.random.default_rng(22000000); chunk=10000
    acc={name:[] for name in ('plugin','zero_upper')}
    for start in range(0,args.pilots,chunk):
        b=min(chunk,args.pilots-start)
        k=rng.binomial(pilot,p,size=(b,len(p)))
        assert not np.any(k==pilot)
        phat=k/pilot;vhat=weight**2*phat*(1-phat)*pilot/(pilot-1)
        for name in acc:
            used=np.where(k==0,upper_v,vhat) if name=='zero_upper' else vhat
            S=np.sum(np.sqrt(used*C),axis=1)
            M=np.maximum(1,np.ceil(2/eps**2*np.sqrt(used/C)*S[:,None])).astype(np.int64)
            risk=np.sum(true_v/M,axis=1)
            nominal=np.sum(used/M,axis=1)
            zero_risk=np.sum(np.where(k==0,true_v/M,0.0),axis=1)
            # This event probability is only for plugin zero-hit levels, M=1.
            if name=='plugin':
                assert np.all(M[k==0]==1)
                prob=-np.expm1(np.sum(np.where(k==0,np.log1p(-p),0.0),axis=1))
            else:
                prob=np.zeros(b)
            cost=pilot*C.sum()+np.sum(M*C,axis=1)
            acc[name].append(np.column_stack((risk,nominal,zero_risk,prob,cost,(k==0).sum(axis=1))))
    print(f'reference_n={int(ref["total"][0])} p31={p[31]:.9g} p40={p[40]:.9g} pilots={args.pilots} target={target:.9g}')
    print('strategy conditional_rmse mean_nominal_sd conditional_sd_median conditional_sd_p99 frac_sd_gt_target zero_risk_fraction rare_hit_probability mean_cost zero_levels')
    for name,parts in acc.items():
        a=np.concatenate(parts);risk=a[:,0];sd=np.sqrt(risk)
        print(name,*(f'{x:.9g}' for x in (np.sqrt(np.mean(risk)),np.mean(np.sqrt(a[:,1])),np.median(sd),np.quantile(sd,0.99),np.mean(sd>target),np.mean(a[:,2])/np.mean(risk),np.mean(a[:,3]),np.mean(a[:,4]),np.mean(a[:,5]))))

if __name__=='__main__':
    main()
