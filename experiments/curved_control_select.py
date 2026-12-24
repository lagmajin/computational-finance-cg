"""Choose a coefficient of 0 or 1 using independent pilot scrambles.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_control_select.py
This compares estimator variances, not equal-time cost or exact error.
"""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival

N=16; A=0.8; H=haar_matrix(N); T=np.arange(N+1)/N
CURVES=(0.5,1.0,1.5,2.0,4.0)


def estimates(seed):
    u=qmc.Sobol(d=N,scramble=True,seed=seed).random_base2(12)
    z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
    path=np.cumsum(z@H,axis=1)/np.sqrt(N)
    result=[]
    for c in CURVES:
        lower=linear_survival(path,A+c*T*(1-T)).mean()
        control=linear_survival(path,np.full(N+1,A+c/6)).mean()
        # Adding the known control mean does not change the sample variance.
        result.append((lower,lower-control))
    return np.array(result)


def main():
    groups={c:[] for c in CURVES}
    print('c batch selected_control eval_ratio selected_ratio direct_mean selected_mean')
    for batch in range(32):
        seedbase=3000000+batch*1000
        pilot=np.array([estimates(seedbase+j) for j in range(16)])
        test=np.array([estimates(seedbase+100+j) for j in range(64)])
        for i,c in enumerate(CURVES):
            pv=np.var(pilot[:,i,:],axis=0,ddof=1)
            tv=np.var(test[:,i,:],axis=0,ddof=1)
            selected=int(pv[1] < pv[0]); ratio=tv[1]/tv[0]
            direct_mean=test[:,i,0].mean()
            selected_mean=test[:,i,selected].mean() + (2*ndtr(A+c/6)-1 if selected else 0.0)
            groups[c].append((selected,ratio,ratio if selected else 1.0,direct_mean,selected_mean))
            print(c,batch,selected,f'{ratio:.9g}',f'{(ratio if selected else 1.0):.9g}',f'{direct_mean:.12g}',f'{selected_mean:.12g}')
    for c,values in groups.items():
        v=np.array(values)
        print('summary',c,'selected',int(v[:,0].sum()),'eval_ratio_mean',f'{v[:,1].mean():.9g}',
              'selected_ratio_mean',f'{v[:,2].mean():.9g}',
              'selected_worse',int(np.sum(v[:,2]>1)),
              'missed_eval_gain',int(np.sum((v[:,0]==0)&(v[:,1]<1))),
              'max_selected_ratio',f'{v[:,2].max():.9g}',
              'final_mean_var_ratio',f'{np.var(v[:,4],ddof=1)/np.var(v[:,3],ddof=1):.9g}',
              'final_mean_difference',f'{np.mean(v[:,4]-v[:,3]):.9g}',
              'difference_se',f'{np.std(v[:,4]-v[:,3],ddof=1)/np.sqrt(len(v)):.9g}')
        rng=np.random.default_rng(3330000)
        ix=rng.integers(0,len(v),size=(10_000,len(v)))
        ratios=np.var(v[ix,4],axis=1,ddof=1)/np.var(v[ix,3],axis=1,ddof=1)
        print('bootstrap',c,*(f'{q:.9g}' for q in np.quantile(ratios,[0.025,0.975])))

if __name__=='__main__':
    main()
