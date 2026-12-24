"""Estimate a Sobol control coefficient on independent pilot scrambles.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_control_pilot.py
Variance is across independent scrambled estimators, not individual paths.
"""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival


def estimates(seed,n=16,power=12):
    a=0.8;t=np.arange(n+1)/n
    u=qmc.Sobol(d=n,scramble=True,seed=seed).random_base2(power)
    z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
    path=np.cumsum(z@haar_matrix(n),axis=1)/np.sqrt(n)
    control=linear_survival(path,np.full(n+1,a)).mean()
    low=[];high=[]
    for c in (1.0,4.0):
        nodes=a+c*t*(1-t)
        low.append(linear_survival(path,nodes).mean())
        high.append(linear_survival(path,nodes+c/(4*n*n)).mean())
    return np.array([control,*low,*high])


def main():
    mu=2*ndtr(0.8)-1
    all_results={c:[] for c in (1.0,4.0)}
    print('pilot c beta variance_ratio_pilot variance_ratio_one direct_se pilot_se')
    for batch in range(8):
        pilot=np.array([estimates(200000+batch*1000+j) for j in range(16)])
        test=np.array([estimates(200000+batch*1000+100+j) for j in range(64)])
        assert len(set(range(200000+batch*1000,200000+batch*1000+16)) & set(range(200000+batch*1000+100,200000+batch*1000+164)))==0
        for index,c in enumerate((1.0,4.0),start=1):
            beta=np.cov(pilot[:,index],pilot[:,0],ddof=1)[0,1]/np.var(pilot[:,0],ddof=1)
            direct=test[:,index]
            fitted=direct-beta*(test[:,0]-mu)
            one=direct-(test[:,0]-mu)
            upper=test[:,index+2]-beta*(test[:,0]-mu)
            assert np.all(fitted<=upper+1e-14)
            vd=np.var(direct,ddof=1);vp=np.var(fitted,ddof=1);vone=np.var(one,ddof=1)
            values=(beta,vp/vd,vone/vd,np.sqrt(vd/64),np.sqrt(vp/64))
            all_results[c].append(values)
            print(batch,c,*(f'{v:.9g}' for v in values))
    for c,rows in all_results.items():
        v=np.array(rows)
        print('summary',c,'mean_beta',f'{v[:,0].mean():.9g}','mean_ratio',f'{v[:,1].mean():.9g}', 'min_ratio',f'{v[:,1].min():.9g}','max_ratio',f'{v[:,1].max():.9g}', 'wins',int(np.sum(v[:,1]<1)),'mean_one_ratio',f'{v[:,2].mean():.9g}')

if __name__=='__main__':
    main()
