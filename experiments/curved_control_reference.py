"""Compare two known-mean constant-boundary controls on independent scrambles.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/curved_control_reference.py
"""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from sobol_haar import haar_matrix
from curved_boundary_bounds import linear_survival

N=16; A=0.8; H=haar_matrix(N); T=np.arange(N+1)/N


def estimate(seed,c):
    u=qmc.Sobol(d=N,scramble=True,seed=seed).random_base2(12)
    z=ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))
    path=np.cumsum(z@H,axis=1)/np.sqrt(N)
    lower=linear_survival(path,A+c*T*(1-T)).mean()
    controls=[linear_survival(path,np.full(N+1,h)).mean() for h in (A,A+c/6)]
    return [lower,*controls]


def main():
    print('c batch control beta var_ratio fixed_one_ratio')
    for c in (1.0,4.0):
        summary={name:[] for name in ('base','mean_height')}
        for batch in range(8):
            base=600000+batch*1000
            pilot=np.array([estimate(base+j,c) for j in range(16)])
            test=np.array([estimate(base+100+j,c) for j in range(64)])
            vd=np.var(test[:,0],ddof=1)
            for i,(name,h) in enumerate((('base',A),('mean_height',A+c/6)),start=1):
                beta=np.cov(pilot[:,0],pilot[:,i],ddof=1)[0,1]/np.var(pilot[:,i],ddof=1)
                mu=2*ndtr(h)-1
                fit=test[:,0]-beta*(test[:,i]-mu)
                one=test[:,0]-(test[:,i]-mu)
                ratio=np.var(fit,ddof=1)/vd
                ratio1=np.var(one,ddof=1)/vd
                summary[name].append((beta,ratio,ratio1))
                print(c,batch,name,*(f'{v:.9g}' for v in (beta,ratio,ratio1)))
        for name,rows in summary.items():
            v=np.array(rows)
            print('summary',c,name,'mean_beta',f'{v[:,0].mean():.9g}',
                  'ratio_mean',f'{v[:,1].mean():.9g}', 'ratio_min',f'{v[:,1].min():.9g}',
                  'ratio_max',f'{v[:,1].max():.9g}', 'wins',int(np.sum(v[:,1]<1)),
                  'fixed_one_mean',f'{v[:,2].mean():.9g}')

if __name__=='__main__':
    main()
