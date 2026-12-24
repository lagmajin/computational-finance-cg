"""Cost and continuous-barrier error for discrete and bridge estimators.

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 experiments/barrier_cost.py
Requires NumPy and SciPy. Timings include generation and path evaluation.
"""
from time import perf_counter
import numpy as np
from scipy.special import ndtr
from sobol_continuous_barrier import survival


def sample(method, steps, n, seed, h):
    start=perf_counter()
    rng=np.random.default_rng(seed)
    paths=np.cumsum(rng.standard_normal((n,steps)),axis=1)/np.sqrt(steps)
    values=survival(paths,h) if method=='bridge' else (paths.max(axis=1)<h)
    estimate=float(np.mean(values))
    return estimate,perf_counter()-start


def main():
    h=0.8; n=8192; reps=32
    truth=2*ndtr(h)-1
    methods=[('discrete',16),('bridge',16),('discrete',64),('discrete',256)]
    for i,(name,steps) in enumerate(methods):
        sample(name,steps,512,999+i,h)
    results={m:[] for m in methods}
    for rep in range(reps):
        # Rotate execution order to reduce time-of-run effects.
        ordered=methods[rep%len(methods):]+methods[:rep%len(methods)]
        for name,steps in ordered:
            value,sec=sample(name,steps,n,300000+rep*1000+steps*2+(name=='bridge'),h)
            results[(name,steps)].append((value,sec))
    print(f'truth={truth:.10g} n={n} reps={reps}')
    print('method steps mean bias replicate_std rmse median_ms min_ms max_ms')
    for (name,steps),values in results.items():
        vals=np.array(values)
        delta=vals[:,0]-truth
        print(name,steps,*(f'{x:.8g}' for x in (vals[:,0].mean(),delta.mean(),vals[:,0].std(ddof=1),np.sqrt(np.mean(delta**2)),np.median(vals[:,1])*1000,np.min(vals[:,1])*1000,np.max(vals[:,1])*1000)))
    # Independent follow-up of an unusually high initial 256-step mean.
    fresh=np.array([sample('discrete',256,n,700000+rep*1000,h)[0] for rep in range(128)])
    print(f'fresh_discrete256 nrep=128 mean={fresh.mean():.9g} mean_se={fresh.std(ddof=1)/np.sqrt(len(fresh)):.9g}')

if __name__=='__main__':
    main()
