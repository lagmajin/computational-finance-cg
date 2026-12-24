"""Generate fixed pilot policies and exact one-sided binomial upper tables.

PYTHONDONTWRITEBYTECODE=1 python3 experiments/mlmc_bounce_policy_tables.py data/mlmc_level_reference_independent.csv data/bounce_policy_tables
The output directory is created by this script and must not already exist.
"""
import argparse
from pathlib import Path
import numpy as np
from mlmc_pilot_level_allocation import pilot_counts
from mlmc_all_level_bounds import upper_table


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cost_reference')
    parser.add_argument('output_directory')
    args=parser.parse_args()
    ref=np.genfromtxt(args.cost_reference,delimiter=',',names=True)
    assert len(ref)==41 and np.array_equal(ref['level'],np.arange(41))
    assert np.all(ref['total']==ref['total'][0])
    p=ref['count']/ref['total']
    assert np.all((0<=p)&(p<1)) and p.sum()<=1
    c=np.cumsum(np.r_[1,1-np.cumsum(p[:-1])])
    uniform=pilot_counts(np.ones(41),82000)
    sqrt=pilot_counts(np.sqrt(c),82000)
    dest=Path(args.output_directory)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'policies.csv').open('w') as f:
        f.write('level,cost,uniform,sqrt\n')
        for l in range(41): f.write(f'{l},{c[l]:.17g},{uniform[l]},{sqrt[l]}\n')
    for n in sorted(set(np.r_[uniform,sqrt])):
        u=upper_table(int(n),0.05/41)
        with (dest/f'upper_{n}.csv').open('w') as f:
            f.write('k,upper\n')
            for k,value in enumerate(u): f.write(f'{k},{value:.17g}\n')
    print('directory',dest,'sum_uniform',sum(uniform),'sum_sqrt',sum(sqrt),'distinct_tables',len(set(np.r_[uniform,sqrt])))


if __name__=='__main__':
    main()
