"""Generate fixed-n one-sided binomial upper bounds for the MLMC experiment.

PYTHONDONTWRITEBYTECODE=1 python3 experiments/mlmc_cp_table.py > data/mlmc_cp_upper.csv
Requires NumPy and SciPy; Julia experiment validates the generated table.
"""
import argparse
from mlmc_all_level_bounds import upper_table


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--n",type=int,default=2000)
    parser.add_argument("--levels",type=int,default=41)
    args=parser.parse_args()
    assert args.n > 0 and args.levels > 0
    values=upper_table(args.n,0.05/args.levels)
    print('k,upper')
    for k,value in enumerate(values):
        print(f'{k},{value:.17g}')

if __name__=='__main__':
    main()
