"""Generate fixed-n one-sided binomial upper bounds for the MLMC experiment.

PYTHONDONTWRITEBYTECODE=1 python3 experiments/mlmc_cp_table.py > data/mlmc_cp_upper.csv
Requires NumPy and SciPy; Julia experiment validates the generated table.
"""
from mlmc_all_level_bounds import upper_table


def main():
    values=upper_table(2000,0.05/41)
    print('k,upper')
    for k,value in enumerate(values):
        print(f'{k},{value:.17g}')

if __name__=='__main__':
    main()
