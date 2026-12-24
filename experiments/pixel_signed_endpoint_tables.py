"""Generate per-stratum one-sided binomial upper tables for endpoint bounds.

PYTHONDONTWRITEBYTECODE=1 python3 experiments/pixel_signed_endpoint_tables.py data/endpoint_tables
The output directory must not already exist.
"""
import argparse
from pathlib import Path
from mlmc_all_level_bounds import upper_table


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--alpha',type=float,default=0.05/2)
    args=parser.parse_args()
    assert 0 < args.alpha < 1
    dest=Path(args.directory)
    dest.mkdir(parents=True,exist_ok=False)
    for n in (2,8,32,64):
        with (dest/f'upper_{n}.csv').open('w') as f:
            f.write('k,upper\n')
            for k,u in enumerate(upper_table(n,args.alpha)):
                f.write(f'{k},{u:.17g}\n')
    print('generated',dest)


if __name__=='__main__':
    main()
