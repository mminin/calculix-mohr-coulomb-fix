#!/usr/bin/env python3
"""Select the default series and the candidates required by explicit build flags."""
import argparse
from pathlib import Path
import re

FORECAST = '0022-skip-converged-residual-forecasts.patch'
MT_SOLVE = '0027-use-serial-triangular-solves-with-mt-factorization.patch'
MT_CORIOLIS = '0030-converge-coriolis-eigenpairs-with-lapack-qz.patch'
# 0028-0029 (residual arc) are retired in patches/<target>/retired: 0033 crosses the stall they targeted.


def select(root, target, forecast=False, mt=False):
    directory = Path(root)/'patches'/target
    patches = list(directory.glob('*.patch'))
    for requested, name, label in ((forecast, FORECAST, 'forecast'), (mt, MT_SOLVE, 'MT solve'),
            (mt, MT_CORIOLIS, 'MT Coriolis')):
        if not requested:
            continue
        candidate = directory/'candidate'/name
        if not candidate.is_file():
            raise ValueError(f'missing requested {label} candidate: {candidate}')
        patches.append(candidate)
    if not patches:
        raise ValueError(f'no patches for {target}')
    numbers = []
    for patch in patches:
        match = re.fullmatch(r'(\d{4})-.+\.patch', patch.name)
        if not match:
            raise ValueError(f'invalid numbered patch: {patch}')
        numbers.append(int(match[1]))
    if len(numbers) != len(set(numbers)):
        raise ValueError('duplicate patch number in selected series')
    return sorted(patches, key=lambda patch:patch.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('2.21', 'master'))
    parser.add_argument('--forecast', action='store_true')
    parser.add_argument('--mt', action='store_true')
    args = parser.parse_args()
    for patch in select(Path(__file__).resolve().parents[1], args.target,
                        args.forecast, args.mt):
        print(patch)
