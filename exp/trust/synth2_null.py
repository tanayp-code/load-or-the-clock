#!/usr/bin/env python3
"""Extra drift-free studies for the false-alarm rate of the frozen check (added 2026-11-16).
synth2.csv gave 14/168 false alarms in drift-free studies (8.3%), more than the validation grid's 3.9%. Its studies
use consecutive seeds, so neighbouring studies share 39 of their 40 permutation streams (trustcheck.rest_drift_perm
uses seed + 1 + i). Here the permutation streams of different studies never overlap (seed * 1000 + 1 + i), so the
studies are independent. Model: synth2 'base' (= the validation model), fixed order, no drift, a = 0.5 and 1.
usage: synth2_null.py [--reps 50] [--jobs 10] -> exp/results/trust/synth2_null.csv"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth2 import simulate2, anchor2  # noqa: E402
from trustcheck import method_loso, rest_drift_perm  # noqa: E402
N_PERM = int(os.environ.get('TRUST_NPERM', 40))


def one(cfg):
    d = simulate2('base', order='fixed', a=cfg['a'], b=0.0, c=1.0, seed=cfg['seed'])
    Z, Z0, Zr, yr, sr, rb, rk = anchor2(d)
    R, T, _, _ = rest_drift_perm(Zr, yr, sr, rb, Z, d['y'], d['subject'], 'lr', n_perm=N_PERM, seed=cfg['seed'] * 1000)
    return dict(**cfg, R=R['bacc'], R_p=R['p'], T=T['bacc'], T_p=T['p'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=50); ap.add_argument('--jobs', type=int, default=10)
    a = ap.parse_args()
    cfgs = [dict(a=la, seed=52_000_000 + 10_000 * int(la * 2) + r) for la in (0.5, 1.0) for r in range(a.reps)]
    with Pool(a.jobs) as pool:
        rows = pool.map(one, cfgs)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'exp/results/trust/synth2_null.csv'), index=False)
    fl = (df.R_p < .025) | (df.T_p < .025)
    print(f'{N_PERM} permutations, {len(df)} drift-free studies: false alarms {fl.sum()} ({100 * fl.mean():.1f}%), '
          f'R {int((df.R_p < .025).sum())}, T {int((df.T_p < .025).sum())}; p<=.05 share of tests {np.mean(np.r_[df.R_p, df.T_p] <= .05):.3f}')
