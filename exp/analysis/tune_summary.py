#!/usr/bin/env python3
"""Honest tuning of the transformer (Kaggle jobs rac-tune-z / rac-tune-zero, 2026-11-16).

Six configurations per normalisation (c0 = the paper's default). Selection uses ONLY the validation drivers: the
configuration with the highest mean best-epoch validation macro-F1 (over folds and seeds) is chosen; its test-driver
accuracy is reported afterwards, next to the default. Each configuration also has a drift-only twin (trained on rests
only, three seeds), so the drift share of every configuration is known.
usage: tune_summary.py [raw dirs...] -> exp/results/tables/tune.csv
"""
import os
import sys
import glob
import numpy as np
import pandas as pd

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
CFG = {0: 'default (12 ep, lr 1e-3, width 64, dropout .2)', 1: 'augmentation (Lee et al.)', 2: 'dropout .4, weight decay .05',
       3: 'width 32', 4: 'width 128', 5: '24 epochs, lr 5e-4'}


def load(dirs):
    rows = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, 'res_U_*.csv')):
            tag = os.path.basename(f)[4:-4]; r = pd.read_csv(f); r['tag'] = tag; rows.append(r)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    dirs = sys.argv[1:] or [os.path.join(R_, 'exp/results/raw', s, 'res') for s in ('rac-tune-z', 'rac-tune-zero')]
    df = load(dirs); out = []
    if df.empty:
        sys.exit('no results yet')
    for norm in ('z', 'zero'):
        for c in range(6):
            tag = f'U_{norm}_c{c}'; m = df[df.tag == tag]; t = df[df.tag == tag + '_drift']
            if m.empty or m.subject.nunique() < 21:
                continue
            single = m[m.variant.isin(['seed0', 'seed1', 'seed2']) & (m.subset == 'all') & (m.k == 1)]
            ens = m[(m.variant == 'ens') & (m.subset == 'all') & (m.k == 1)]
            val = m[m.variant.str.endswith('_valf1')]
            row = dict(norm=norm, cfg=c, desc=CFG[c], val_f1=val.f1.mean(), acc=single.acc.mean(), bacc=single.bacc.mean(),
                       f1=single.f1.mean(), ens_acc=ens.acc.mean(), floor=single.floor.mean())
            if not t.empty and t.subject.nunique() == 21:
                ts = t[t.variant.isin(['seed0', 'seed1', 'seed2']) & (t.subset == 'all') & (t.k == 1)]
                row['T'] = ts.bacc.mean(); row['share'] = (row['T'] - 1 / 3) / (row['bacc'] - 1 / 3)
            out.append(row)
    o = pd.DataFrame(out)
    os.makedirs(os.path.join(R_, 'exp/results/tables'), exist_ok=True)
    o.to_csv(os.path.join(R_, 'exp/results/tables/tune.csv'), index=False)
    pd.set_option('display.width', 220)
    print((o.assign(**{k: o[k] * 100 for k in o.columns if k in ('val_f1', 'acc', 'bacc', 'f1', 'ens_acc', 'floor', 'T', 'share')}))
          .round(1).to_string(index=False))
    for norm, g in o.groupby('norm'):
        b = g.loc[g.val_f1.idxmax()]; d0 = g[g.cfg == 0]
        print(f'{norm}: selected c{int(b.cfg)} ({b.desc}) by validation F1 {100 * b.val_f1:.1f}: test acc {100 * b.acc:.1f} '
              f'(default {100 * d0.acc.iloc[0]:.1f}), share {100 * b.get("share", np.nan):.0f}% '
              f'(default {100 * d0.share.iloc[0] if "share" in d0 else np.nan:.0f}%)')


if __name__ == '__main__':
    main()
