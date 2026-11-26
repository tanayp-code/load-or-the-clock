#!/usr/bin/env python3
"""Lee et al. 2026 re-implementation (Kaggle rac-k1: self-report labels, rac-k2: objective labels) and stronger
labelled calibration for our transformer (rac-k2 A2_*).

Both Kaggle sessions hit the 6-h limit. A config that did not finish has no res_*.csv; its worker log still has one
line per finished test driver with the 3-seed ensemble accuracy ('ens': each seed's epoch picked on the validation
drivers, softmax averaged) and the fold's majority floor. All Lee LOSO numbers below therefore use 'ens' per driver
(the same quantity for finished and unfinished configs); paired tests use the drivers present in both arms.
Optional extra result dirs (e.g. a completion job) are read the same way: lee_k.py [extra_dir ...]

usage: lee_k.py -> exp/results/tables/lee_k.csv (+ printed summary)
"""
import os
import re
import sys
import glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from stats import holm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load, per_subject  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
RAW = os.path.join(R, 'exp/results/raw')
LINE = re.compile(r'\[(\S+)\] \d+/\d+ subj (\d+): eps \[[^\]]*\] single [\d.]+ ens ([\d.]+) floor ([\d.]+)')
rng = np.random.default_rng(0)


def log_ens(dirs):
    """Per-fold ensemble accuracy and floor from worker logs; tags of split jobs (TAG__pN) are merged."""
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, 'logs', 'w*.txt'))):
            for line in open(f):
                m = LINE.match(line)
                if m:
                    rows.append(dict(tag=m.group(1).split('__')[0], fold=int(m.group(2)), ens=float(m.group(3)),
                                     floor=float(m.group(4))))
    return pd.DataFrame(rows).drop_duplicates(['tag', 'fold'], keep='last')


def ci(d, n=10000):
    d = np.asarray(d, float)
    return np.percentile(d[rng.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def paired(a, b, alt='two-sided'):
    """a, b: Series indexed by driver (values in [0,1]); returns the b - a difference in pp on common drivers."""
    s = a.index.intersection(b.index); d = (b[s] - a[s]).values * 100
    p = wilcoxon(d, alternative=alt).pvalue if np.any(d != 0) else 1.0
    lo, hi = ci(d)
    return dict(n=len(d), a=a[s].mean() * 100, b=b[s].mean() * 100, diff=d.mean(), ci_lo=lo, ci_hi=hi,
                improved=int((d > 0).sum()), p=p)


def full_floor(label, n_val=3):
    """Majority floor of an honest LOSO split over all 21 drivers, computed from the labels alone (no training)."""
    d = np.load(os.path.join(R, 'data_built/cldrive_lee.npz'), allow_pickle=False)
    v = np.rint(d['y_selfreport'].astype(np.float32))
    y = (np.where(v <= 3, 0, np.where(v <= 6, 1, 2)) if label == 'selfreport' else (v >= 5)).astype(int)
    subj = d['subject']; S = np.unique(subj); out = {}
    for tp in S:
        others = S[S != tp]
        val = np.random.default_rng(1000 + int(tp)).choice(others, size=n_val, replace=False)
        tr = np.isin(subj, np.setdiff1d(others, val))
        out[int(tp)] = float((y[subj == tp] == np.bincount(y[tr]).argmax()).mean())
    return pd.Series(out)


def main():
    dirs = [os.path.join(RAW, s) for s in ('rac-k1', 'rac-k2')] + sys.argv[1:]
    E = log_ens(dirs)
    ens = lambda tag: E[E.tag == tag].set_index('fold').ens  # noqa: E731
    flo = lambda tag: E[E.tag == tag].set_index('fold').floor  # noqa: E731
    df = load([os.path.join(d, 'res') for d in dirs])
    df['tag'] = df.tag.str.split('__').str[0]
    rows = []

    def add(group, name, **kw):
        rows.append(dict(group=group, comparison=name, **kw)); r = rows[-1]
        txt = ' '.join(f'{k}={v:.4f}' if k == 'p' else f'{k}={v:.1f}' if isinstance(v, float) else f'{k}={v}'
                       for k, v in r.items() if k not in ('group', 'comparison'))
        print(f'{group:28s} {name:42s} {txt}')

    # 1. self-report labels, their protocols: 10-fold window CV and LOSO, ternary (K_self3_*) and binary (K_self2_*)
    for tag, lab in (('K_self3_cv10', 'ternary 10-fold window CV'), ('K_self2_cv10', 'binary 10-fold window CV'),
                     ('K_self3_loso', 'ternary LOSO, train-norm'), ('K_self2_loso', 'binary LOSO, train-norm'),
                     ('K_self3_session', 'ternary LOSO, session z')):
        e, f = ens(tag), flo(tag)
        if not len(e):
            continue
        kw = dict(n=len(e), ens=e.mean() * 100, floor=f.mean() * 100, below_floor=int((e < f).sum()))
        x = df[(df.tag == tag) & (df.subset == 'all') & (df.k == 1)]
        if x.subject.nunique() == len(e):          # per-seed variants only when every fold has its csv rows
            for v, rx in (('single', r'^seed\d+$'), ('oracle', r'^seed\d+_oracle$'), ('last', r'^seed\d+_last$')):
                kw[v] = x[x.variant.str.match(rx)].groupby('subject').acc.mean().mean() * 100
        if 'loso' in tag or 'session' in tag:
            ff = full_floor('selfreport' if 'self3' in tag else 'selfreport2')
            kw.update(floor21=ff.mean() * 100, max21=(e.sum() + (21 - len(e))) / 21 * 100,
                      p=wilcoxon(e - f, alternative='less').pvalue)      # ens below the fold's floor, one-sided
        add('Lee, self-report', lab, **kw)
    s3 = paired(ens('K_self3_loso'), ens('K_self3_session'))
    add('Lee, self-report', 'ternary LOSO: session z vs train-norm', **s3)

    # 2. objective labels, our protocol (honest LOSO): zero calibration vs Z vs session z, Lee vs our transformer
    lz, lr, ls = ens('K_obj_train'), ens('K_obj_rest'), ens('K_obj_session')
    for name, s in (('Lee zero-cal', lz), ('Lee Z', lr), ('Lee session z', ls)):
        add('Lee, objective', name, n=len(s), ens=s.mean() * 100, floor=flo(name and {'Lee zero-cal': 'K_obj_train',
            'Lee Z': 'K_obj_rest', 'Lee session z': 'K_obj_session'}[name]).mean() * 100)
    add('Lee, objective', 'Z vs zero-cal', **paired(lz, lr))
    add('Lee, objective', 'session z vs zero-cal', **paired(lz, ls))
    add('Lee, objective', 'session z vs Z', **paired(lr, ls))
    a = load([os.path.join(RAW, s, 'res') for s in ('rac-a',)])
    ours = lambda tag: a[(a.tag == tag) & (a.subset == 'all') & (a.k == 1) & (a.variant == 'ens')].set_index('subject').acc  # noqa: E731
    add('Lee, objective', 'ours vs Lee, zero-cal (ens)', **paired(lz, ours('A_train_base')))
    add('Lee, objective', 'ours vs Lee, Z (ens)', **paired(lr, ours('A_rest_base')))
    fc = pd.read_csv(os.path.join(R, 'exp/results/feat/feat_cldrive.csv'))
    rf = lambda n: fc[(fc.protocol == 'loso') & (fc.norm == n) & (fc.clf == 'rf')].set_index('fold').acc  # noqa: E731
    add('Lee, objective', 'RF vs Lee, zero-cal', **paired(lz, rf('train')))
    add('Lee, objective', 'RF vs Lee, Z', **paired(lr, rf('rest')))

    # 3. labelled calibration on the evaluation blocks (single-seed means): head / prototype / full fine-tuning,
    #    for our transformer (A2_*) and for Lee with Z (K_obj_rest); against no fine-tuning and against label-free Z
    for tag, nm in (('A2_train_base', 'ours zero-cal'), ('A2_rest_base', 'ours Z'), ('K_obj_rest', 'Lee Z')):
        if not (df.tag == tag).any():
            continue
        fam = 'Labelled calibration, Lee' if tag.startswith('K') else 'Labelled calibration, ours'
        base = per_subject(df, tag, subset='eval')
        add(fam, f'{nm}: no fine-tuning', n=len(base), acc=base.mean() * 100)
        # head re-training of our transformer is family F8 in stats.py (first run); here prototypes and full FT
        for mode, lab in ((('ft', 'head'),) if tag.startswith('K') else ()) + (('pt', 'prototype'), ('ff', 'full')):
            for k in (1, 3, 6, 18):
                x = per_subject(df, tag, subset='eval', variant_re=rf'^seed\d+_{mode}{k}$')
                if len(x):
                    add(fam, f'{nm}: {lab} k={k} vs none', **paired(base, x))
    zr = per_subject(df, 'A2_rest_base', subset='eval')
    for mode, lab in (('ft', 'head'), ('pt', 'prototype'), ('ff', 'full')):
        x = per_subject(df, 'A2_train_base', subset='eval', variant_re=rf'^seed\d+_{mode}18$')
        add('Labelled calibration, ours', f'label-free Z vs zero-cal + {lab} k=18', **paired(x, zr))
    out = pd.DataFrame(rows)
    out['p_holm'] = np.nan
    for g, ix in out[out.p.notna()].groupby('group').groups.items():
        out.loc[ix, 'p_holm'] = holm(out.loc[ix, 'p'].values)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print(out[out.p.notna()][['group', 'comparison', 'n', 'diff', 'p', 'p_holm']].round(4).to_string(index=False))
    out.to_csv(os.path.join(R, 'exp/results/tables/lee_k.csv'), index=False)


if __name__ == '__main__':
    main()
