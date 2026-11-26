#!/usr/bin/env python3
"""Summarise rac.py results.  usage: analyze.py <res_dir> [<res_dir> ...] [--pairs A:B,C:D] [--out tables/x]

Per config (tag): single-model mean over subjects of the seed-averaged per-subject metric, the SD of the
config mean across seeds, the SD across subjects, worst subject, seed ensemble, ensemble + causal smoothing,
mean majority floor; labelled fine-tuning rows on the evaluation subset. Paired Wilcoxon tests on
per-subject seed-averaged accuracy for --pairs.
"""
import os
import re
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def load(dirs):
    dfs = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, '**', 'res_*.csv'), recursive=True):
            x = pd.read_csv(f); x['tag'] = os.path.basename(f)[4:-4]; dfs.append(x)
    return pd.concat(dfs, ignore_index=True)


def per_subject(df, tag, subset='all', k=1, variant_re=r'^seed\d+$', col='acc'):
    x = df[(df.tag == tag) & (df.subset == subset) & (df.k == k) & df.variant.str.match(variant_re)]
    return x.groupby('subject')[col].mean()


def summary(df):
    rows = []
    for tag in sorted(df.tag.unique()):
        x = df[df.tag == tag]
        ks = sorted(x.k.unique()); kmax = max(ks)
        single = x[(x.subset == 'all') & (x.k == 1) & x.variant.str.match(r'^seed\d+$')]
        ps = single.groupby('subject')[['acc', 'f1', 'bacc'] + (['r'] if 'r' in x else [])].mean()
        seed_means = single.groupby('variant')['acc'].mean()
        ens = x[(x.subset == 'all') & (x.variant == 'ens')]
        e1 = ens[ens.k == 1][['acc', 'f1'] + (['r'] if 'r' in x else [])].mean()
        ek = ens[ens.k == kmax][['acc', 'f1'] + (['r'] if 'r' in x else [])].mean()
        r = {'tag': tag, 'n_subj': len(ps), 'n_seeds': single.variant.nunique(),
             'acc': ps.acc.mean() * 100, 'acc_seed_sd': seed_means.std() * 100 if len(seed_means) > 1 else np.nan,
             'acc_subj_sd': ps.acc.std() * 100, 'worst': ps.acc.min() * 100, 'f1': ps.f1.mean() * 100,
             'bacc': ps.bacc.mean() * 100, 'r': ps.r.mean() if 'r' in ps else np.nan,
             'floor': single.groupby('subject')['floor'].first().mean() * 100,
             'ens_acc': e1.acc * 100, 'ens_f1': e1.f1 * 100, f'ens_k{kmax}_acc': ek.acc * 100,
             f'ens_k{kmax}_f1': ek.f1 * 100, f'ens_k{kmax}_r': ek.get('r', np.nan)}
        ad = x[(x.subset == 'all') & (x.variant == 'ens_adabn') & (x.k == 1)]
        if len(ad):
            r['ens_adabn_acc'] = ad.acc.mean() * 100
        for proto in ('oracle', 'last'):     # test-driver epoch selection / fixed final epoch
            pr = x[x.variant.str.match(rf'^seed\d+_{proto}$')]
            if len(pr):
                r[f'{proto}_acc'] = pr.groupby('subject').acc.mean().mean() * 100
        ev = x[x.subset == 'eval']
        for v in sorted(ev.variant.unique()):
            if v.startswith('seed') and '_ft' not in v:
                continue
        base_eval = ev[ev.variant.str.match(r'^seed\d+$')].groupby('subject').acc.mean()
        r['eval_acc'] = base_eval.mean() * 100
        for k in sorted({int(v.split('_ft')[1]) for v in ev.variant if '_ft' in v}):
            ft = ev[ev.variant.str.match(rf'^seed\d+_ft{k}$')].groupby('subject')[['acc', 'f1']].mean()
            r[f'ft{k}_acc'] = ft.acc.mean() * 100; r[f'ft{k}_f1'] = ft.f1.mean() * 100
        for nm in ('pt', 'ff'):           # prototype / full fine-tuning labelled calibration
            for k in sorted({int(v.split('_' + nm)[1]) for v in ev.variant if re.match(rf'^seed\d+_{nm}\d+$', v)}):
                q = ev[ev.variant.str.match(rf'^seed\d+_{nm}{k}$')].groupby('subject')[['acc', 'f1']].mean()
                r[f'{nm}{k}_acc'] = q.acc.mean() * 100; r[f'{nm}{k}_f1'] = q.f1.mean() * 100
        rows.append(r)
    return pd.DataFrame(rows).set_index('tag')


def paired(df, a, b, col='acc'):
    pa, pb = per_subject(df, a, col=col), per_subject(df, b, col=col)
    s = pa.index.intersection(pb.index)
    d = (pb[s] - pa[s]) * 100
    p = wilcoxon(pb[s], pa[s]).pvalue if (d != 0).any() else 1.0
    return {'A': a, 'B': b, 'n': len(s), 'gain_pp': d.mean(), 'improved': int((d > 0).sum()), 'p': p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+'); ap.add_argument('--pairs', default=''); ap.add_argument('--out', default='')
    ap.add_argument('--subjects', default='', help='comma list: also print these subjects')
    a = ap.parse_args()
    df = load(a.dirs)
    s = summary(df)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(s.round(2).to_string())
    pr = pd.DataFrame([paired(df, *p.split(':')) for p in a.pairs.split(',') if p]) if a.pairs else None
    if pr is not None:
        print(pr.round(4).to_string(index=False))
    if a.subjects:
        subs = [int(x) for x in a.subjects.split(',')]
        t = pd.DataFrame({tag: per_subject(df, tag).reindex(subs) * 100 for tag in sorted(df.tag.unique())}).T
        print(t.round(1).to_string())
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        s.to_csv(a.out + '_summary.csv')
        if pr is not None:
            pr.to_csv(a.out + '_pairs.csv', index=False)


if __name__ == '__main__':
    main()
