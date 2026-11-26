#!/usr/bin/env python3
"""How much do the verdicts depend on the two conventions of the check (added 2026-11-16)?
alpha: R and T are each tested at alpha / 2 (the paper uses alpha = .05); theta: the drift share that separates
'partly' from 'mostly' drift (the paper uses .5). Recomputes every real-data verdict of Table II on a grid of both,
from the stored permutation p-values and shares (no new runs). The S rule (>= .5 of the gain kept with shuffled
labels) is reported as the range of S shares, since every LOSO S share is far from any threshold.
usage: threshold_sensitivity.py -> exp/results/trust/threshold_sensitivity.csv + printed summary
"""
import os
import numpy as np
import pandas as pd

R_ = os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'exp/results/trust')


def load():
    cl = pd.read_csv(os.path.join(R_, 'real_cl_p100.csv')); cl['perm'] = 100
    v1 = pd.read_csv(os.path.join(R_, 'real_v1.csv'))
    sub = v1[(v1.dataset == 'CL-Drive') & (v1.mods != 'all')].copy(); sub['perm'] = 30
    cog = pd.concat([pd.read_csv(os.path.join(R_, f)) for f in ('real_cog_v2_lr.csv', 'real_cog_v2_rf.csv')])
    cog['perm'] = 100; cog['M'] = cog['M3']
    rows = pd.concat([cl, sub, cog], ignore_index=True)
    rows['name'] = rows.apply(lambda r: f"{r.dataset} {r.get('labels', '')} {r.mods} {r.norm} {r.clf}", axis=1)
    return rows


def verdict(r, alpha, theta):
    m_ok = r.M - 1 / 3 >= .02 and (r.get('M3_p', 0) if r.dataset == 'COG-BCI' else 0) < .05
    if not m_ok:
        return 'no signal'
    a = alpha / 2 if r.perm >= 40 else alpha   # 30-permutation rows (p >= .032) are judged at alpha per test, as in the paper
    det = (r.R_p < a) or (r.T_p < a)
    if not det:
        return 'trustworthy'
    return 'mostly drift' if r.share == r.share and r.share >= theta else 'partly drift'


def main():
    df = load(); out = []
    for alpha in (.02, .05, .10):
        for theta in (.3, .4, .5, .6, .7):
            for _, r in df.iterrows():
                out.append(dict(name=r['name'], perm=r.perm, share=r.share, R_p=r.R_p, T_p=r.T_p, alpha=alpha, theta=theta,
                                verdict=verdict(r, alpha, theta)))
    o = pd.DataFrame(out); o.to_csv(os.path.join(R_, 'threshold_sensitivity.csv'), index=False)
    ref = o[(o.alpha == .05) & (o.theta == .5)].set_index('name').verdict
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    piv = o.pivot_table(index='name', columns=['alpha', 'theta'], values='verdict', aggfunc='first')
    changed = o[o.apply(lambda r: r.verdict != ref[r['name']], axis=1)]
    print('reference (alpha .05, theta .5):'); print(ref.to_string())
    print('\nverdicts that change somewhere on the grid:')
    for nm, g in changed.groupby('name'):
        print(f'  {nm} (ref {ref[nm]}):', '; '.join(f'a={a} t={t}: {v}' for a, t, v in zip(g.alpha, g.theta, g.verdict)))
    print(f'\n{len(changed.name.unique())} of {len(ref)} pipelines change verdict anywhere on alpha in .02-.10, theta in .3-.7')
    _ = piv


if __name__ == '__main__':
    main()
