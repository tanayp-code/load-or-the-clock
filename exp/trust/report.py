#!/usr/bin/env python3
"""Summarise the trust-check validation (synthetic) and the real-data audit into one plain-text report.

usage: report.py -> exp/results/trust/report.txt (also printed)
"""
import os
import numpy as np
import pandas as pd

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
T_ = os.path.join(R_, 'exp/results/trust')


def true_cat(r):
    if r.a == 0 and r.b == 0:
        return 'no signal'
    if r.share_true != r.share_true:
        return 'no signal'
    return 'trustworthy' if r.share_true < .2 else ('partly' if r.share_true < .5 else 'mostly')


def tool_cat(v):
    v = str(v)
    return ('no signal' if v.startswith('NO SIGNAL') else 'trustworthy' if v.startswith('TRUSTWORTHY')
            else 'partly' if v.startswith('PARTLY') else 'mostly' if v.startswith('MOSTLY') else v.lower())


def split_verdict(r):
    """The verdict with R and T each tested at .025 (two-test correction); everything else as in verdict()."""
    v = str(r.verdict)
    if 'perm' in r.index and r.perm < 40:
        return 'n/a (<40 permutations)'
    if v.startswith('NO SIGNAL') or v.startswith('NOT TRUSTWORTHY') or v.startswith('UNVERIFIED'):
        return v
    if not ((r.R_p < .025) or (r.T_p < .025)):
        return 'TRUSTWORTHY'
    sh = r.share_tool if 'share_tool' in r.index else r.share
    return 'MOSTLY DRIFT' if sh == sh and sh >= .5 else 'PARTLY DRIFT'


def synth_part(path, out):
    df = pd.read_csv(path)
    out.append(f'== Synthetic validation ({os.path.basename(path)}, {len(df)} simulated studies, 20 subjects each)')
    nul = df[df.b == 0]
    out.append(f'No drift: false alarms at p<.05 (permutation): rest-only {np.mean(nul.R_p < .05):.1%}, drift-only '
               f'{np.mean(nul.T_p < .05):.1%}, either {np.mean((nul.R_p < .05) | (nul.T_p < .05)):.1%} (n={len(nul)}); '
               f'with a per-subject Wilcoxon instead: {np.mean(nul.R_pw < .05):.1%} / {np.mean(nul.T_pw < .05):.1%}')
    fx = df[(df.b > 0) & (df.order == 'fixed')]
    out.append(f'Drift + fixed order: detected (either test) in {np.mean((fx.R_p < .05) | (fx.T_p < .05)):.1%} (n={len(fx)})')
    rd = df[(df.b > 0) & (df.order == 'random')]
    out.append(f'Drift + random order (cannot inflate LOSO): flagged in {np.mean((rd.R_p < .05) | (rd.T_p < .05)):.1%} (n={len(rd)})')
    ok = df[(df.c == 1) & (df.b > 0)].dropna(subset=['share_true', 'share_tool'])
    out.append(f'Drift share, rests drift like the task (c=1): corr(true, estimated) {np.corrcoef(ok.share_true, ok.share_tool)[0, 1]:.2f}, '
               f'bias {np.mean(ok.share_tool - ok.share_true):+.3f}, mean abs. error {np.mean(np.abs(ok.share_tool - ok.share_true)):.3f}, '
               f'95% CI covers the truth in {np.mean((ok.share_true >= ok.ci_lo) & (ok.share_true <= ok.ci_hi)):.0%} (n={len(ok)})')
    h = df[(df.c == .5)].dropna(subset=['share_true', 'share_tool'])
    if len(h):
        out.append(f'Rests drift half as much as the task (c=0.5): bias {np.mean(h.share_tool - h.share_true):+.3f} '
                   f'(estimate is then a lower bound), n={len(h)}')
    g = df.groupby(['order', 'c', 'a', 'b']).agg(n=('M', 'size'), M=('M', 'mean'), R=('R', 'mean'), T=('T', 'mean'),
                                                 flagged=('R_p', lambda p: np.nan), true=('share_true', 'mean'),
                                                 est=('share_tool', 'mean')).reset_index()
    g['flagged'] = df.assign(f=(df.R_p < .05) | (df.T_p < .05)).groupby(['order', 'c', 'a', 'b']).f.mean().values
    out.append(g.round(3).to_string(index=False))
    for a in (.05, .025):
        f = lambda d: (d.R_p < a) | (d.T_p < a)  # noqa: E731
        out.append(f'alpha {a} per test: false alarms {f(nul).mean():.1%}, detection (fixed order) {f(fx).mean():.1%}, '
                   f'random-order drift flagged {f(rd).mean():.1%}')
    e = ok.share_tool - ok.share_true
    out.append(f'drift-share error (c=1): median {np.median(e):+.3f}, 90% of studies within [{np.percentile(e, 5):+.2f}, '
               f'{np.percentile(e, 95):+.2f}], |error| <= .25 in {np.mean(e.abs() <= .25):.0%}')
    df['true_cat'] = df.apply(true_cat, axis=1); df['tool_cat'] = df.verdict.map(tool_cat)
    out.append('\nverdict (rows: truth from the load-free twin, share <.2 / .2-.5 / >.5; columns: tool). The truth cut-offs'
               ' are arbitrary; the tool calls any detected drift at least "partly".')
    out.append(pd.crosstab(df.true_cat, df.tool_cat).to_string())
    agree = np.mean(df.true_cat == df.tool_cat)
    out.append(f'agreement {agree:.1%}')
    df['tool_split'] = df.apply(split_verdict, axis=1).map(tool_cat)
    out.append('\nsame with R and T each at .025 (two-test correction)')
    out.append(pd.crosstab(df.true_cat, df.tool_split).to_string())
    out.append(f'agreement {np.mean(df.true_cat == df.tool_split):.1%}')


def real_part(out):
    """CL-Drive: real_cl_p100.csv (100 permutations) if present, else the first run (30). COG-BCI: the corrected run
    (rests labelled with the adjacent level, real_cog_v2_*.csv) next to the first run (start/end probe, real_v1.csv)."""
    v1 = os.path.join(T_, 'real_v1.csv')
    if not os.path.exists(v1):
        out.append('\n(no real-data results yet)'); return
    v1 = pd.read_csv(v1); v1['probe'] = np.where(v1.dataset == 'COG-BCI', 'startend (first run)', '')
    v1['perm'] = 30
    parts = []
    cl = os.path.join(T_, 'real_cl_p100.csv')
    if os.path.exists(cl):
        c = pd.read_csv(cl); c['perm'] = 100; c['probe'] = ''; parts.append(c)
    else:
        parts.append(v1[v1.dataset == 'CL-Drive'])
    for f in ('real_cog_v2_lr.csv', 'real_cog_v2_rf.csv'):
        if os.path.exists(os.path.join(T_, f)):
            c = pd.read_csv(os.path.join(T_, f)); c['perm'] = 100; c['probe'] = 'adjacent (definition)'; parts.append(c)
    parts.append(v1[v1.dataset == 'COG-BCI'])
    df = pd.concat(parts, ignore_index=True)
    out.append('\n== Real data')
    cols = ['dataset', 'probe', 'perm', 'mods', 'labels', 'norm', 'clf', 'M', 'R', 'R_null', 'R_p', 'T', 'T_null', 'T_p', 'share',
            'ci_lo', 'ci_hi', 'V', 'verdict']
    cols = [c for c in cols if c in df] + (['M3', 'M3_p'] if 'M3' in df else [])
    df['verdict_split'] = df.apply(split_verdict, axis=1)
    cols = cols + ['verdict_split']
    x = df[cols].copy()
    for c in ('M', 'R', 'R_null', 'T', 'T_null', 'share', 'ci_lo', 'ci_hi', 'M3'):
        if c in x:
            x[c] = (100 * x[c]).round(1)
    out.append(x.to_string(index=False))
    s = os.path.join(T_, 'real_shuffle_v1.csv')
    if os.path.exists(s):
        sh = pd.read_csv(s)
        for c in ('true', 'shuffled', 'share', 'bound', 'share_chance'):
            if c in sh:
                sh[c] = (100 * sh[c]).round(1)
        out.append('\nShuffled block labels (balanced accuracy, %; bound = what a perfect load decoder without block '
                   'information scores on the shuffled labels; share = part of the accuracy above max(chance, bound) that '
                   'survives; share_chance = the same relative to chance)')
        out.append(sh.to_string(index=False))
    lee_part(out)


def lee_part(out):
    """Published model (Lee et al. re-implementation), window split, true vs shuffled block labels (local GPU)."""
    base = os.path.join(R_, 'exp/results/raw/local')
    rows = []
    for tag in ('L_lee_self3_cv10_seed0', 'L_lee_self3_cv10_shuf0'):
        f = os.path.join(base, 'res', f'res_{tag}.csv')
        if os.path.exists(f):
            r = pd.read_csv(f); r = r[(r.variant == 'seed0') & (r.subset == 'all') & (r.k == 1)]
            rows.append(dict(run=tag, folds=len(r), acc=100 * r.acc.mean(), bacc=100 * r.bacc.mean(), floor=100 * r.floor.mean()))
        else:
            lg = os.path.join(base, 'logs', f'{tag}.txt')
            if os.path.exists(lg):
                import re
                v = [float(m.group(1)) for m in re.finditer(r'ens ([\d.]+) floor', open(lg).read())]
                if v:
                    rows.append(dict(run=tag + ' (log, running)', folds=len(v), acc=100 * np.mean(v)))
    if rows:
        out.append('\nPublished model, window split (stratified 10-fold, ternary self-report), single seed, local GPU; '
                   'accuracy %; a perfect load decoder without block information would score 52.7% on the shuffled labels')
        out.append(pd.DataFrame(rows).round(1).to_string(index=False))


def main():
    out = []
    for f in ('synth_lr.csv', 'synth_rf.csv'):
        if os.path.exists(os.path.join(T_, f)):
            synth_part(os.path.join(T_, f), out); out.append('')
    real_part(out)
    txt = '\n'.join(out)
    open(os.path.join(T_, 'report.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
