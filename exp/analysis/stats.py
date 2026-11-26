#!/usr/bin/env python3
"""Paired statistics for every comparison the paper reports: mean per-subject difference (pp), 95% bootstrap CI
(percentile, 10,000 resamples of subjects), Wilcoxon signed-rank p (two-sided; one-sided 'greater' for the negative
controls against chance) and Holm-adjusted p within each family of tests.

usage: stats.py  -> exp/results/tables/stats.csv (+ printed table)
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load, per_subject  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
RAW, FEAT = os.path.join(R, 'exp/results/raw'), os.path.join(R, 'exp/results/feat')
rng = np.random.default_rng(0)


def boot_ci(d, n=10000):
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def test(a, b, alt='two-sided'):
    """a, b: per-subject Series in [0,1] (b may be a scalar chance level). Returns diff b-a in pp."""
    if np.isscalar(b):
        d = (a - b) * 100
    else:
        s = a.index.intersection(b.index); d = (b[s] - a[s]) * 100
    d = d.values if hasattr(d, 'values') else np.asarray(d)
    p = wilcoxon(d, alternative=alt).pvalue if np.any(d != 0) else 1.0
    lo, hi = boot_ci(d)
    return dict(n=len(d), diff=d.mean(), ci_lo=lo, ci_hi=hi, improved=int((d > 0).sum()), p=p)


def feat_series(fname, norm, clf, protocol='loso', col='acc'):
    x = pd.read_csv(os.path.join(FEAT, fname))
    x = x[(x.protocol == protocol) & (x.norm == norm) & (x.clf == clf)]
    return x.set_index('fold')[col]


def main():
    df = load([os.path.join(RAW, s, 'res') for s in ('rac-a', 'rac-bce', 'rac-dgh')])
    loc = load([os.path.join(RAW, 'local', 'res')])
    T = lambda tag, col='acc', d=df: per_subject(d, tag, col=col)  # noqa: E731
    E = lambda tag, v=r'^seed\d+$': per_subject(df, tag, subset='eval', variant_re=v)  # noqa: E731
    rows = []

    def add(fam, name, res):
        rows.append(dict(family=fam, comparison=name, **res))
    # F1: primary, rest Z vs zero calibration on CL-Drive (all modalities)
    add('F1 primary', 'Transformer Z vs zero', test(T('A_train_base'), T('A_rest_base')))
    for c in ('lr', 'rf', 'hgb'):
        add('F1 primary', f'{c.upper()} Z vs zero', test(feat_series('feat_cldrive.csv', 'train', c), feat_series('feat_cldrive.csv', 'rest', c)))
    # F2: learned rest designs vs Z (transformer)
    for tag, nm in (('A_rest_anchor', 'Z+A'), ('A_rest_film', 'Z+F'), ('A_rest_both', 'Z+A+F'), ('A_rest_both_j', 'Z+A+F+J'),
                    ('A_rest_base_j', 'Z+J'), ('A_rest_bcm', 'Z+BCM'), ('A_scenario_base', 'per-scenario rest')):
        add('F2 learned vs Z', f'{nm} vs Z', test(T('A_rest_base'), T(tag)))
    # F3: transductive vs Z
    add('F3 transductive vs Z', 'Transformer session vs Z', test(T('A_rest_base'), T('A_session_base')))
    add('F3 transductive vs Z', 'Transformer calm vs Z', test(T('A_rest_base'), T('A_calm_base')))
    for c in ('lr', 'rf', 'hgb'):
        for n in ('session', 'calm'):
            add('F3 transductive vs Z', f'{c.upper()} {n} vs Z', test(feat_series('feat_cldrive.csv', 'rest', c), feat_series('feat_cldrive.csv', n, c)))
    # F4: negative controls, balanced accuracy vs chance 1/3 (one-sided)
    add('F4 controls vs chance', 'Transformer rest->next, anchored', test(T('F_restonly_rest', 'bacc'), 1 / 3, 'greater'))
    add('F4 controls vs chance', 'Transformer rest->next, train-norm', test(T('F_restonly_train', 'bacc'), 1 / 3, 'greater'))
    for c in ('lr', 'rf', 'hgb'):
        add('F4 controls vs chance', f'{c.upper()} rest->next, anchored', test(feat_series('feat_cldrive_rest2task.csv', 'rest', c, 'restonly', 'bacc'), 1 / 3, 'greater'))
        add('F4 controls vs chance', f'{c.upper()} rest-trained->task', test(feat_series('feat_cldrive_rest2task.csv', 'rest', c, 'rest2task', 'bacc'), 1 / 3, 'greater'))
    # F5: replications, Z vs zero calibration
    for pre, nm in (('B', 'CL-Drive no gaze'), ('C', 'CL-Drive ECG+EDA'), ('E', 'CL-Drive self-report'), ('G', 'drivedb'), ('H', 'WESAD')):
        add('F5 replication Z vs zero', f'Transformer {nm}', test(T(f'{pre}_train_base'), T(f'{pre}_rest_base')))
    add('F5 replication Z vs zero', 'Transformer WESAD stress/amusement', test(T('H2_train_base', d=loc), T('H2_rest_base', d=loc)))
    for fn, nm in (('feat_cldrive_noGaze.csv', 'CL-Drive no gaze'), ('feat_cldrive_ecgEda.csv', 'CL-Drive ECG+EDA'),
                   ('feat_cldrive_self.csv', 'CL-Drive self-report'), ('feat_drivedb.csv', 'drivedb'), ('feat_wesad.csv', 'WESAD'),
                   ('feat_wesad_sa.csv', 'WESAD stress/amusement')):
        for c in ('lr', 'rf', 'hgb'):
            add('F5 replication Z vs zero', f'{c.upper()} {nm}', test(feat_series(fn, 'train', c), feat_series(fn, 'rest', c)))
    # F6: shorter rests vs the full rest (transformer)
    for b in (1, 3, 6):
        add('F6 rest length vs full', f'Z with {10 * b} s vs full rest', test(T('A_rest_base'), T(f'D_rest_base_b{b}')))
    # F7: training-set size, Z vs zero calibration (local GPU)
    for n in ('_n4', '_n8', '_n12', ''):
        add('F7 training size Z vs zero', f'{n[2:] or "17"} training drivers', test(T(f'L_train_base{n}', d=loc), T(f'L_rest_base{n}', d=loc)))
    # F8: labelled head fine-tuning vs no fine-tuning (evaluation blocks)
    for tag, nm in (('A_train_base', 'zero-cal'), ('A_rest_base', 'Z')):
        for k in (1, 3, 6, 18):
            add('F8 labelled FT vs none', f'{nm} model, k={k}', test(E(tag), E(tag, rf'^seed\d+_ft{k}$')))
    # F9: matched modalities (ECG+EEG): fixed-order CL-Drive vs randomised-order COG-BCI, Z and session z vs zero
    cg = pd.read_csv(os.path.join(FEAT, 'feat_cogbci.csv'))
    cgs = lambda an, norm, c, col='acc': cg[(cg.analysis == an) & (cg.norm == norm) & (cg.clf == c)].groupby('fold')[col].mean()  # noqa: E731
    for c in ('lr', 'rf', 'hgb'):
        for n in ('rest', 'session'):
            add('F9 ECG+EEG, order', f'{c.upper()} CL-Drive ECG+EEG {n} vs zero',
                test(feat_series('feat_cldrive_ecgEeg.csv', 'train', c), feat_series('feat_cldrive_ecgEeg.csv', n, c)))
            add('F9 ECG+EEG, order', f'{c.upper()} COG-BCI {n} vs zero', test(cgs('A_level', 'train', c), cgs('A_level', n, c)))
    # F10: drift decodability on COG-BCI (balanced accuracy vs chance 0.5, one-sided)
    for c in ('lr', 'rf', 'hgb'):
        add('F10 COG-BCI drift', f'{c.upper()} rest begin vs end, session-z', test(cgs('B_rest_begin_vs_end', 'session_rests', c, 'bacc'), 0.5, 'greater'))
        add('F10 COG-BCI drift', f'{c.upper()} rest begin vs end, zero-cal', test(cgs('B_rest_begin_vs_end', 'train', c, 'bacc'), 0.5, 'greater'))
        half = cg[cg.analysis.str.startswith('C_half') & (cg.norm == 'session') & (cg.clf == c)].groupby('fold').bacc.mean()
        add('F10 COG-BCI drift', f'{c.upper()} block half within level, session-z', test(half, 0.5, 'greater'))
    out = pd.DataFrame(rows)
    out['p_holm'] = out.groupby('family').p.transform(lambda p: holm(p.values))
    out.to_csv(os.path.join(R, 'exp/results/tables/stats.csv'), index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
    print(out.round({'diff': 1, 'ci_lo': 1, 'ci_hi': 1, 'p': 4, 'p_holm': 4}).to_string(index=False))


if __name__ == '__main__':
    main()
