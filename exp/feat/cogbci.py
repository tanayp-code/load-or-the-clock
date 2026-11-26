#!/usr/bin/env python3
"""COG-BCI n-back (Hinss et al. 2023; task order pseudorandomised per session): does rest anchoring still help when
load level is not confounded with session time, and how decodable is session drift on its own?
Features and classifiers from feat.py. Normalisation unit = one session (subject x session), anchored to that
session's beginning eyes-open rest (r_order 0); folds = leave one PERSON out (all three sessions), 3 validation persons.

A  load: 0/1/2-back from task windows; zero calibration, Z (session-start rest), rest difference, session z-score
B  drift without any task: beginning vs end resting-state windows (EO and EC in both); zero calibration and a
   symmetric per-session z-score over all of the session's rest windows
C  drift on task windows: is an n-back block in the first (positions 1-4) or second half (5-8) of the session?
   Trained and tested within each n-back level separately (so load cannot be the cue), balanced accuracy averaged
usage: cogbci.py [data_built/cogbci_rest_windows.npz] -> exp/results/feat/feat_cogbci.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import featurize, normalise, fit  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


def person_folds(person, n_val=3):
    P = np.unique(person)
    for tp in P:
        others = P[P != tp]
        val = np.random.default_rng(1000 + int(tp)).choice(others, size=n_val, replace=False)
        yield int(tp), np.isin(person, np.setdiff1d(others, val)), np.isin(person, val), person == tp


def run(Fx, y, person, clf, analysis, norm, mask=None):
    rows = []
    mask = np.ones(len(y), bool) if mask is None else mask
    for tp, tr, va, te in person_folds(person):
        tr, va, te = tr & mask, va & mask, te & mask
        if len(np.unique(y[tr])) < 2 or not te.any():
            continue
        m = fit(clf, Fx[tr], y[tr], Fx[va], y[va]); pr = m.predict(Fx[te])
        rows.append(dict(analysis=analysis, norm=norm, clf=clf, fold=tp, n=int(te.sum()), acc=float((pr == y[te]).mean()),
                         f1=f1_score(y[te], pr, average='macro'), bacc=balanced_accuracy_score(y[te], pr),
                         floor=float((y[te] == np.bincount(y[tr]).argmax()).mean())))
    return rows


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'data_built/cogbci_rest_windows.npz')
    d = dict(np.load(path, allow_pickle=False))
    mods = [str(m) for m in d['modality']]; fs = float(d['fs']); t0 = time.time()
    Ft, names = featurize(d['X'], mods, fs); Fr, _ = featurize(d['R'], mods, fs)
    print(f'features task {Ft.shape} rest {Fr.shape} in {time.time() - t0:.0f}s', flush=True)
    unit_t = d['subject'] * 10 + d['session']; unit_r = d['r_subject'] * 10 + d['r_session']
    dn = {'subject': unit_t, 'block': d['block'], 'r_subject': unit_r, 'r_order': d['r_order'], 'r_block': d['r_block']}
    person_t, person_r, y = d['subject'], d['r_subject'], d['y'].astype(int)
    clfs, rows = ('lr', 'rf', 'hgb'), []
    # A: load level
    for norm in ('train', 'rest', 'restdiff', 'session'):
        Fx = normalise(Ft, Fr, dn, norm, 0)
        for c in clfs:
            r = run(Fx, y, person_t, c, 'A_level', norm); rows += r
            print(f'A level   {norm:8s} {c:3s} acc {100 * np.mean([x["acc"] for x in r]):5.1f} floor {100 * np.mean([x["floor"] for x in r]):5.1f}', flush=True)
    # B: beginning vs end rest windows (pure drift, no task)
    yb = d['r_pos'].astype(int)
    floor = 0.1 * np.nanmedian(np.stack([np.nanstd(Fr[unit_r == u], 0) for u in np.unique(unit_r)]), 0) + 1e-9
    Fz = np.zeros_like(Fr)
    for u in np.unique(unit_r):
        m = unit_r == u; mu, sd = np.nanmean(Fr[m], 0), np.nanstd(Fr[m], 0)
        Fz[m] = np.clip((Fr[m] - mu) / np.maximum(np.where(np.isfinite(sd), sd, 1), floor), -10, 10)
    for norm, Fx in (('train', Fr), ('session_rests', Fz)):
        for c in clfs:
            r = run(Fx, yb, person_r, c, 'B_rest_begin_vs_end', norm); rows += r
            print(f'B rest    {norm:13s} {c:3s} bacc {100 * np.mean([x["bacc"] for x in r]):5.1f}', flush=True)
    # C: first vs second half of the session, within each n-back level
    yc = (d['task_pos'] >= 5).astype(int)
    print('C balance: P(second half | level) =', [round(float(yc[y == k].mean()), 2) for k in range(3)])
    for norm in ('train', 'rest', 'session'):
        Fx = normalise(Ft, Fr, dn, norm, 0)
        for c in clfs:
            r = []
            for k in range(3):
                r += run(Fx, yc, person_t, c, f'C_half_level{k}', norm, mask=(y == k))
            rows += r
            print(f'C half    {norm:8s} {c:3s} bacc {100 * np.mean([x["bacc"] for x in r]):5.1f}', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, 'exp/results/feat/feat_cogbci.csv'), index=False)
    # paired tests: A Z/restdiff/session vs zero calibration; B and C balanced accuracy vs 0.5 (one-sided)
    print('\nA: gain over zero calibration (acc, pp)')
    for c in clfs:
        z = df[(df.analysis == 'A_level') & (df.norm == 'train') & (df.clf == c)].set_index('fold').acc
        for n in ('rest', 'restdiff', 'session'):
            x = df[(df.analysis == 'A_level') & (df.norm == n) & (df.clf == c)].set_index('fold').acc.reindex(z.index)
            dd = 100 * (x - z)
            print(f'  {c:3s} {n:8s} {dd.mean():+5.1f}  improved {int((dd > 0).sum())}/{len(dd)}  p={wilcoxon(x, z).pvalue:.4f}')
    print('B/C: balanced accuracy vs chance 50% (person-level means, one-sided Wilcoxon)')
    for an in ('B_rest_begin_vs_end', 'C_half'):
        for n in sorted(df[df.analysis.str.startswith(an)].norm.unique()):
            for c in clfs:
                x = df[df.analysis.str.startswith(an) & (df.norm == n) & (df.clf == c)].groupby('fold').bacc.mean()
                print(f'  {an:20s} {n:13s} {c:3s} {100 * x.mean():5.1f}  above 50%: {int((x > .5).sum())}/{len(x)}  '
                      f'p={wilcoxon(x - .5, alternative="greater").pvalue:.4f}')


if __name__ == '__main__':
    main()
