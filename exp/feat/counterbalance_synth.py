#!/usr/bin/env python3
"""Virtual counterbalancing on simulated studies with a KNOWN answer (2026-11-16; placebo arm and the scenarios of the
check's stress test added the same night).

Idea: the rests record what the clock does to the signals. The rest before block j of a subject gives its drift there,
delta_j (the first rest is the anchor, delta_0 = 0 after the first-rest z-score). Each training window of block j is
copied with its drift swapped for that of another time j': x' = x - delta_j + delta_j' (label unchanged). In the
augmented training set the clock no longer predicts the label, as if the study had been counterbalanced, so a model
cannot profit from drift. Works for any model (here LR and RF).
Placebo arm: copies whose drift is swapped for another training subject's drift at the SAME time: as much change per
window, but the clock still predicts the label. If the placebo also removed the clock, the effect would be noise, not
counterbalancing.
Ground truth as in the trust-check validation: the trained model scored on the held-out subject's load-free twin;
true drift share = (M0 - 1/3) / (M - 1/3).
Scenarios (exp/trust/synth2.py): base (c = rest drift / task drift), rot (rests drift 60 degrees away), sat, accel,
walk (random walk), carry (rests carry over the previous block's load), heavy (t noise), small (10 subjects).
usage: counterbalance_synth.py [--groups base:1,base:0.5,rot:1] [--reps 2] [--copies 3] [--seed0 71000000]
                               [--arms plain,cb] [--las 0,0.5,1] [--bs 0,0.5,1] [--out counterbalance_synth.csv]
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.metrics import balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'trust'))
from feat import fit  # noqa: E402
from trustcheck import loso  # noqa: E402
from synth2 import simulate2, anchor2  # noqa: E402


def drift_table(Zr, sr, rj, subjects, nb, smooth=True):
    """delta[s][j]: mean z-scored rest before block j (j = 1..nb-1); delta[s][0] = 0 (the anchor rest). smooth: a
    quadratic in j fitted per feature through the rest means (and 0 at j = 0), which averages out the noise of
    10-window means when the drift is smooth in time."""
    out = {}
    for s in subjects:
        D = np.zeros((nb, Zr.shape[1])); have = [0]
        for j in range(1, nb):
            m = (sr == s) & (rj == j)
            if m.any():
                D[j] = Zr[m].mean(0); have.append(j)
            else:
                D[j] = D[j - 1]
        if smooth and len(have) >= 4:
            jj = np.array(have, float); A = np.c_[jj, jj ** 2]          # no intercept: passes through 0 at the anchor
            coef = np.linalg.lstsq(A, D[have], rcond=None)[0]
            D = np.c_[np.arange(nb), np.arange(nb) ** 2] @ coef
        out[s] = D
    return out


def augment(X, y, subj, pos, delta, copies, rng, keep_orig=False, placebo=False):
    Xs, ys = ([X], [y]) if keep_orig else ([], [])
    S = np.unique(subj)
    for _ in range(copies):
        X2 = X.copy()
        for s in S:
            m = np.where(subj == s)[0]; D = delta[s]
            if placebo:      # the drift of the same time from another training subject
                donors = rng.choice(S[S != s], len(m))
                X2[m] = X[m] - D[pos[m]] + np.stack([delta[v][j] for v, j in zip(donors, pos[m])])
            else:
                j2 = rng.integers(0, len(D), len(m))
                X2[m] = X[m] - D[pos[m]] + D[j2]
        Xs.append(X2); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def study(args):
    cfg, copies, arms = args
    cfg = dict(cfg); scn = cfg.pop('scn'); n_sub = 10 if scn == 'small' else 20
    d = simulate2(scn, n_sub=n_sub, **cfg)
    Z, Z0, Zr, yr, sr, rb, rk = anchor2(d)
    rj = rb % 100; nb = int(d['pos'].max()) + 1
    delta = drift_table(Zr, sr, rj, np.unique(d['subject']), nb)
    rng = np.random.default_rng(cfg['seed'])
    out = []
    for clf in ('lr', 'rf'):
        for arm in arms:
            M, M0 = [], []
            for tp, tr, va, te in loso(d['subject'], 3):
                Xtr, ytr = Z[tr], d['y'][tr]
                if arm != 'plain':
                    Xtr, ytr = augment(Z[tr], d['y'][tr], d['subject'][tr], d['pos'][tr], delta, copies, rng,
                                       placebo=arm == 'placebo')
                m = fit(clf, Xtr, ytr, Z[va], d['y'][va])
                M.append(balanced_accuracy_score(d['y'][te], m.predict(Z[te])))
                M0.append(balanced_accuracy_score(d['y'][te], m.predict(Z0[te])))
            M, M0 = float(np.mean(M)), float(np.mean(M0))
            out.append(dict(scn=scn, n_sub=n_sub, **cfg, clf=clf, arm=arm, aug=arm != 'plain', M=M, M0=M0,
                            share_true=(M0 - 1 / 3) / (M - 1 / 3) if M - 1 / 3 >= .02 else np.nan))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=2); ap.add_argument('--copies', type=int, default=3)
    ap.add_argument('--groups', default='base:1,base:0.5,rot:1'); ap.add_argument('--arms', default='plain,cb')
    ap.add_argument('--las', default='0,0.5,1'); ap.add_argument('--bs', default='0,0.5,1')
    ap.add_argument('--nodrift_groups', default='all', help="groups that also get b = 0 studies ('all' or a list)")
    ap.add_argument('--seed0', type=int, default=71_000_000); ap.add_argument('--jobs', type=int, default=11)
    ap.add_argument('--out', default='counterbalance_synth.csv')
    a = ap.parse_args(); cfgs = []
    las = [float(v) for v in a.las.split(',')]; bs = [float(v) for v in a.bs.split(',')]
    for g in a.groups.split(','):
        scn, c = g.split(':'); c = float(c)
        for la in las:
            for b in bs + ([0.0] if 0.0 not in bs and (a.nodrift_groups == 'all' or g in a.nodrift_groups.split(';')) else []):
                if la == 0 and b == 0:
                    continue
                cfgs += [dict(scn=scn, order='fixed', a=la, b=b, c=c, seed=a.seed0 + 100_000 * len(cfgs) + r) for r in range(a.reps)]
    arms = a.arms.split(',')
    with Pool(a.jobs) as pool:
        rows = [r for rr in pool.map(study, [(c, a.copies, arms) for c in cfgs], chunksize=1) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'exp/results/feat', a.out), index=False)
    pd.set_option('display.width', 200)
    g = df[df.b > 0].groupby(['scn', 'c', 'clf', 'arm'])[['M', 'M0', 'share_true']].mean().round(3)
    print(f'{len(cfgs)} studies; with drift (b > 0):'); print(g.to_string())
    if (df.b == 0).any():
        print('\nno drift (b = 0), accuracy kept?'); print(df[df.b == 0].groupby(['scn', 'c', 'clf', 'arm'])[['M']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
