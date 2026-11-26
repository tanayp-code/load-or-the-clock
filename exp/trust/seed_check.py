#!/usr/bin/env python3
"""Seed variation of the trust check's observed numbers on CL-Drive (2026-11-16 night).

The check in the paper uses one forest seed (random_state 0) and one draw of the three validation drivers per fold
(rng 1000 + id). Here M (pipeline under LOSO), R (rests -> rests), T (rests -> task windows) and the drift share
(T - 1/3) / (M - 1/3) are recomputed for several seeds with the first-rest z-score (Z); seed s > 0 changes the
validation drivers and the model seed. Seed 0 must reproduce Table II. Observed values only (no permutations).
usage: seed_check.py [--seeds 0,1,2,3,4] [--clfs lr,rf] [--jobs 5] -> exp/results/trust/seed_check.csv
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.metrics import balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'feat'))
from feat import make, fit, normalise  # noqa: E402
from run_real import features  # noqa: E402
R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


def vdraw(tp, others, seed, n_val=3):
    g = np.random.default_rng(1000 + int(tp) if seed == 0 else 1_000_000 * seed + 1000 + int(tp))
    return g.choice(others, size=min(n_val, len(others) - 1), replace=False)


def fit_s(clf, Xtr, ytr, Xva, yva, seed):
    if clf == 'lr':
        return fit('lr', Xtr, ytr, Xva, yva)
    m = make(clf); m.set_params(**{m.steps[-1][0] + '__random_state': seed})
    return m.fit(Xtr, ytr)


def job(args):
    clf, seed = args
    d, Ft, Fr, eda = features('cldrive')
    y, subj = d['y'].astype(int), d['subject']
    rs, ro, rb = d['r_subject'], d['r_order'], d['r_block']
    lvl = rb % 10; rnext = np.where(lvl <= 3, 0, np.where(lvl <= 6, 1, 2))
    first = np.zeros(len(rs), bool)
    for s in np.unique(rs):
        first |= (rs == s) & (ro == ro[rs == s].min())
    keep = ~first
    Fx = normalise(Ft, Fr, d, 'rest', eda)
    dd = {'subject': rs[keep], 'block': rb[keep], 'r_subject': rs, 'r_order': ro}
    Frx = normalise(Fr[keep], Fr, dd, 'rest', eda); rn, rsk = rnext[keep], rs[keep]
    M, R, T = {}, {}, {}
    for tp in np.unique(subj):                       # M: the pipeline under LOSO
        others = np.unique(subj[subj != tp]); val = vdraw(tp, others, seed)
        tr = np.isin(subj, np.setdiff1d(others, val)); va = np.isin(subj, val); te = subj == tp
        M[tp] = balanced_accuracy_score(y[te], fit_s(clf, Fx[tr], y[tr], Fx[va], y[va], seed).predict(Fx[te]))
    for tp in np.unique(rsk):                        # R: training drivers' rests -> held-out driver's rests
        others = np.unique(rsk[rsk != tp]); val = vdraw(tp, others, seed)
        tr = np.isin(rsk, np.setdiff1d(others, val)); va = np.isin(rsk, val); te = rsk == tp
        if te.any() and len(np.unique(rn[tr])) > 1:
            R[tp] = balanced_accuracy_score(rn[te], fit_s(clf, Frx[tr], rn[tr], Frx[va], rn[va], seed).predict(Frx[te]))
    for tp in np.unique(subj):                       # T: training drivers' rests -> held-out driver's task windows
        others = np.unique(rsk[rsk != tp]); val = vdraw(tp, others, seed)
        tr = np.isin(rsk, np.setdiff1d(others, val)); va = np.isin(rsk, val); te = subj == tp
        if tr.any() and te.any():
            T[tp] = balanced_accuracy_score(y[te], fit_s(clf, Frx[tr], rn[tr], Frx[va], rn[va], seed).predict(Fx[te]))
    M, R, T = pd.Series(M), pd.Series(R), pd.Series(T); ch = 1 / 3
    return dict(clf=clf, seed=seed, M=M.mean(), R=R.mean(), T=T.mean(), share=(T.mean() - ch) / (M.mean() - ch),
                R_above=int((R > ch).sum()), T_above=int((T > ch).sum()), n=len(M))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', default='0,1,2,3,4'); ap.add_argument('--clfs', default='lr,rf')
    ap.add_argument('--jobs', type=int, default=5)
    a = ap.parse_args()
    jobs = [(c, int(s)) for c in a.clfs.split(',') for s in a.seeds.split(',')]
    with Pool(a.jobs) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R_, 'exp/results/trust/seed_check.csv'), index=False)
    pd.set_option('display.width', 200)
    print(df.round(3).to_string())
    print(df.groupby('clf')[['M', 'R', 'T', 'share']].agg(['mean', 'std', 'min', 'max']).round(3).to_string())


if __name__ == '__main__':
    main()
