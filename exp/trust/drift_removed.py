#!/usr/bin/env python3
"""Drift-removed accuracy (added 2026-11-16): how much accuracy is left after removing every linear direction from
which the REST windows predict the next drive's class?

Per LOSO fold (training drivers only): iterative nullspace projection (INLP; Ravfogel et al. 2020) on the training
drivers' later rests, labelled with the class of the drive that follows. Each round fits a multinomial logistic
regression on the (projected) rests, removes its K weight directions, and stops when the rest classifier is within
2 pp of chance on the validation drivers' rests (or after --rounds). The same projection is applied to the task
windows, the audited pipeline is retrained on the projected task windows of the training drivers and scored on the
held-out driver. The result M_clean is a LOWER bound on load accuracy if drift and load share directions (fixed order:
they may), and drift-free only for drift that is linear in the features.
Simulation check (--synth): studies from synth2.simulate2 with a known drift-free twin (same noise, no drift term):
M_clean is compared with the accuracy of the same pipeline trained and tested on the drift-free twin.
usage: drift_removed.py [--clfs lr,rf] [--norms rest,train] -> exp/results/trust/drift_removed.csv
       drift_removed.py --synth -> exp/results/trust/drift_removed_synth.csv
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'feat'))
from feat import fit  # noqa: E402
from trustcheck import loso  # noqa: E402

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


def inlp(Ftr, ytr, Fva, yva, K, rounds=10, tol=.02):
    """Return an orthonormal basis Q (p x r) of the removed directions (r may be 0)."""
    p = Ftr.shape[1]; Q = np.zeros((p, 0)); ch = 1 / K
    for _ in range(rounds):
        P = np.eye(p) - Q @ Q.T
        m = LogisticRegression(C=0.1, max_iter=2000).fit(Ftr @ P, ytr)
        acc = balanced_accuracy_score(yva, m.predict(Fva @ P)) if len(yva) else 1.0
        if acc < ch + tol:
            break
        W = P @ m.coef_.T                                  # directions in the original space, inside the nullspace
        Q, _ = np.linalg.qr(np.hstack([Q, W]))
        Q = Q[:, :min(Q.shape[1], p)]
    return Q


def clean_loso(F, y, subj, Fr, yr, rsub, clf, K, rounds=10, tcl=None):
    """Per-subject balanced accuracy of the pipeline on drift-projected features, plus the number removed."""
    acc, nrem = {}, {}
    for tp, tr, va, te in loso(subj, 3):
        trs, vas = np.unique(subj[tr]), np.unique(subj[va])
        rtr, rva = np.isin(rsub, trs), np.isin(rsub, vas)
        mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0) + 1e-9
        st = lambda A: np.nan_to_num(np.clip((A - mu) / sd, -10, 10))  # noqa: E731
        Q = inlp(st(Fr[rtr]), yr[rtr], st(Fr[rva]), yr[rva], K, rounds)
        P = np.eye(F.shape[1]) - Q @ Q.T
        Xc = st(F) @ P
        acc[tp] = balanced_accuracy_score(y[te], fit(clf, Xc[tr], y[tr], Xc[va], y[va]).predict(Xc[te]))
        nrem[tp] = Q.shape[1]
        if tcl is not None:   # residual drift: the same classifier trained on the PROJECTED rests, scored on task windows
            Rc = st(Fr) @ P
            tcl[tp] = balanced_accuracy_score(y[te], fit(clf, Rc[rtr], yr[rtr], Rc[rva], yr[rva]).predict(Xc[te]))
    return pd.Series(acc), pd.Series(nrem)


def plain_loso(F, y, subj, clf):
    acc = {}
    for tp, tr, va, te in loso(subj, 3):
        mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0) + 1e-9
        X = np.nan_to_num(np.clip((F - mu) / sd, -10, 10))
        acc[tp] = balanced_accuracy_score(y[te], fit(clf, X[tr], y[tr], X[va], y[va]).predict(X[te]))
    return pd.Series(acc)


def real_job(args):
    norm, clf = args
    from run_real import features, session_z  # noqa: F401
    from feat import normalise
    d, Ft, Fr, eda = features('cldrive')
    y, subj = d['y'].astype(int), d['subject']
    rs, ro, rb = d['r_subject'], d['r_order'], d['r_block']
    lvl = rb % 10; rnext = np.where(lvl <= 3, 0, np.where(lvl <= 6, 1, 2))
    first = np.zeros(len(rs), bool)
    for s in np.unique(rs):
        first |= (rs == s) & (ro == ro[rs == s].min())
    keep = ~first
    Fx = normalise(Ft, Fr, d, norm, eda)
    if norm == 'train':
        Frx = Fr[keep]
    elif norm == 'rest':
        dd = {'subject': rs[keep], 'block': rb[keep], 'r_subject': rs, 'r_order': ro}
        Frx = normalise(Fr[keep], Fr, dd, 'rest', eda)
    else:                                                   # session z: rests scaled with the task-session statistics
        Frx = session_z(Fr[keep], rs[keep], Ft, subj)
    t0 = time.time()
    M = plain_loso(Fx, y, subj, clf)
    tcl = {}
    Mc, nr = clean_loso(Fx, y, subj, Frx, rnext[keep], rs[keep], clf, 3, tcl=tcl)
    return dict(dataset='CL-Drive', norm=norm, clf=clf, M=M.mean(), M_clean=Mc.mean(), T_clean=float(np.mean(list(tcl.values()))),
                removed=nr.mean(),
                n_better=int((Mc > M).sum()), n=len(M), above_chance_clean=int((Mc > 1 / 3).sum()),
                secs=round(time.time() - t0))


def synth_job(cfg):
    from synth2 import simulate2, anchor2
    cfg = dict(cfg); scn = cfg.pop('scn')
    d = simulate2(scn, **cfg)
    Z, Z0, Zr, yr, sr, rb, rk = anchor2(d)
    # drift-free twin: the same windows without the drift term (scale b = 0, same seed -> same noise and offsets)
    dn = simulate2(scn, **{**cfg, 'b': 0.0})
    Zn, _, _, _, _, _, _ = anchor2(dn)
    M = plain_loso(Z, d['y'], d['subject'], 'lr')
    Mc, nr = clean_loso(Z, d['y'], d['subject'], Zr, yr, sr, 'lr', 3)
    Mn = plain_loso(Zn, dn['y'], dn['subject'], 'lr')
    return dict(scn=scn, **cfg, M=M.mean(), M_clean=Mc.mean(), M_nodrift=Mn.mean(), removed=nr.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clfs', default='lr,rf'); ap.add_argument('--norms', default='rest,train')
    ap.add_argument('--synth', action='store_true'); ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    if a.synth:
        cfgs = [dict(scn='base', order=o, a=la, b=b, c=1.0, seed=41_000_000 + 1000 * i + r)
                for i, (o, la, b) in enumerate([(o, la, b) for o in ('fixed', 'random') for la in (0.5, 1.0) for b in (0.0, 0.5, 1.0)])
                for r in range(4)]
        with Pool(a.jobs) as pool:
            rows = pool.map(synth_job, cfgs)
        df = pd.DataFrame(rows); df.to_csv(os.path.join(R_, 'exp/results/trust/drift_removed_synth.csv'), index=False)
        print(df.groupby(['order', 'a', 'b'])[['M', 'M_clean', 'M_nodrift', 'removed']].mean().round(3).to_string())
        return
    jobs = [(n, c) for n in a.norms.split(',') for c in a.clfs.split(',')]
    with Pool(a.jobs) as pool:
        rows = pool.map(real_job, jobs)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(R_, 'exp/results/trust/drift_removed.csv'), index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__" and not os.environ.get("FEATDROP"):
    main()


# ------------------------------------------------------------------------------------------------------------------
# Variant 2 (2026-11-16, after INLP left a transferable rest signal): drop whole FEATURES instead of directions.
# Per fold, features are ranked by how strongly the training drivers' rests separate the upcoming class (ANOVA F on
# the training drivers' rests only). For n = 0, 8, 16, ... of the most drifting features removed, the pipeline is
# retrained on the rest (M_n, test driver) and a classifier trained only on the training drivers' rests is applied to
# the test driver's task windows (T_n). The curve shows whether accuracy survives once the rests no longer carry the
# label (T_n near chance); with a fixed order this is a lower bound on load accuracy, since load can also move the
# drifting features.
STEPS = (0, 8, 16, 24, 32, 48, 64, 80, 96)


def featdrop_loso(F, y, subj, Fr, yr, rsub, clf):
    from sklearn.feature_selection import f_classif
    rows = []
    for tp, tr, va, te in loso(subj, 3):
        trs = np.unique(subj[tr]); rtr = np.isin(rsub, trs)
        Fr_tr = np.nan_to_num(Fr[rtr]); X = np.nan_to_num(F)
        f = np.nan_to_num(f_classif(Fr_tr, yr[rtr])[0], nan=0.0)
        order = np.argsort(-f)
        for n in STEPS:
            cols = order[n:]
            m_acc = balanced_accuracy_score(y[te], fit(clf, X[tr][:, cols], y[tr], X[va][:, cols], y[va]).predict(X[te][:, cols]))
            t_acc = balanced_accuracy_score(y[te], fit(clf, Fr_tr[:, cols], yr[rtr], None, None).predict(X[te][:, cols]))
            rows.append(dict(subject=int(tp), removed=n, M=m_acc, T=t_acc))
    return pd.DataFrame(rows)


def featdrop_job(args):
    norm, clf = args
    from run_real import features
    from feat import normalise
    d, Ft, Fr, eda = features('cldrive')
    y, subj = d['y'].astype(int), d['subject']
    rs, ro, rb = d['r_subject'], d['r_order'], d['r_block']
    lvl = rb % 10; rnext = np.where(lvl <= 3, 0, np.where(lvl <= 6, 1, 2))
    first = np.zeros(len(rs), bool)
    for s in np.unique(rs):
        first |= (rs == s) & (ro == ro[rs == s].min())
    keep = ~first
    Fx = normalise(Ft, Fr, d, norm, eda)
    dd = {'subject': rs[keep], 'block': rb[keep], 'r_subject': rs, 'r_order': ro}
    Frx = Fr[keep] if norm == 'train' else normalise(Fr[keep], Fr, dd, 'rest', eda)
    t0 = time.time()
    r = featdrop_loso(Fx, y, subj, Frx, rnext[keep], rs[keep], clf)
    r['norm'], r['clf'], r['secs'] = norm, clf, round(time.time() - t0)
    return r


if __name__ == '__main__' and os.environ.get('FEATDROP'):
    jobs = [(n, c) for n in os.environ.get('FD_NORMS', 'rest,train').split(',') for c in os.environ.get('FD_CLFS', 'lr,rf').split(',')]
    with Pool(int(os.environ.get('FD_JOBS', 2))) as pool:
        rows = pool.map(featdrop_job, jobs)
    df = pd.concat(rows, ignore_index=True); df.to_csv(os.path.join(R_, 'exp/results/trust/drift_featdrop.csv'), index=False)
    print((df.groupby(['norm', 'clf', 'removed'])[['M', 'T']].mean() * 100).round(1).unstack(['norm', 'clf']).to_string())
