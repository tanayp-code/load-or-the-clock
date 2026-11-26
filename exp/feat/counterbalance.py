#!/usr/bin/env python3
"""Virtual counterbalancing on real data (2026-11-16; options for the robustness runs added the same night).

The rests record what the clock does to each driver's signals. For every training window we add copies whose drift is
swapped for the drift at another time of the same session, x' = x - delta(t) + delta(t'), label unchanged, so that in
the training set the clock no longer predicts the label (as if the levels had been driven in a random order).
delta(t) comes from the rests in the pipeline's own feature space:
  CL-Drive  the rest just before each level (the anchor rest is 0 after the first-rest z-score); levels without a rest
            take 0; --smooth quad (default) fits a quadratic in the level through 0 at the anchor, raw keeps the means
  COG-BCI   rests exist only at the start and end of a session: linear interpolation between them by the task's
            position in the session (start = 0, end = 9; the n-back files sit at positions 1-8); --cog_full lets the
            training copies take any position 0-9 (default: the task positions 1-8)
Arms (--arms): plain (no copies), cb (counterbalanced copies), placebo (copies that get the drift of the SAME time from
another training session: as much change per window, but the clock still predicts the label).
Evaluation per held-out subject (LR, RF, HGB; LOSO, 3 validation subjects), nothing is changed at test time:
  M        balanced accuracy on its real windows
  M_swap   balanced accuracy when its windows get the drift of a random other task time of its own session (5 draws):
           a model that reads the clock loses accuracy, a clock-blind one does not
  M_flat   balanced accuracy when every window gets the drift of the session start (delta = 0): the clock removed
  R_model  the trained model applied to its rests, scored against the class of the adjacent block
--seed s: s = 0 reproduces the first run (validation drivers and swap draws from rng 1000 + id, forest/boosting
random_state 0); s > 0 changes the validation drivers, the swap draws and the model seed.
usage: counterbalance.py --data cldrive|cogbci [--labels true|planted] [--arms plain,cb] [--clfs lr,rf] [--copies 3]
                         [--seed 0] [--smooth quad|raw] [--keep_orig] [--cog_full] [--tag _x] [--jobs 6]
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.metrics import balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'trust'))
from feat import fit, make  # noqa: E402
R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
_D = {}


def load(data, labels, smooth='quad', cog_full=False, norm='rest'):
    from run_real import features, session_z
    from feat import normalise
    if data == 'cldrive':
        d, Ft, Fr, eda = features('cldrive')
        y, subj, level = d['y'].astype(int), d['subject'], d['level']
        rs, ro, rb = d['r_subject'], d['r_order'], d['r_block']
        first = np.zeros(len(rs), bool)
        for s in np.unique(rs):
            first |= (rs == s) & (ro == ro[rs == s].min())
        keep = ~first
        X = normalise(Ft, Fr, d, norm, eda)     # norm 'scenario' (per-block rest anchoring): only M is meaningful
        dd = {'subject': rs[keep], 'block': rb[keep], 'r_subject': rs, 'r_order': ro}
        R = normalise(Fr[keep], Fr, dd, 'rest', eda)
        rlev = rb[keep] % 10; rsub = rs[keep]
        delta = {}
        for s in np.unique(subj):
            # index = level; the anchor rest is 0 after the first-rest z-score. Rest means are smoothed with a quadratic
            # in the level through 0 at the anchor (10-window means are noisy); levels before the anchor take 0.
            anc = int(np.min(d['r_block'][rs == s] % 10)); have, vals = [anc], [np.zeros(X.shape[1])]
            for k in range(anc + 1, 10):
                m = (rsub == s) & (rlev == k)
                if m.any():
                    have.append(k); vals.append(np.nan_to_num(np.nanmean(R[m], 0)))
            jj = np.array(have, float) - anc; V = np.array(vals)
            coef = (np.linalg.lstsq(np.c_[jj, jj ** 2], V, rcond=None)[0]
                    if smooth == 'quad' and len(have) >= 4 else None)
            D = np.zeros((10, X.shape[1]))
            for k in range(anc, 10):
                if coef is not None:
                    D[k] = np.r_[k - anc, (k - anc) ** 2] @ coef
                elif k in have:
                    D[k] = V[have.index(k)]
                elif smooth == 'raw':                   # raw means: a level without its own rest keeps the last one
                    D[k] = D[k - 1]
            delta[s] = D
        avail = {s: np.array(sorted(set(level[subj == s]))) for s in np.unique(subj)}
        return dict(X=X, y=y, subj=subj, t=level.astype(int), delta=delta, avail=avail, avail_train=avail, R=R,
                    r_subj=rsub, r_next=np.where(rlev <= 3, 0, np.where(rlev <= 6, 1, 2)))
    d, Ft, Fr, eda = features('cogbci')
    y, person, ses, tpos = d['y'].astype(int), d['subject'], d['session'], d['task_pos']
    unit = person * 10 + ses
    rank = np.zeros(len(y), int)
    for u in np.unique(unit):
        m = unit == u
        lv = sorted(np.unique(y[m]), key=lambda k: tpos[m & (y == k)][0])
        for r, k in enumerate(lv):
            rank[m & (y == k)] = r
    yl = rank if labels == 'planted' else y
    rp, rses, rpos = d['r_subject'], d['r_session'], d['r_pos']
    runit = rp * 10 + rses
    X, R = session_z(Ft, unit, Ft, unit), session_z(Fr, runit, Ft, unit)
    delta = {}
    for u in np.unique(unit):
        a = np.nan_to_num(np.nanmean(R[(runit == u) & (rpos == 0)], 0)); b = np.nan_to_num(np.nanmean(R[(runit == u) & (rpos == 1)], 0))
        delta[u] = np.stack([a + (b - a) * t / 9 for t in range(10)])  # t = position in the session (0 start, 9 end)
    avail = {u: np.arange(1, 9) for u in np.unique(unit)}
    avail_train = {u: np.arange(0, 10) for u in np.unique(unit)} if cog_full else avail
    lab_first = {u: yl[(unit == u) & (rank == 0)][0] for u in np.unique(unit)}
    lab_last = {u: yl[(unit == u) & (rank == rank[unit == u].max())][0] for u in np.unique(unit)}
    radj = np.array([lab_first[u] if p == 0 else lab_last[u] for u, p in zip(runit, rpos)], dtype=int)
    return dict(X=X, y=yl, subj=person, unit=unit, t=tpos.astype(int), delta=delta, avail=avail,
                avail_train=avail_train, R=R, r_subj=rp, r_next=radj)


def shifted(D, idx, rng=None, to=None, train=False, placebo_pool=None):
    """Windows idx with their drift swapped for that of a random time of their session (or of time `to`). train: draw
    from the training times (avail_train). placebo_pool: instead take the drift of the SAME time from another session
    of the pool (training sessions only)."""
    X = D['X'][idx].copy(); key = D.get('unit', D['subj'])[idx]; t = D['t'][idx]
    av = D['avail_train'] if train else D['avail']
    for u in np.unique(key):
        m = np.where(key == u)[0]; dl = D['delta'][u]
        if placebo_pool is not None:
            donors = rng.choice(placebo_pool[placebo_pool != u], len(m))
            X[m] = X[m] - dl[t[m]] + np.stack([D['delta'][v][tt] for v, tt in zip(donors, t[m])])
            continue
        t2 = np.full(len(m), to) if to is not None else rng.choice(av[u], len(m))
        X[m] = X[m] - dl[t[m]] + dl[t2]
    return X


def fit_s(clf, Xtr, ytr, Xva, yva, seed):
    if clf == 'lr':                       # deterministic; C chosen on the validation subjects
        return fit('lr', Xtr, ytr, Xva, yva)
    m = make(clf); m.set_params(**{m.steps[-1][0] + '__random_state': seed})
    return m.fit(Xtr, ytr)


def job(args):
    data, labels, clf, arm, tp, o = args
    key = (data, labels, o['smooth'], o['cog_full'], o['norm'])
    if key not in _D:
        _D[key] = load(data, labels, o['smooth'], o['cog_full'], o['norm'])
    D = _D[key]; seed = o['seed']
    base = 1000 + tp if seed == 0 else 1_000_000 * seed + 1000 + tp
    rng = np.random.default_rng(base)
    subj, y = D['subj'], D['y']
    S = np.unique(subj); others = S[S != tp]
    va_s = np.random.default_rng(base).choice(others, size=3, replace=False)
    va = np.isin(subj, va_s); tr = np.isin(subj, others) & ~va; te = subj == tp
    ti = np.where(tr)[0]
    Xtr, ytr = D['X'][ti], y[ti]
    if arm != 'plain':     # swapped copies only (plus the originals with --keep_orig)
        pool = np.unique(D.get('unit', subj)[ti]) if arm == 'placebo' else None
        cps = [shifted(D, ti, rng, train=True, placebo_pool=pool) for _ in range(o['copies'])]
        Xtr = np.concatenate(([D['X'][ti]] if o['keep_orig'] else []) + cps)
        ytr = np.concatenate([y[ti]] * (len(cps) + int(o['keep_orig'])))
    m = fit_s(clf, Xtr, ytr, D['X'][va], y[va], seed)
    ii = np.where(te)[0]
    out = dict(data=data, labels=labels, clf=clf, arm=arm, aug=arm != 'plain', subject=int(tp), seed=seed,
               copies=o['copies'], smooth=o['smooth'], keep_orig=o['keep_orig'], cog_full=o['cog_full'], norm=o['norm'],
               M=balanced_accuracy_score(y[ii], m.predict(D['X'][ii])),
               M_swap=float(np.mean([balanced_accuracy_score(y[ii], m.predict(shifted(D, ii, rng))) for _ in range(5)])),
               M_flat=balanced_accuracy_score(y[ii], m.predict(shifted(D, ii, to=0))))
    rte = D['r_subj'] == tp
    out['R_model'] = balanced_accuracy_score(D['r_next'][rte], m.predict(D['R'][rte])) if rte.any() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='cldrive'); ap.add_argument('--labels', default='true')
    ap.add_argument('--clfs', default='lr,rf'); ap.add_argument('--arms', default='plain,cb')
    ap.add_argument('--copies', type=int, default=3); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smooth', default='quad', choices=['quad', 'raw']); ap.add_argument('--keep_orig', action='store_true')
    ap.add_argument('--cog_full', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--norm', default='rest', help="CL-Drive features: rest (Z, default) or scenario (per-block rest anchoring)")
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args(); t0 = time.time()
    o = dict(seed=a.seed, copies=a.copies, smooth=a.smooth, keep_orig=a.keep_orig, cog_full=a.cog_full, norm=a.norm)
    D = load(a.data, a.labels, a.smooth, a.cog_full, a.norm)
    jobs = [(a.data, a.labels, c, arm, int(tp), o) for c in a.clfs.split(',') for arm in a.arms.split(',')
            for tp in np.unique(D['subj'])]
    with Pool(a.jobs) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R_, f'exp/results/feat/counterbalance_{a.data}_{a.labels}{a.tag}.csv'), index=False)
    pd.set_option('display.width', 200)
    print(f'{a.data} {a.labels} {a.tag} {o}: {time.time() - t0:.0f}s')
    print((df.groupby(['clf', 'arm'])[['M', 'M_swap', 'M_flat', 'R_model']].mean() * 100).round(1).to_string())


if __name__ == '__main__':
    main()
