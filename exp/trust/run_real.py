#!/usr/bin/env python3
"""Trust check on real data.

CL-Drive: nine scenarios driven in a fixed ascending order, a rest before every scenario. Audited pipelines: zero
calibration ('train'), first-rest z-score (Z, 'rest') and session z-score ('session', transductive), each with LR,
RF and HGB on the 116 features; LOSO with 3 validation drivers. Rests used by R and T: every rest except the anchor
(first) rest, normalised exactly like the task windows of the audited pipeline.

COG-BCI: task order pseudorandomised per session; rests only at session start and end. LOSO by person (all three
sessions), normalisation unit = session. True labels (0/1/2-back) and PLANTED time labels (the rank of each n-back
level's position in its session: 0 earliest ... 2 latest), which a working check must flag.
Rest labels (--cog_probe):
  adjacent  (default, the definition of R/T) each rest is labelled with the class of the adjacent n-back level: start
            rests -> the session's first level, end rests -> its last level (there are no rests between blocks).
            R, T and the drift share are three-class and refer to the three-class result M3.
  startend  (first run, 2026-11-09) start rests -> 0, end rests -> 1, binary task probe earliest vs latest level
            (planted) or 0- vs 2-back (true). For the true labels this assumes 0-back comes first, which the
            randomised order does not give, so R there only shows that start and end rests differ.

usage: run_real.py [--perm 30] [--jobs 3] [--only cldrive,cogbci] -> exp/results/trust/real.csv + real_report.txt
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'feat'))
from feat import featurize, normalise  # noqa: E402
from trustcheck import (design, shuffle_test, method_loso, rest_drift_perm, above_chance, drift_share,  # noqa: E402
                        verdict)

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
_CACHE = {}


def features(name, mods=None):
    key = (name, mods)
    if key not in _CACHE:
        path = {'cldrive': 'data_built/cldrive_common.npz',
                'cogbci': os.environ.get('COG_NPZ', 'data_built/cogbci_rest_windows.npz')}[name]   # COG_NPZ: 29-subject build
        d = dict(np.load(os.path.join(R_, path), allow_pickle=False))
        if mods:
            keep = [i for i, m in enumerate(d['modality']) if str(m) in mods.split(',')]
            d['X'], d['R'], d['modality'] = d['X'][:, keep], d['R'][:, keep], d['modality'][keep]
        ms = [str(m) for m in d['modality']]; fs = float(d['fs'])
        Ft, names = featurize(d['X'], ms, fs); Fr, _ = featurize(d['R'], ms, fs)
        eda = next((names.index(f'mean_{c}') for c, m in enumerate(ms) if m == 'eda'), names.index('mean_0'))
        d.pop('X'); d.pop('R')
        _CACHE[key] = (d, Ft, Fr, eda)
    return _CACHE[key]


def session_z(F, unit_F, Fref, unit_ref):
    """Transductive session z-score: statistics of each unit's task windows (Fref), applied to F."""
    out = np.zeros_like(F)
    for u in np.unique(unit_F):
        mu, sd = np.nanmean(Fref[unit_ref == u], 0), np.nanstd(Fref[unit_ref == u], 0)
        mu = np.where(np.isfinite(mu), mu, 0); sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1)
        out[unit_F == u] = (F[unit_F == u] - mu) / sd
    return np.clip(out, -10, 10)


def cldrive_job(args):
    mods, norm, clf, n_perm = args[:4]
    part = args[4] if len(args) > 4 else 'all'      # which windows of each later rest feed R and T (2026-11-16)
    d, Ft, Fr, eda = features('cldrive', mods)
    y, subj, block, level = d['y'].astype(int), d['subject'], d['block'], d['level']
    rs, ro, rb = d['r_subject'], d['r_order'], d['r_block']
    lvl = rb % 10; rnext = np.where(lvl <= 3, 0, np.where(lvl <= 6, 1, 2))
    first = np.zeros(len(rs), bool)
    for s in np.unique(rs):
        first |= (rs == s) & (ro == ro[rs == s].min())
    keep = ~first
    if part != 'all':     # early: the first 50 s of each rest (r_t 10-50 s); late: its last part (r_t >= 60 s)
        keep &= (d['r_t'] <= 50) if part == 'early' else (d['r_t'] >= 60)
    Fx = normalise(Ft, Fr, d, norm, eda)
    if norm == 'train':
        Frx = Fr[keep]
    elif norm == 'rest':
        dd = {'subject': rs[keep], 'block': rb[keep], 'r_subject': rs, 'r_order': ro}
        Frx = normalise(Fr[keep], Fr, dd, 'rest', eda)
    else:
        Frx = session_z(Fr[keep], rs[keep], Ft, subj)
    t0 = time.time(); ch = 1 / 3
    M = method_loso(Fx, y, subj, clf)
    R, T, Rs, Ts = rest_drift_perm(Frx, rnext[keep], rs[keep], rb[keep], Fx, y, subj, clf, n_perm=n_perm)
    sh, ci = drift_share(M, Ts, ch)
    Mi = above_chance(M, ch); Mi['chance'] = ch
    D = design(y, subj, block, level, n_perm=1000)
    level_, notes = verdict(dict(D=D, M=Mi, R=R, T=T, share=sh, share_ci=ci))
    return dict(dataset='CL-Drive', mods=mods or 'all', labels='objective', rest_part=part, norm=norm, clf=clf, n=len(M),
                M=Mi['bacc'], R=R['bacc'], R_null=R['null_mean'], R_p=R['p'], T=T['bacc'], T_null=T['null_mean'],
                T_p=T['p'], share=sh, ci_lo=ci[0], ci_hi=ci[1], V=D['V'], V_p=D['p'], verdict=level_,
                notes=' | '.join(notes), secs=round(time.time() - t0))


def cogbci_job(args):
    labels, norm, clf, n_perm, probe = args
    d, Ft, Fr, eda = features('cogbci')
    y, person, ses, tpos, block = d['y'].astype(int), d['subject'], d['session'], d['task_pos'], d['block']
    unit = person * 10 + ses; chunk = unit * 10 + y            # the three contiguous blocks of one level
    rp, rses, rpos, rord = d['r_subject'], d['r_session'], d['r_pos'], d['r_order']
    runit = rp * 10 + rses; rblock = runit * 10 + rord           # one rest file = one rest block
    # planted labels: rank of the level's task position within its session
    rank = np.zeros(len(y), int)
    for u in np.unique(unit):
        m = unit == u
        lv = sorted(np.unique(y[m]), key=lambda k: tpos[m & (y == k)][0])
        for r, k in enumerate(lv):
            rank[m & (y == k)] = r
    yl = rank if labels == 'planted' else y
    if norm == 'train':
        Fx, Frx = Ft, Fr
    else:
        Fx, Frx = session_z(Ft, unit, Ft, unit), session_z(Fr, runit, Ft, unit)
    t0 = time.time()
    D = design(yl, unit, chunk, tpos, n_perm=1000)
    M3 = method_loso(Fx, yl, person, clf)                         # three-class result the paper would report
    M3i = above_chance(M3, 1 / 3)
    if probe == 'startend':
        # first run: binary probes, start vs end rests -> earliest vs latest level (planted) or 0- vs 2-back (true)
        mk = (yl != 1); yb = (yl[mk] == 2).astype(int)
        M = method_loso(Fx[mk], yb, person[mk], clf)
        R, T, Rs, Ts = rest_drift_perm(Frx, rpos.astype(int), rp, rblock, Fx[mk], yb, person[mk], clf, n_perm=n_perm,
                                       r_unit=runit)
        sh, ci = drift_share(M, Ts, 0.5)
        Mi = above_chance(M, 0.5); Mi['chance'] = 0.5
    else:
        # definition: each rest carries the class of the adjacent n-back level (start -> first, end -> last level)
        lab_first = {u: yl[(unit == u) & (rank == 0)][0] for u in np.unique(unit)}
        lab_last = {u: yl[(unit == u) & (rank == rank[unit == u].max())][0] for u in np.unique(unit)}
        radj = np.array([lab_first[u] if p == 0 else lab_last[u] for u, p in zip(runit, rpos)], dtype=int)
        R, T, Rs, Ts = rest_drift_perm(Frx, radj, rp, rblock, Fx, yl, person, clf, n_perm=n_perm, r_unit=runit)
        sh, ci = drift_share(M3, Ts, 1 / 3)
        Mi = dict(M3i); Mi['chance'] = 1 / 3
    level_, notes = verdict(dict(D=D, M=Mi, R=R, T=T, share=sh, share_ci=ci))
    return dict(dataset='COG-BCI', mods='ecg,eeg', labels=labels, probe=probe, norm=norm, clf=clf, n=Mi['n'], M3=M3i['bacc'],
                M3_p=M3i['p'], M=Mi['bacc'], R=R['bacc'], R_null=R['null_mean'], R_p=R['p'], T=T['bacc'],
                T_null=T['null_mean'], T_p=T['p'], share=sh, ci_lo=ci[0], ci_hi=ci[1], V=D['V'], V_p=D['p'],
                verdict=level_, notes=' | '.join(notes), secs=round(time.time() - t0))


def shuffle_jobs(args):
    name, protocol, clf = args
    if name == 'cldrive':
        d, Ft, Fr, eda = features('cldrive')
        y, subj, block = d['y'].astype(int), d['subject'], d['block']
        r = shuffle_test(Ft, y, subj, subj, block, protocol, clf, n_shuffles=3)
    else:
        d, Ft, Fr, eda = features('cogbci')
        y, person, unit = d['y'].astype(int), d['subject'], d['subject'] * 10 + d['session']
        r = shuffle_test(Ft, y, person, unit, unit * 10 + y, protocol, clf, n_shuffles=3)
    return dict(dataset=name, **r, clf=clf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perm', type=int, default=30); ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--only', default='cldrive,cogbci,shuffle'); ap.add_argument('--clfs', default='lr,rf,hgb')
    ap.add_argument('--cog_probe', choices=['adjacent', 'startend'], default='adjacent')
    ap.add_argument('--main_only', action='store_true', help='CL-Drive: skip the modality subsets')
    ap.add_argument('--norms', default='train,rest,session', help='CL-Drive pipelines to audit')
    ap.add_argument('--rest_part', default='all', help='CL-Drive: comma list of all, early, late (rest windows for R/T)')
    ap.add_argument('--cog_labels', default='true,planted', help='COG-BCI: true and/or planted (time) labels')
    ap.add_argument('--out', default=os.path.join(R_, 'exp/results/trust/real.csv'))
    a = ap.parse_args(); clfs = a.clfs.split(','); jobs = []
    if 'cldrive' in a.only:
        jobs += [('cl', (None, n, c, a.perm, part)) for part in a.rest_part.split(',') for n in a.norms.split(',')
                 for c in clfs]
        if not a.main_only:
            jobs += [('cl', (m, 'rest', 'rf', a.perm)) for m in ('ecg,eda,eeg', 'ecg,eda', 'ecg,eeg')]
    if 'cogbci' in a.only:
        jobs += [('cog', (lab, n, c, a.perm, a.cog_probe)) for lab in a.cog_labels.split(',') for n in ('train', 'session')
                 for c in clfs if c != 'hgb']
    if 'shuffle' in a.only:
        jobs += [('sh', (nm, p, 'rf')) for nm in ('cldrive', 'cogbci') for p in ('window', 'block', 'loso')]
    fn = {'cl': cldrive_job, 'cog': cogbci_job, 'sh': shuffle_jobs}
    t0 = time.time(); rows, srows = [], []
    with Pool(a.jobs) as pool:
        res = [pool.apply_async(fn[k], (v,)) for k, v in jobs]
        for (k, v), r in zip(jobs, res):
            x = r.get()
            (srows if k == 'sh' else rows).append(x)
            print(f'{time.time() - t0:5.0f}s', json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                            for kk, vv in x.items() if kk != 'notes'}), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(a.out, index=False)
    if srows:
        pd.DataFrame(srows).to_csv(a.out.replace('.csv', '_shuffle.csv'), index=False)


if __name__ == '__main__':
    main()
