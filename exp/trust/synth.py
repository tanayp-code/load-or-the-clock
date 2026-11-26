#!/usr/bin/env python3
"""Validation of the trust check on synthetic sessions with a KNOWN amount of drift.

Each subject: K classes x bpc blocks of W task windows, each block preceded by R rest windows (no task).
features = subject offset + a * gain_s * load(class) + b * drift(time) + noise; rests = offset + c * b * drift(time)
+ noise. order 'fixed' (classes in ascending order, like CL-Drive) or 'random' (permuted per subject, like COG-BCI).
The audited pipeline is first-rest z-scoring (Z) + a classifier, LOSO with 3 validation subjects.

Ground truth: the same data with the load term removed from the TEST subject only (identical noise and drift):
true drift share = (bacc on load-free test data - chance) / (bacc on real test data - chance), i.e. the part of
the trained model's above-chance accuracy that survives without any load signal. The tool's estimate (T, from the
rests) is compared with it; c < 1 makes the rests drift less than the task windows (tool should then underestimate).

usage: synth.py [--reps 6] [--null_reps 20] [--clf lr] [--jobs 10] -> exp/results/trust/synth.csv + summary
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trustcheck import design, method_loso, rest_drift_perm, above_chance, drift_share, verdict  # noqa: E402

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
N_PERM = int(os.environ.get('TRUST_NPERM', 50))


def unit(v):
    return v / np.linalg.norm(v)


def simulate(n_sub=20, K=3, bpc=3, W=18, R=10, p=24, a=1.0, b=1.0, c=1.0, order='fixed', seed=0,
             sub_sd=2.0, gain_sd=0.3, noise=1.0, drift_scale=3.0, block_sd=0.0):
    """block_sd > 0 adds a random offset per task block (block-specific signature, as in real recordings); the
    validation grid uses block_sd = 0, the shuffle test in test_trustcheck.py uses block_sd > 0."""
    rng = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed + 99991)                      # separate stream: block_sd = 0 changes nothing
    w_load, w_drift = unit(rng.normal(size=p)), unit(rng.normal(size=p))
    T = K * bpc * (R + W)
    X, X0, y, subj, block, pos, Xr, yr, sr, rj = [], [], [], [], [], [], [], [], [], []
    # rest windows before block j of subject s belong to rest block s * 100 + j
    for s in range(n_sub):
        off = rng.normal(0, sub_sd, p); g = max(0.2, 1 + gain_sd * rng.normal())
        dd = unit(w_drift + 0.5 * unit(rng.normal(size=p)))          # subject-specific drift direction
        labs = np.repeat(np.arange(K), bpc)
        if order == 'random':
            labs = rng.permutation(labs)
        t = 0
        for j, lab in enumerate(labs):
            boff = block_sd * rng_b.normal(size=p)
            for _ in range(R):
                Xr.append(off + c * b * drift_scale * t / T * dd + noise * rng.normal(size=p))
                yr.append(lab); sr.append(s); rj.append(j); t += 1
            for _ in range(W):
                base = off + boff + b * drift_scale * t / T * dd + noise * rng.normal(size=p)
                X0.append(base); X.append(base + a * g * (lab - (K - 1) / 2) * w_load)
                y.append(lab); subj.append(s); block.append(s * 100 + j); pos.append(j); t += 1
    A = lambda v: np.asarray(v)  # noqa: E731
    return dict(X=A(X), X0=A(X0), y=A(y), subject=A(subj), block=A(block), pos=A(pos), Xr=A(Xr), yr=A(yr),
                r_subject=A(sr), r_j=A(rj))


def anchor(d):
    """Z: z-score each subject with its first rest (rest before block 0); later rests feed R and T."""
    first = d['r_j'] == 0
    sds = np.stack([d['Xr'][first & (d['r_subject'] == s)].std(0) for s in np.unique(d['subject'])])
    floor = 0.1 * np.median(sds, 0) + 1e-9
    Z, Z0, Zr = np.empty_like(d['X']), np.empty_like(d['X0']), np.empty_like(d['Xr'])
    for s in np.unique(d['subject']):
        f = first & (d['r_subject'] == s); mu, sd = d['Xr'][f].mean(0), np.maximum(d['Xr'][f].std(0), floor)
        m, mr = d['subject'] == s, d['r_subject'] == s
        Z[m], Z0[m], Zr[mr] = (d['X'][m] - mu) / sd, (d['X0'][m] - mu) / sd, (d['Xr'][mr] - mu) / sd
    keep = ~first
    return Z, Z0, Zr[keep], d['yr'][keep], d['r_subject'][keep], (d['r_subject'] * 100 + d['r_j'])[keep]


def one(args):
    cfg, clf = args
    d = simulate(**cfg); ch = 1 / 3
    Z, Z0, Zr, yr, sr, rb = anchor(d)
    D = design(d['y'], d['subject'], d['block'], d['pos'], n_perm=300, seed=cfg['seed'])
    M, M0 = method_loso(Z, d['y'], d['subject'], clf, F_eval=Z0)
    Ri, Ti, Rs, T = rest_drift_perm(Zr, yr, sr, rb, Z, d['y'], d['subject'], clf, n_perm=N_PERM, seed=cfg['seed'])
    sh, ci = drift_share(M, T, ch, n_boot=2000, seed=cfg['seed'])
    Mi = above_chance(M, ch); Mi['chance'] = ch
    true = (M0.mean() - ch) / (M.mean() - ch) if M.mean() - ch >= 0.02 else np.nan
    level, _ = verdict(dict(D=D, M=Mi, R=Ri, T=Ti, share=sh, share_ci=ci))
    Rw, Tw = above_chance(Rs, ch), above_chance(T, ch)
    return dict(**{k: v for k, v in cfg.items()}, clf=clf, V=D['V'], V_p=D['p'], M=Mi['bacc'], M_p=Mi['p'],
                M_noload=float(M0.mean()), R=Ri['bacc'], R_p=Ri['p'], R_pw=Rw['p'], T=Ti['bacc'], T_p=Ti['p'], T_pw=Tw['p'],
                share_true=true, share_tool=sh, ci_lo=ci[0], ci_hi=ci[1], verdict=level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=6); ap.add_argument('--null_reps', type=int, default=20)
    ap.add_argument('--clf', default='lr'); ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--out', default=os.path.join(R_, 'exp/results/trust/synth.csv'))
    # subsets of the same grid (same seeds, so the same simulated studies as the full run with these --reps/--null_reps)
    ap.add_argument('--keep_a', default='', help='e.g. 0.5,1: keep only these load strengths')
    ap.add_argument('--only_c1', action='store_true', help='drop the c=0.5 cells')
    ap.add_argument('--max_per_cell', type=int, default=0); ap.add_argument('--max_null_per_cell', type=int, default=0)
    a = ap.parse_args()
    cfgs = []
    for order in ('fixed', 'random'):
        for la in (0.0, 0.5, 1.0):
            for b in (0.0, 0.5, 1.0):
                n = a.null_reps if b == 0 else a.reps
                cfgs += [dict(order=order, a=la, b=b, c=1.0, seed=1000 * len(cfgs) + r) for r in range(n)]
    for la in (0.5, 1.0):                       # rests drift only half as much as the task windows
        for b in (0.5, 1.0):
            cfgs += [dict(order='fixed', a=la, b=b, c=0.5, seed=7_000_000 + 1000 * len(cfgs) + r) for r in range(a.reps)]
    if a.keep_a:
        cfgs = [c for c in cfgs if c['a'] in {float(x) for x in a.keep_a.split(',')}]
    if a.only_c1:
        cfgs = [c for c in cfgs if c['c'] == 1.0]
    if a.max_per_cell or a.max_null_per_cell:
        seen, keep = {}, []
        for c in cfgs:
            k = (c['order'], c['a'], c['b'], c['c']); lim = a.max_null_per_cell if c['b'] == 0 else a.max_per_cell
            if not lim or seen.get(k, 0) < lim:
                keep.append(c); seen[k] = seen.get(k, 0) + 1
        cfgs = keep
    print(f'{len(cfgs)} simulated studies, classifier {a.clf}, {N_PERM} permutations', flush=True)
    t0 = time.time(); rows = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, [(c, a.clf) for c in cfgs])):
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f'{i + 1}/{len(cfgs)} datasets, {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False)
    summarise(df)


def summarise(df):
    pd.set_option('display.width', 220)
    g = df.groupby(['order', 'c', 'a', 'b'])
    s = g.agg(n=('M', 'size'), V=('V', 'mean'), M=('M', 'mean'), R=('R', 'mean'), R_flag=('R_p', lambda p: (p < .05).mean()),
              T=('T', 'mean'), share_true=('share_true', 'mean'), share_tool=('share_tool', 'mean'),
              covered=('share_true', 'size')).reset_index()
    cov = df.assign(inside=(df.share_true >= df.ci_lo) & (df.share_true <= df.ci_hi)).groupby(['order', 'c', 'a', 'b']).inside.mean()
    s['ci_covers_true'] = cov.values
    print((s.round(3)).to_string(index=False))
    print('\nverdicts:'); print(pd.crosstab([df.order, df.c, df.a, df.b], df.verdict).to_string())
    ok = df.dropna(subset=['share_true', 'share_tool'])
    ok = ok[(ok.c == 1.0) & (ok.b > 0)]
    if len(ok) > 2:
        r = np.corrcoef(ok.share_true, ok.share_tool)[0, 1]
        print(f'\nfixed+random, c=1, drift>0: corr(true share, tool share) = {r:.2f}, mean bias {np.mean(ok.share_tool - ok.share_true):+.3f}, '
              f'MAE {np.mean(np.abs(ok.share_tool - ok.share_true)):.3f} (n={len(ok)})')
    nul = df[df.b == 0]
    print(f'no drift (b=0): false-alarm rate at .05, permutation p: rest-only {np.mean(nul.R_p < .05):.3f}, drift-only '
          f'{np.mean(nul.T_p < .05):.3f}, either {np.mean((nul.R_p < .05) | (nul.T_p < .05)):.3f}; Wilcoxon p: rest-only '
          f'{np.mean(nul.R_pw < .05):.3f}, drift-only {np.mean(nul.T_pw < .05):.3f} (n={len(nul)})')
    dr = df[(df.b > 0) & (df.order == 'fixed')]
    print(f'drift with fixed order: detection rate (either, permutation) {np.mean((dr.R_p < .05) | (dr.T_p < .05)):.3f} (n={len(dr)})')
    rnd = df[(df.b > 0) & (df.order == 'random')]
    print(f'drift with random order (harmless for LOSO): flagged {np.mean((rnd.R_p < .05) | (rnd.T_p < .05)):.3f} (n={len(rnd)})')


if __name__ == '__main__':
    main()
