#!/usr/bin/env python3
"""Robustness of the trust check (added 2026-11-16). The FROZEN check (same four tests, same permutation nulls,
same verdict rules, R and T at .025 each) on fresh simulated studies (new seeds, never used to tune anything) whose
data break the assumptions of the validation simulation in synth.py.

Scenarios (all other settings as in synth.py: 20 subjects, 3 classes x 3 blocks of 18 windows, 10 rest windows
before each block, 24 features, first-rest z-score + LR, LOSO with 3 validation subjects; run_synth2.sh uses 40
permutations, the minimum for tests at .025):
  base   the validation model again, new seeds (out-of-sample check of the frozen rules)
  sat    saturating drift  d(u) = (1 - exp(-4u)) / (1 - exp(-4)), u = t/N  (fast settling, then a plateau)
  accel  accelerating drift d(u) = u^2  (fatigue that builds late)
  walk   + a random walk per subject in every feature (final SD 1 per feature; nobody else shares it)
  rot    the rests drift in a direction 60 degrees away from the task windows' drift (cosine .5)
  carry  each rest carries over the preceding block's load response: half of it at the rest's start, decaying
         with a time constant of 3 windows (30 s); the task windows are unchanged, so the true share is unchanged
  heavy  Student-t noise (3 df, unit variance) with a subject-specific scale between 0.5 and 2
  small  10 subjects instead of 20
Cells per scenario: drift-free (b = 0; a = 0.5, 1; fixed order; 12 each) -> false alarms; fixed-order drift
(a, b in {0.5, 1}; 6 each) -> detection and drift share; random-order drift (a = 0.5, 1; b = 1; 6 each) -> harmless
flags. For 'base' and 'carry' the check is also run on the LATE half of every rest (windows 5-9) as a variant.
Ground truth as in synth.py: the trained pipeline scored on the test subject's load-free twin.

usage: synth2.py [--scen base,sat,...] [--jobs 7] [--out exp/results/trust/synth2.csv]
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
SCEN = ['base', 'sat', 'accel', 'walk', 'rot', 'carry', 'heavy', 'small']


def unit(v):
    return v / np.linalg.norm(v)


def simulate2(scn, n_sub=20, K=3, bpc=3, W=18, R=10, p=24, a=1.0, b=1.0, c=1.0, order='fixed', seed=0,
              sub_sd=2.0, gain_sd=0.3, noise=1.0, drift_scale=3.0, walk_sd=1.0, rho=0.5, tau=3.0):
    rng = np.random.default_rng(seed)
    w_load, w_drift = unit(rng.normal(size=p)), unit(rng.normal(size=p))
    T = K * bpc * (R + W)
    if scn == 'sat':
        shape = lambda u: (1 - np.exp(-4 * u)) / (1 - np.exp(-4))  # noqa: E731
    elif scn == 'accel':
        shape = lambda u: u ** 2  # noqa: E731
    else:
        shape = lambda u: u  # noqa: E731
    X, X0, y, subj, block, pos, Xr, yr, sr, rj, rk = [], [], [], [], [], [], [], [], [], [], []
    for s in range(n_sub):
        off = rng.normal(0, sub_sd, p); g = max(0.2, 1 + gain_sd * rng.normal())
        dd = unit(w_drift + 0.5 * unit(rng.normal(size=p)))          # subject-specific drift direction (task windows)
        dr = dd
        if scn == 'rot':                                              # rests drift 60 degrees away
            q = rng.normal(size=p); q = unit(q - (q @ dd) * dd); dr = 0.5 * dd + np.sqrt(0.75) * q
        ns = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))) if scn == 'heavy' else 1.0
        rw = np.cumsum(rng.normal(size=(T, p)) * (walk_sd / np.sqrt(T)), 0) if scn == 'walk' else None
        labs = np.repeat(np.arange(K), bpc)
        if order == 'random':
            labs = rng.permutation(labs)

        def eps():
            if scn == 'heavy':
                return ns * noise * rng.standard_t(3, size=p) / np.sqrt(3.0)
            return noise * rng.normal(size=p)
        t, prev = 0, None
        for j, lab in enumerate(labs):
            for k in range(R):
                x = off + c * b * drift_scale * shape(t / T) * dr + eps()
                if rw is not None:
                    x = x + rw[t]
                if scn == 'carry' and prev is not None:
                    x = x + rho * a * g * (prev - (K - 1) / 2) * np.exp(-k / tau) * w_load
                Xr.append(x); yr.append(lab); sr.append(s); rj.append(j); rk.append(k); t += 1
            for _ in range(W):
                base = off + b * drift_scale * shape(t / T) * dd + eps()
                if rw is not None:
                    base = base + rw[t]
                X0.append(base); X.append(base + a * g * (lab - (K - 1) / 2) * w_load)
                y.append(lab); subj.append(s); block.append(s * 100 + j); pos.append(j); t += 1
            prev = lab
    A = lambda v: np.asarray(v)  # noqa: E731
    return dict(X=A(X), X0=A(X0), y=A(y), subject=A(subj), block=A(block), pos=A(pos), Xr=A(Xr), yr=A(yr),
                r_subject=A(sr), r_j=A(rj), r_k=A(rk))


def anchor2(d):
    """As synth.anchor (first-rest z-score; later rests feed R and T), also returning each kept rest's window index."""
    first = d['r_j'] == 0
    sds = np.stack([d['Xr'][first & (d['r_subject'] == s)].std(0) for s in np.unique(d['subject'])])
    floor = 0.1 * np.median(sds, 0) + 1e-9
    Z, Z0, Zr = np.empty_like(d['X']), np.empty_like(d['X0']), np.empty_like(d['Xr'])
    for s in np.unique(d['subject']):
        f = first & (d['r_subject'] == s); mu, sd = d['Xr'][f].mean(0), np.maximum(d['Xr'][f].std(0), floor)
        m, mr = d['subject'] == s, d['r_subject'] == s
        Z[m], Z0[m], Zr[mr] = (d['X'][m] - mu) / sd, (d['X0'][m] - mu) / sd, (d['Xr'][mr] - mu) / sd
    keep = ~first
    return (Z, Z0, Zr[keep], d['yr'][keep], d['r_subject'][keep], (d['r_subject'] * 100 + d['r_j'])[keep],
            d['r_k'][keep])


def one(cfg):
    cfg = dict(cfg); scn = cfg.pop('scn'); n_sub = 10 if scn == 'small' else 20
    d = simulate2(scn, n_sub=n_sub, **cfg); ch = 1 / 3
    Z, Z0, Zr, yr, sr, rb, rk = anchor2(d)
    D = design(d['y'], d['subject'], d['block'], d['pos'], n_perm=300, seed=cfg['seed'])
    M, M0 = method_loso(Z, d['y'], d['subject'], 'lr', F_eval=Z0)
    Ri, Ti, Rs, T = rest_drift_perm(Zr, yr, sr, rb, Z, d['y'], d['subject'], 'lr', n_perm=N_PERM, seed=cfg['seed'])
    sh, ci = drift_share(M, T, ch, n_boot=500, seed=cfg['seed'])
    Mi = above_chance(M, ch); Mi['chance'] = ch
    true = (M0.mean() - ch) / (M.mean() - ch) if M.mean() - ch >= 0.02 else np.nan
    lev, _ = verdict(dict(D=D, M=Mi, R=Ri, T=Ti, share=sh, share_ci=ci), split=True)
    row = dict(scn=scn, n_sub=n_sub, **cfg, V=D['V'], V_p=D['p'], M=Mi['bacc'], M_p=Mi['p'], M_noload=float(M0.mean()),
               R=Ri['bacc'], R_p=Ri['p'], T=Ti['bacc'], T_p=Ti['p'], share_true=true, share_tool=sh, verdict=lev)
    if scn in ('base', 'carry'):                # late-rest variant: only rest windows 5-9 feed R and T
        late = rk >= 5
        Rl, Tl, _, Tls = rest_drift_perm(Zr[late], yr[late], sr[late], rb[late], Z, d['y'], d['subject'], 'lr',
                                        n_perm=N_PERM, seed=cfg['seed'])
        shl, _ = drift_share(M, Tls, ch, n_boot=10, seed=cfg['seed'])
        lev_l, _ = verdict(dict(D=D, M=Mi, R=Rl, T=Tl, share=shl, share_ci=(np.nan, np.nan)), split=True)
        row.update(R_late=Rl['bacc'], R_late_p=Rl['p'], T_late=Tl['bacc'], T_late_p=Tl['p'], share_late=shl,
                   verdict_late=lev_l)
    return row


def grid(scens, base_seed=31_000_000):
    cfgs = []
    for si, scn in enumerate(scens):
        s0 = base_seed + 100_000 * SCEN.index(scn)
        for la in (0.5, 1.0):
            cfgs += [dict(scn=scn, order='fixed', a=la, b=0.0, c=1.0, seed=s0 + 1000 * int(la * 2) + r) for r in range(12)]
            for b in (0.5, 1.0):
                cfgs += [dict(scn=scn, order='fixed', a=la, b=b, c=1.0, seed=s0 + 10_000 + 1000 * int(la * 2) + 100 * int(b * 2) + r)
                         for r in range(6)]
            cfgs += [dict(scn=scn, order='random', a=la, b=1.0, c=1.0, seed=s0 + 50_000 + 1000 * int(la * 2) + r) for r in range(6)]
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scen', default=','.join(SCEN)); ap.add_argument('--jobs', type=int, default=7)
    ap.add_argument('--out', default=os.path.join(R_, 'exp/results/trust/synth2.csv'))
    ap.add_argument('--limit', type=int, default=0, help='debug: first n studies only')
    a = ap.parse_args()
    cfgs = grid(a.scen.split(','))
    # interleave by replicate (seed % 100) so that partial results cover every scenario and cell
    cfgs = sorted(cfgs, key=lambda c: (c['seed'] % 100, c['scn'], c['seed']))
    if a.limit:
        cfgs = cfgs[:a.limit]
    print(f'{len(cfgs)} simulated studies, {N_PERM} permutations, scenarios {a.scen}', flush=True)
    t0 = time.time(); rows = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, cfgs)):
            rows.append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(cfgs):
                pd.DataFrame(rows).to_csv(a.out, index=False)          # partial results stay usable
                print(f'{i + 1}/{len(cfgs)} studies, {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    summarise(df)


def summarise(df):
    pd.set_option('display.width', 220)
    flag = lambda x: (x.R_p < .025) | (x.T_p < .025)  # noqa: E731
    out = []
    for scn, g in df.groupby('scn', sort=False):
        nul, fx, rnd = g[g.b == 0], g[(g.b > 0) & (g.order == 'fixed')], g[(g.b > 0) & (g.order == 'random')]
        ok = fx.dropna(subset=['share_true', 'share_tool'])
        out.append(dict(scn=scn, n=len(g), false_alarm=flag(nul).mean(), n_null=len(nul), detect=flag(fx).mean(),
                        n_fixed=len(fx), random_flag=flag(rnd).mean(), n_random=len(rnd),
                        share_r=np.corrcoef(ok.share_true, ok.share_tool)[0, 1] if len(ok) > 2 else np.nan,
                        share_mae=np.mean(np.abs(ok.share_tool - ok.share_true)) if len(ok) else np.nan,
                        share_bias=np.mean(ok.share_tool - ok.share_true) if len(ok) else np.nan))
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
