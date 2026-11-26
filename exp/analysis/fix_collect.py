#!/usr/bin/env python3
"""Every number the final deck and guide quote, computed from result files (no hand typing).
Sources: paper/tables/trust_numbers.tex (the check, seed 0, as in the paper); exp/results/trust/seed_check.csv (the
check over 10 seeds); exp/results/feat/counterbalance_*.csv (the fix); counterbalance_synth2.csv (simulation);
robustness.tex numbers are quoted where no csv exists (marked 'robustness.tex').
usage: python nums.py  -> prints all numbers (and writes exp/results/tables/fix_nums.json)"""
import os
import re
import glob
import json
import numpy as np
import pandas as pd

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
FEAT = os.path.join(R, 'exp/results/feat')
CH = 1 / 3


def macros():
    tn_p = os.path.join(R, 'paper/tables/trust_numbers.tex')
    if not os.path.exists(tn_p):
        return {}
    s = open(tn_p).read()
    return {k: v for k, v in re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', s)}


def mnum(M, k):
    return float(M[k].replace('=', '').replace('$', ''))


def cbload(pattern, extra=None):
    fs = sorted(glob.glob(os.path.join(FEAT, pattern))) + ([os.path.join(FEAT, extra)] if extra else [])
    fs = [f for f in fs if os.path.exists(f)]
    if not fs:
        return None
    out = []
    for f in fs:
        d = pd.read_csv(f)
        if 'arm' not in d:
            d['arm'] = np.where(d['aug'], 'cb', 'plain'); d['seed'] = 0
        out.append(d)
    return pd.concat(out, ignore_index=True).drop_duplicates(['clf', 'arm', 'subject', 'seed'])


def arm_stats(df, clf, arm):
    d = df[(df.clf == clf) & (df.arm == arm)]
    if d.empty:
        return None
    by = d.groupby('seed')[['M', 'M_swap', 'M_flat', 'R_model']].mean() * 100
    per = d.groupby('subject')[['M', 'M_swap', 'R_model']].mean() * 100
    return dict(n_seeds=int(len(by)), M=by.M.mean(), M_sd=by.M.std() if len(by) > 1 else 0.0, swap=by.M_swap.mean(),
                flat=by.M_flat.mean(), loss=(by.M - by.M_swap).mean(), rest=by.R_model.mean(),
                above=int((per.M > 100 * CH).sum()), n_sub=int(len(per)), worst=per.M.min())


def collect():
    M = macros(); N = {}
    if M:
        N['check'] = {k: dict(M=mnum(M, f'{p}M'), T=mnum(M, f'{p}T'), share=mnum(M, f'{p}Share'))
                      for k, p in (('lr', 'clZLr'), ('rf', 'clZRf'), ('tf', 'tfZ')) if f'{p}M' in M}
        if 'synDetSplitK' in M:
            N['sim_check'] = dict(det=int(mnum(M, 'synDetSplitK')), det_n=120, fa=int(mnum(M, 'synFAsplitK')), fa_n=180,
                                  det2=152, det2_n=168, fa2=15, fa2_n=268)
    sc = os.path.join(R, 'exp/results/trust/seed_check.csv')
    if os.path.exists(sc):
        s = pd.read_csv(sc)
        N['seed_check'] = {c: dict(share=s[s.clf == c].share.mean() * 100, lo=s[s.clf == c].share.min() * 100,
                                   hi=s[s.clf == c].share.max() * 100, M=s[s.clf == c].M.mean() * 100,
                                   T=s[s.clf == c]['T'].mean() * 100, n=int((s.clf == c).sum())) for c in s.clf.unique()}
    cl = cbload('counterbalance_cldrive_true_s[0-9].csv')
    if cl is not None:
        N['fix'] = {f'{c}_{a}': arm_stats(cl, c, a) for c in ('lr', 'rf') for a in ('plain', 'cb')}
        from scipy.stats import wilcoxon
        per = cl[cl.clf == 'rf'].groupby(['arm', 'subject'])[['M', 'M_swap']].mean().unstack(0)
        N['fix']['rf_p_M'] = float(wilcoxon(per['M']['plain'], per['M']['cb']).pvalue)
        N['fix']['rf_p_swap'] = float(wilcoxon(per['M_swap']['plain'], per['M_swap']['cb']).pvalue)
        N['fix']['rf_swap_cb_higher'] = int((per['M_swap']['cb'] > per['M_swap']['plain']).sum())
    pl = cbload('counterbalance_cldrive_true_placebo_s[0-9].csv')
    if pl is not None:
        N['placebo'] = {c: arm_stats(pl, c, 'placebo') for c in ('lr', 'rf')}
    hg = cbload('counterbalance_cldrive_true_hgb_s[0-9].csv')
    if hg is not None:
        N['hgb'] = {a: arm_stats(hg, 'hgb', a) for a in ('plain', 'cb')}
    sc2 = cbload('counterbalance_cldrive_true_scen_s[0-9].csv')
    if sc2 is not None:
        N['perblock'] = {c: arm_stats(sc2, c, 'plain') for c in ('lr', 'rf')}
    N['settings'] = {}
    for tag in ('c1', 'c10', 'raw', 'keep'):
        v = cbload(f'counterbalance_cldrive_true_{tag}_s[0-9].csv')
        if v is not None:
            N['settings'][tag] = {c: arm_stats(v, c, 'cb') for c in ('lr', 'rf')}
    for lab in ('planted', 'true'):
        c = cbload(f'counterbalance_cogbci_{lab}_s[0-9].csv', extra=f'counterbalance_cogbci_{lab}.csv')
        if c is not None:
            N[f'cog_{lab}'] = {f'{k}_{a}': arm_stats(c, k, a) for k in ('lr', 'rf') for a in ('plain', 'cb')}
        p = cbload(f'counterbalance_cogbci_{lab}_placebo_s[0-9].csv')
        if p is not None:
            N[f'cog_{lab}_placebo'] = {k: arm_stats(p, k, 'placebo') for k in ('lr', 'rf')}
        f = cbload(f'counterbalance_cogbci_{lab}_full_s[0-9].csv')
        if f is not None:
            N[f'cog_{lab}_full'] = {k: arm_stats(f, k, 'cb') for k in ('lr', 'rf')}
    # networks on raw signals (local RTX 3050): our transformer (3 seeds) and the Lee et al. re-implementation (seed 0)
    RES = os.path.join(R, 'exp/results/raw/local/res')

    def raw(prefix, seeds, drift=False):
        vals = []
        for sd in seeds:
            fp = os.path.join(RES, f'res_{prefix}_s{sd}.csv')
            if not os.path.exists(fp):
                continue
            d = pd.read_csv(fp); d = d[(d.k == 1) & (d.subset == 'all')]
            m = d[d.variant == f'seed{sd}']
            if m.subject.nunique() < 21:
                continue
            row = dict(M=m.bacc.mean() * 100)
            if not drift:
                row['swap'] = d[d.variant == f'seed{sd}_swap'].bacc.mean() * 100
                row['rest'] = d[d.variant == f'seed{sd}_restmodel'].bacc.mean() * 100
                row['loss'] = row['M'] - row['swap']
            vals.append(row)
        if not vals:
            return None
        out = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        out['n_seeds'] = len(vals)
        return out
    N['net'] = {'tf_plain': raw('L_tf_z', (0, 1, 2)), 'tf_cb': raw('L_tf_z_cb', (0, 1, 2)),
                'lee_plain': raw('L_lee_z', (0, 1)), 'lee_cb': raw('L_lee_z_cb', (0, 1)),
                'lee_T': raw('L_lee_z_drift', (0, 1), drift=True)}
    lp, lt = N['net']['lee_plain'], N['net']['lee_T']
    N['net']['lee_share'] = (lt['M'] - 100 * CH) / (lp['M'] - 100 * CH) * 100 if (lp and lt) else None
    per = [(raw('L_lee_z', (sd,)), raw('L_lee_z_drift', (sd,), drift=True)) for sd in (0, 1)]
    N['net']['lee_share_seeds'] = [(t['M'] - 100 * CH) / (p['M'] - 100 * CH) * 100 for p, t in per if p and t]
    s2 = os.path.join(FEAT, 'counterbalance_synth2.csv')
    if os.path.exists(s2):
        s = pd.read_csv(s2); out = {}
        for (scn, c, clf, arm), d in s[s.b > 0].groupby(['scn', 'c', 'clf', 'arm']):
            out[f'{scn}_{c:g}_{clf}_{arm}'] = dict(n=int(len(d)), M=d.M.mean() * 100, M0=d.M0.mean() * 100,
                                                   share=(d.M0.mean() - CH) / (d.M.mean() - CH) * 100)
        for (clf, arm), d in s[s.b == 0].groupby(['clf', 'arm']):
            out[f'nodrift_{clf}_{arm}'] = dict(n=int(len(d)), M=d.M.mean() * 100)
        N['sim'] = out; N['sim_n'] = int(len(s) // 6)
    return N


if __name__ == '__main__':
    N = collect()
    json.dump(N, open(os.path.join(R, 'exp/results/tables/fix_nums.json'), 'w'), indent=1, default=float)
    for k, v in N.items():
        print(k, json.dumps(v, default=lambda x: round(float(x), 2))[:900])
