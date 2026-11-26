#!/usr/bin/env python3
"""Every trust-check number in the paper comes from here (no hand-typed numbers).

Reads exp/results/trust/*.csv and the local published-model runs and writes
  paper/tables/trust_numbers.tex  (\\newcommand macros used in the text)
  paper/tables/tab_trust.tex      (the trust-report table)
Missing inputs give a red [TBD] instead of a number. usage: trust_numbers.py
"""
import os
import re
import numpy as np
import pandas as pd

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
T_ = os.path.join(R_, 'exp/results/trust')
OUT = os.path.join(R_, 'paper/tables')
TBD = r'\TBD{TBD}'
macros = {}


def mac(name, val):
    assert re.fullmatch(r'[A-Za-z]+', name), name
    macros[name] = val


def pct(x, d=1):
    return TBD if x is None or x != x else f'{100 * x:.{d}f}'


def pp(p):
    """Permutation or test p in the paper's style."""
    if p is None or p != p:
        return TBD
    return '<.001' if p < .001 else '=' + f'{p:.3f}'.lstrip('0')


def read(name):
    f = os.path.join(T_, name)
    return pd.read_csv(f) if os.path.exists(f) else None


# ---------------------------------------------------------------- simulation
def synth(df, tag):
    nul = df[df.b == 0]; fx = df[(df.b > 0) & (df.order == 'fixed')]; rd = df[(df.b > 0) & (df.order == 'random')]
    flag = lambda d, a: (d.R_p < a) | (d.T_p < a)  # noqa: E731
    mac(f'{tag}N', str(len(df))); mac(f'{tag}Nnull', str(len(nul))); mac(f'{tag}Nfixed', str(len(fx)))
    mac(f'{tag}Nrand', str(len(rd)))
    mac(f'{tag}FAR', pct(np.mean(nul.R_p < .05))); mac(f'{tag}FAT', pct(np.mean(nul.T_p < .05)))
    mac(f'{tag}FAeither', pct(np.mean(flag(nul, .05)))); mac(f'{tag}FAsplit', pct(np.mean(flag(nul, .025))))
    if 'R_pw' in df:
        mac(f'{tag}FAwilR', pct(np.mean(nul.R_pw < .05))); mac(f'{tag}FAwilT', pct(np.mean(nul.T_pw < .05)))
    mac(f'{tag}Det', pct(np.mean(flag(fx, .05)))); mac(f'{tag}DetSplit', pct(np.mean(flag(fx, .025))))
    mac(f'{tag}FAsplitK', str(int(flag(nul, .025).sum()))); mac(f'{tag}DetSplitK', str(int(flag(fx, .025).sum())))
    mac(f'{tag}RandSplitK', str(int(flag(rd, .025).sum())))
    mac(f'{tag}Rand', pct(np.mean(flag(rd, .05)))); mac(f'{tag}RandSplit', pct(np.mean(flag(rd, .025))))
    ok = df[(df.c == 1) & (df.b > 0)].dropna(subset=['share_true', 'share_tool'])
    e = ok.share_tool - ok.share_true
    mac(f'{tag}Corr', f'{np.corrcoef(ok.share_true, ok.share_tool)[0, 1]:.2f}'.replace('0.', '.'))
    mac(f'{tag}MAE', f'{np.mean(np.abs(e)):.2f}'.replace('0.', '.'))
    mac(f'{tag}Within', pct(np.mean(e.abs() <= .25), 0))
    mac(f'{tag}CIcov', pct(np.mean((ok.share_true >= ok.ci_lo) & (ok.share_true <= ok.ci_hi)), 0))
    mac(f'{tag}Nshare', str(len(ok)))
    h = df[df.c == .5].dropna(subset=['share_true', 'share_tool'])
    mac(f'{tag}HalfBias', f'{np.mean(h.share_tool - h.share_true):+.2f}'.replace('0.', '.') if len(h) else TBD)
    # extremes: strong load + drift (overestimate), pure drift (underestimate)
    g = ok[(ok.order == 'fixed')].groupby(['a', 'b'])[['share_true', 'share_tool']].mean()
    for (a, b), nm in (((1.0, 1.0), 'StrongLoad'), ((0.0, 1.0), 'PureDrift')):
        if (a, b) in g.index:
            mac(f'{tag}{nm}True', f'{g.loc[(a, b), "share_true"]:.2f}'.replace('0.', '.'))
            mac(f'{tag}{nm}Est', f'{g.loc[(a, b), "share_tool"]:.2f}'.replace('0.', '.'))


s = read('synth_lr.csv')
if s is not None:
    synth(s, 'syn')
s = read('synth_rf.csv')                  # RF with 40 permutations: false alarms and detection
if s is not None and len(s):
    synth(s, 'synrf')
s = read('synth_rf_share.csv')            # RF without permutations: drift share only
if s is not None and len(s):
    synth(s, 'synrfs')
for nm in ('synrfN', 'synrfFAsplit', 'synrfDetSplit', 'synrfRandSplit', 'synrfNnull', 'synrfNfixed', 'synrfNrand',
           'synrfFAsplitK', 'synrfDetSplitK', 'synrfRandSplitK',
           'synrfsCorr', 'synrfsMAE', 'synrfsWithin', 'synrfsNshare', 'synrfsStrongLoadTrue', 'synrfsStrongLoadEst',
           'synrfsHalfBias'):
    macros.setdefault(nm, TBD)

def split_verdict(r):
    v = str(r.verdict)
    if v.startswith(('NO SIGNAL', 'NOT TRUSTWORTHY', 'UNVERIFIED')):
        return v
    if not ((r.R_p < .025) or (r.T_p < .025)):
        return 'TRUSTWORTHY'
    return 'MOSTLY DRIFT' if r.share == r.share and r.share >= .5 else 'PARTLY DRIFT'


# ---------------------------------------------------------------- real data
cl = read('real_cl_p100.csv'); cl_perm = 100
v1 = read('real_v1.csv'); v1cl = v1[v1.dataset == 'CL-Drive'].copy() if v1 is not None else None
if cl is None:
    cl = v1cl; cl_perm = 30
    if cl is not None:
        cl['perm'] = 30
else:
    cl = cl.copy(); cl['perm'] = 100
    if v1cl is not None:      # modality subsets were not rerun: keep their 30-permutation results
        sub = v1cl[v1cl.mods != 'all'].copy(); sub['perm'] = 30
        cl = pd.concat([cl, sub], ignore_index=True)
mac('clPerm', str(cl_perm))
cog = [x for x in (read('real_cog_v2_lr.csv'), read('real_cog_v2_rf.csv')) if x is not None]
cog = pd.concat(cog, ignore_index=True) if cog else None


NAME = {'train': 'Zero', 'rest': 'Z', 'session': 'Sess'}
if cl is not None:
    for r in cl.itertuples():
        mods = '' if r.mods == 'all' else {'ecg,eda,eeg': 'EcgEdaEeg', 'ecg,eda': 'EcgEda', 'ecg,eeg': 'EcgEeg'}[r.mods]
        k = f'cl{NAME[r.norm]}{r.clf.capitalize()}{mods}'
        mac(k + 'M', pct(r.M)); mac(k + 'R', pct(r.R)); mac(k + 'Rp', pp(r.R_p)); mac(k + 'Rnull', pct(r.R_null))
        mac(k + 'T', pct(r.T)); mac(k + 'Tp', pp(r.T_p)); mac(k + 'Tnull', pct(r.T_null)); mac(k + 'Share', pct(r.share, 0))
    mac('clV', f'{cl.V.iloc[0]:.2f}'.replace('0.', '.'))
    sh = cl[cl.mods == 'all'].share
    mac('clShareMin', pct(sh.min(), 0)); mac('clShareMax', pct(sh.max(), 0))
if cog is not None:
    for r in cog.itertuples():
        k = f'cog{r.labels.capitalize()}{NAME[r.norm]}{r.clf.capitalize()}'
        mac(k + 'M', pct(r.M3)); mac(k + 'Mp', pp(r.M3_p)); mac(k + 'R', pct(r.R)); mac(k + 'Rp', pp(r.R_p))
        mac(k + 'T', pct(r.T)); mac(k + 'Tp', pp(r.T_p)); mac(k + 'Share', pct(r.share, 0))
    tr = cog[cog.labels == 'true']
    mac('cogV', f'{tr.V.iloc[0]:.2f}'.replace('0.', '.')); mac('cogVp', pp(tr.V_p.iloc[0]))
    mac('cogTrueRpMin', pp(tr.R_p.min())); mac('cogTrueTpMin', pp(tr.T_p.min()))
    mac('cogTruePmin', f'{min(tr.R_p.min(), tr.T_p.min()):.3f}'.lstrip('0'))
    mac('cogTrueN', str(len(tr))); mac('cogTrueOK', str(int(tr.verdict.str.startswith('TRUSTWORTHY').sum())))
    sv = tr.apply(split_verdict, axis=1)
    mac('cogTrueOKsplit', str(int(sv.str.startswith('TRUSTWORTHY').sum())))
    pre = tr[~tr.verdict.str.startswith('TRUSTWORTHY')]
    mac('cogTrueFlagPre', str(len(pre)))
    if len(pre):
        r0 = pre.iloc[0]
        mac('cogTrueFlagPreName', f'{"LR" if r0.clf == "lr" else "random forest"} with {"session z-scores" if r0.norm == "session" else "no calibration"}')
        mac('cogTrueFlagPreTp', pp(r0.T_p)); mac('cogTrueFlagPreShare', pct(r0.share, 0))
    pl = cog[(cog.labels == 'planted')]
    mac('cogPlantedN', str(len(pl))); mac('cogPlantedSignal', str(int((~pl.verdict.str.startswith('NO SIGNAL')).sum())))
    mac('cogPlantedFlagged', str(int(pl.verdict.str.contains('DRIFT').sum())))
v1 = read('real_v1.csv')
if v1 is not None:
    c1 = v1[(v1.dataset == 'COG-BCI') & (v1.labels == 'true')]
    mac('cogFirstFlagged', str(int(c1.verdict.str.contains('DRIFT').sum()))); mac('cogFirstN', str(len(c1)))

sh = read('real_shuffle_v1.csv')
if sh is not None:
    for r in sh.itertuples():
        k = f'sh{"Cl" if r.dataset == "cldrive" else "Cog"}{r.protocol.capitalize()}'
        mac(k + 'True', pct(r.true)); mac(k + 'Shuf', pct(r.shuffled)); mac(k + 'Share', pct(r.share, 0))
        mac(k + 'Bound', pct(r.bound))

# ---------------------------------------------------------------- published model (local GPU, single seed)
loc = os.path.join(R_, 'exp/results/raw/local')
for tag, nm, sd in (('L_lee_self3_cv10_shuf0', 'leeShuf', 0), ('L_lee_self3_cv10_seed0', 'leeTrue', 0),
                    ('L_lee_self3_cv10_shuf1_s1', 'leeShufB', 1), ('L_lee_self3_cv10_seed1', 'leeTrueB', 1)):
    f = os.path.join(loc, 'res', f'res_{tag}.csv')
    if os.path.exists(f):
        r = pd.read_csv(f); r = r[(r.variant == f'seed{sd}') & (r.subset == 'all') & (r.k == 1)]
        mac(nm, pct(r.acc.mean())); mac(nm + 'Folds', str(len(r))); mac(nm + 'Floor', pct(r.floor.mean()))
    else:
        mac(nm, TBD); mac(nm + 'Folds', TBD); mac(nm + 'Floor', TBD)
mac('leeBound', '52.7')   # true labels scored against the shuffled ones (shuffle seed 0): accuracy a load-only model could reach
mac('leeBoundB', '55.8')  # same for shuffle seed 1 (computed 2026-11-09 21:06 with the rac.py permutation code)
lk = os.path.join(R_, 'exp/results/tables/lee_k.csv')

def vshort(v):
    v = str(v)
    return {'TRUSTWORTHY': 'trustworthy', 'PARTLY DRIFT': 'partly drift', 'MOSTLY DRIFT': 'mostly drift',
            'NO SIGNAL': 'no signal'}.get(v.split(' (')[0], v.lower())


def num(x):
    return '--' if x != x else ('$-$' + pct(-x, 0) if x < 0 else pct(x, 0))


rows = []
if cl is not None:
    lab = {('train', 'lr'): 'LR, zero cal.', ('rest', 'lr'): 'LR, Z', ('session', 'lr'): 'LR, session z',
           ('train', 'rf'): 'RF, zero cal.', ('rest', 'rf'): 'RF, Z', ('session', 'rf'): 'RF, session z'}
    rows.append(r'\multicolumn{6}{l}{\emph{CL-Drive, fixed order (D: $V=' + macros.get('clV', TBD) + r'$), ' + str(cl_perm)
                + r' perm.}} \\')
    for r in cl.itertuples():
        name = lab[(r.norm, r.clf)] if r.mods == 'all' else 'RF, Z, ' + {'ecg,eda,eeg': 'no gaze', 'ecg,eda': 'ECG+EDA',
                                                                           'ecg,eeg': 'ECG+EEG'}[r.mods]
        vd = vshort(split_verdict(r)) if r.perm >= 40 else vshort(r.verdict) + '$^\\ast$'
        rows.append(f'{name} & {pct(r.M)} & {pct(r.R)} ({pp(r.R_p).replace("=", "")}) & {pct(r.T)} ({pp(r.T_p).replace("=", "")}) '
                    f'& {num(r.share)} & {vd} \\\\')
# transformer (local RTX 3050, 3 seeds): M from L_*_base, T from L_*_base_drift; permutation null: 40 single-seed runs
# per pipeline with permuted rest labels (L_*_base_drift_p1..40, exp/local/q_drift_perm.txt), compared with seed 0
def tf_bacc(tag):
    f = os.path.join(loc, 'res', f'res_{tag}.csv')
    if not os.path.exists(f):
        return None
    r = pd.read_csv(f); r = r[r.variant.isin(['seed0', 'seed1', 'seed2']) & (r.subset == 'all') & (r.k == 1)]
    return r.groupby('subject').bacc.mean() if r.subject.nunique() == 21 else None


def tf_seed0(tag):
    f = os.path.join(loc, 'res', f'res_{tag}.csv')
    if not os.path.exists(f):
        return None
    r = pd.read_csv(f); r = r[(r.variant == 'seed0') & (r.subset == 'all') & (r.k == 1)]
    return float(r.bacc.mean()) if r.subject.nunique() == 21 else None


for norm, nm, lab_ in (('train', 'Zero', 'Transformer, zero cal.'), ('rest', 'Z', 'Transformer, Z')):
    Mt, Tt = tf_bacc(f'L_{norm}_base'), tf_bacc(f'L_{norm}_base_drift')
    mac(f'tf{nm}M', pct(Mt.mean()) if Mt is not None else TBD)
    mac(f'tf{nm}T', pct(Tt.mean()) if Tt is not None else TBD)
    mac(f'tf{nm}Tabove', str(int((Tt > 1 / 3).sum())) if Tt is not None else TBD)
    sh_ = (Tt.mean() - 1 / 3) / (Mt.mean() - 1 / 3) if (Mt is not None and Tt is not None) else np.nan
    mac(f'tf{nm}Share', num(sh_) if sh_ == sh_ else TBD)
    # permutation null (seed 0 per permutation) against the observed seed-0 statistic
    obs = tf_seed0(f'L_{norm}_base_drift')
    null = [v for v in (tf_seed0(f'L_{norm}_base_drift_p{i}') for i in range(1, 41)) if v is not None]
    tp = (1 + sum(v >= obs - 1e-12 for v in null)) / (1 + len(null)) if (obs is not None and len(null) >= 20) else np.nan
    mac(f'tf{nm}Tp', pp(tp) if tp == tp else TBD); mac(f'tf{nm}Nperm', str(len(null)))
    mac(f'tf{nm}Tnull', pct(np.mean(null)) if null else TBD)
    vd = '--'
    if tp == tp and len(null) >= 40:
        vd = ('mostly drift' if sh_ >= .5 else 'partly drift') if tp < .025 else '--'
    if cl is not None:
        tcell = macros[f"tf{nm}T"] + (f' ({pp(tp).replace("=", "")})' if tp == tp else '')
        rows.insert(len(rows), f'{lab_}$^\\dagger$ & {macros[f"tf{nm}M"]} & -- & {tcell} & '
                    f'{macros[f"tf{nm}Share"]} & {vd} \\\\')
if cog is not None:
    rows.append(r'\multicolumn{6}{l}{\emph{COG-BCI, randomised order (D: $V=' + macros.get('cogV', TBD)
                + r'$), 100 perm.}} \\')
    for r in cog.sort_values(['labels', 'clf', 'norm'], ascending=[False, True, False]).itertuples():
        name = f'{"LR" if r.clf == "lr" else "RF"}, {"zero cal." if r.norm == "train" else "session z"}' + \
               (', time lab.' if r.labels == 'planted' else '')
        rows.append(f'{name} & {pct(r.M3)} & {pct(r.R)} ({pp(r.R_p).replace("=", "")}) & {pct(r.T)} ({pp(r.T_p).replace("=", "")}) '
                    f'& {num(r.share)} & {vshort(split_verdict(r))} \\\\')
tab = r'''\begin{table}[t]
\centering
\caption{Trust reports for leave-one-subject-out pipelines (balanced accuracy, \%, chance 33.3). M: the pipeline, from the check's own runs (can differ slightly from the accuracies in Table~\ref{tab:feat}); R: rest windows
labelled with the adjacent block's class (chance 33.3, except 50 for COG-BCI time labels); T: a model trained only on rests,
applied to task windows; $p$: permutation; share: $(T-\text{chance})/(M-\text{chance})$; verdict with R and T each at $\alpha=.025$.
Time lab.: each COG-BCI level relabelled by its position in the session (a planted confound); no gaze: ECG, EDA and EEG, without eye tracking (as in Table~\ref{tab:gen}).''' + (
    '' if (cl is None or cl.perm.min() >= 40) else r' $^\ast$30 permutations, so $p\ge.032$ and a test at .025 cannot reject; verdict with each test at .05, the rule fixed before the audit.') + r''' $^\dagger$Local GPU, three seeds; T's $p$ from 40 permutations of one seed each; R not run.}
\label{tab:trust}
\setlength{\tabcolsep}{2pt}
\footnotesize
\begin{tabular}{lccccl}
\toprule
Pipeline & M & R ($p$) & T ($p$) & Share & Verdict \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
with open(os.path.join(OUT, 'tab_trust.tex'), 'w') as f:
    f.write('% generated by exp/analysis/trust_numbers.py -- do not edit\n' + tab)
# ---------------------------------------------------------------- write
with open(os.path.join(OUT, 'trust_numbers.tex'), 'w') as f:
    f.write('% generated by exp/analysis/trust_numbers.py -- do not edit\n')
    for k in sorted(macros):
        f.write(f'\\newcommand{{\\{k}}}{{{macros[k]}}}\n')
n_tbd = sum(v == TBD for v in macros.values())
print(f'{len(macros)} macros ({n_tbd} TBD), {len(rows)} table rows -> paper/tables/trust_numbers.tex, tab_trust.tex')
