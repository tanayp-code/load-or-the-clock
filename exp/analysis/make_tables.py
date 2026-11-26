#!/usr/bin/env python3
"""Generate the paper's LaTeX tables from raw results (exp/results/raw/*/res, exp/results/feat).

usage: make_tables.py   -> writes paper/tables/*.tex and prints them
"""
import os
import sys
import glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load, summary, paired, per_subject   # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
RAW = os.path.join(R, 'exp/results/raw')
OUT = os.path.join(R, 'paper/tables')


_ST = None


def hp(name):
    """Holm-adjusted p for a comparison in exp/results/tables/stats.csv (written by stats.py)."""
    global _ST
    if _ST is None:
        _ST = pd.read_csv(os.path.join(R, 'exp/results/tables/stats.csv')).set_index('comparison')
    return float(_ST.loc[name, 'p_holm'])


TAG2CMP = {'A_rest_base_j': 'Z+J vs Z', 'A_rest_anchor': 'Z+A vs Z', 'A_rest_film': 'Z+F vs Z', 'A_rest_both': 'Z+A+F vs Z',
           'A_rest_both_j': 'Z+A+F+J vs Z', 'A_rest_bcm': 'Z+BCM vs Z', 'A_scenario_base': 'per-scenario rest vs Z',
           'A_session_base': 'Transformer session vs Z', 'A_calm_base': 'Transformer calm vs Z'}


def res_dirs(*slugs):
    return [os.path.join(RAW, s, 'res') for s in slugs if os.path.isdir(os.path.join(RAW, s, 'res'))]


def fmt(x, d=1):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def pfmt(p):
    return '<.001' if p < 0.001 else f'{p:.3f}'.lstrip('0') if p < 0.995 else '1.0'


def delta(df, ref, tag):
    if tag == ref or tag not in TAG2CMP or tag not in set(df.tag) or ref not in set(df.tag):
        return '--'
    r = paired(df, ref, tag)
    return f'${r["gain_pp"]:+.1f}$ ({pfmt(hp(TAG2CMP[tag]))})'


def main_table(df, s):
    """CL-Drive, all modalities, objective labels."""
    rows = [('\\multicolumn{7}{l}{\\emph{Causal, label-free}}', None, None),
            ('Zero calibration', 'A_train_base', 'Z'),
            ('Z: first-rest z-score', 'A_rest_base', None),
            ('Z + J (jitter)', 'A_rest_base_j', 'Z'),
            ('Z + A (emb.\\ anchor)', 'A_rest_anchor', 'Z'),
            ('Z + F (rest FiLM)', 'A_rest_film', 'Z'),
            ('Z + A + F', 'A_rest_both', 'Z'),
            ('Z + A + F + J', 'A_rest_both_j', 'Z'),
            ('Z + BCM~\\cite{kwak2023subject}', 'A_rest_bcm', 'Z'),
            ('Per-scenario rest$^\\dagger$', 'A_scenario_base', 'Z'),
            ('\\multicolumn{7}{l}{\\emph{Transductive (use the test session)}}', None, None),
            ('Session z-score', 'A_session_base', 'Z'),
            ('PAS-Net-like calm~\\cite{chen2026pasnet}', 'A_calm_base', 'Z')]
    out = []
    for name, tag, ref in rows:
        if tag is None:
            out.append(name + ' \\\\'); continue
        if tag not in s.index:
            out.append(f'{name} & \\multicolumn{{6}}{{c}}{{pending}} \\\\'); continue
        r = s.loc[tag]
        d = delta(df, 'A_rest_base', tag) if ref == 'Z' else '--'
        if tag == 'A_train_base':
            pr = paired(df, 'A_train_base', 'A_rest_base')
            d = f'${-pr["gain_pp"]:+.1f}$ ({pfmt(hp("Transformer Z vs zero"))})'
        out.append(f'{name} & {fmt(r.acc)}\\,{{\\tiny$\\pm${fmt(r.acc_seed_sd)}}} & {fmt(r.f1)} & {fmt(r.worst)} & {fmt(r.ens_acc)} '
                   f'& {fmt(r.oracle_acc)} & {d} \\\\')
    floor = s.loc['A_train_base'].floor if 'A_train_base' in s.index else np.nan
    body = '\n'.join(out)
    return (f'''\\begin{{table}}[t]
\\centering
\\caption{{CL-Drive, all modalities, honest LOSO (21 drivers, 3 seeds, floor {floor:.1f}\\%). Acc: single model ($\\pm$ SD over seeds); F1: macro-F1; Worst: worst driver; Ens: 3-seed ensemble; Oracle: test-selected epoch (invalid; shows inflation); $\\Delta$: difference to Z in pp (Holm-adjusted Wilcoxon $p$). $^\\dagger$Needs a rest before every block.}}
\\label{{tab:main}}
\\setlength{{\\tabcolsep}}{{2.2pt}}
\\footnotesize
\\begin{{tabular}}{{lcccccc}}
\\toprule
Method & Acc & F1 & Worst & Ens & Oracle & $\\Delta$ vs Z \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
''')


def feat_table(df, s):
    """Model families x calibration on CL-Drive + negative controls (balanced accuracy)."""
    from scipy.stats import wilcoxon
    fe = pd.read_csv(os.path.join(R, 'exp/results/feat/feat_cldrive.csv'))
    fr = pd.read_csv(os.path.join(R, 'exp/results/feat/feat_cldrive_rest2task.csv'))
    lo = fe[fe.protocol == 'loso']
    clfs = ['lr', 'rf', 'hgb']

    def fcell(norm, clf, ref='train'):
        x = lo[(lo.norm == norm) & (lo.clf == clf)].set_index('fold').acc
        v = f'{100 * x.mean():.1f}'
        if norm == 'rest':
            p = hp(f'{clf.upper()} Z vs zero')
            v += '$^{**}$' if p < 0.01 else '$^{*}$' if p < 0.05 else ''
        return v

    def tcell(tag, col='acc'):
        return fmt(float(s.loc[tag, col])) if tag in s.index else '--'
    pz = hp('Transformer Z vs zero')
    star = '$^{**}$' if pz < 0.01 else '$^{*}$' if pz < 0.05 else ''
    rows = [('Zero calibration', 'A_train_base', 'train'), ('Z: first-rest z-score', 'A_rest_base', 'rest'),
            ('A: rest difference', 'A_rest_anchor', 'restdiff'), ('Per-scenario rest', 'A_scenario_base', 'scenario'),
            ('Session z (transd.)', 'A_session_base', 'session'), ('PAS-Net-like calm (transd.)', 'A_calm_base', 'calm')]
    out = []
    for name, tag, norm in rows:
        t = tcell(tag) + (star if norm == 'rest' else '')
        out.append(f'{name} & {t} & ' + ' & '.join(fcell(norm, c) for c in clfs) + ' \\\\')
    out.append('\\midrule\n\\multicolumn{5}{l}{\\emph{Negative controls: balanced accuracy, chance 33.3}} \\\\')

    def rb(protocol, norm, clf):
        x = fr[(fr.protocol == protocol) & (fr.norm == norm) & (fr.clf == clf)]
        return f'{100 * x.bacc.mean():.1f}' if len(x) else '--'
    out.append('Rest $\\rightarrow$ next class & ' + tcell('F_restonly_train', 'bacc') + ' & ' + ' & '.join(rb('restonly', 'train', c) for c in clfs) + ' \\\\')
    out.append('\\quad anchored to first rest & ' + tcell('F_restonly_rest', 'bacc') + ' & ' + ' & '.join(rb('restonly', 'rest', c) for c in clfs) + ' \\\\')
    out.append('Rest-trained $\\rightarrow$ task & -- & ' + ' & '.join(rb('rest2task', 'rest', c) for c in clfs) + ' \\\\')
    body = '\n'.join(out)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{CL-Drive LOSO accuracy (\\%) by calibration and model family: transformer (seed-averaged) and logistic regression (LR), random forest (RF) and gradient boosting (HGB) on 116 features. A: embedding anchor (transformer), $[f;\\,f-\\mu_{{\\mathcal{{R}}}}]$ (features). $^{{*}}p<.05$, $^{{**}}p<.01$ vs.\\ zero calibration (Holm-adjusted Wilcoxon). Controls: trained on rest windows to predict the upcoming scenario's class, tested on held-out drivers' rests (rows 1--2) or task windows (row 3).}}
\\label{{tab:feat}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\footnotesize
\\begin{{tabular}}{{lcccc}}
\\toprule
Calibration & Transformer & LR & RF & HGB \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def gen_table(df, s):
    """Generalisation: modality subsets, self-report labels, drivedb, WESAD (transformer + RF on features)."""
    from scipy.stats import wilcoxon

    def star(p):
        return '$^{**}$' if p < 0.01 else '$^{*}$' if p < 0.05 else ''

    def tr(prefix, nm):
        z, r, j = f'{prefix}_train_base', f'{prefix}_rest_base', f'{prefix}_rest_both_j'
        if z not in s.index or r not in s.index:
            return ['--'] * 4
        p = hp('Transformer Z vs zero' if prefix == 'A' else f'Transformer {nm}')
        return [fmt(s.loc[z].floor), fmt(s.loc[z].acc), fmt(s.loc[r].acc) + star(p),
                fmt(s.loc[j].acc) if j in s.index else '--']

    def rf(fname, nm):
        f = os.path.join(R, 'exp/results/feat', fname)
        if not os.path.exists(f):
            return ['--'] * 3
        x = pd.read_csv(f)
        if 'analysis' in x:          # COG-BCI format (exp/feat/cogbci.py)
            x = x[x.analysis == 'A_level'].assign(protocol='loso')
        x = x[(x.protocol == 'loso') & (x.clf == 'rf')]
        a = {n: x[x.norm == n].set_index('fold').acc for n in ('train', 'rest', 'session')}
        p = hp('RF Z vs zero' if fname == 'feat_cldrive.csv' else f'RF {nm} rest vs zero' if nm in ('CL-Drive ECG+EEG', 'COG-BCI') else f'RF {nm}')
        fl = [f'{100 * x[x.norm == "train"].groupby("fold").floor.mean().mean():.1f}'] if fname in ('feat_cldrive_ecgEeg.csv', 'feat_cogbci.csv') else []
        return fl + [f'{100 * a["train"].mean():.1f}', f'{100 * a["rest"].mean():.1f}' + star(p),
                f'{100 * a["session"].mean():.1f}' if len(a['session']) else '--']
    rows = [('CL-Drive', 'A', 'feat_cldrive.csv', ''), ('\\enspace no gaze', 'B', 'feat_cldrive_noGaze.csv', 'CL-Drive no gaze'),
            ('\\enspace ECG+EDA', 'C', 'feat_cldrive_ecgEda.csv', 'CL-Drive ECG+EDA'),
            ('\\enspace self-report', 'E', 'feat_cldrive_self.csv', 'CL-Drive self-report'),
            ('\\enspace ECG+EEG', None, 'feat_cldrive_ecgEeg.csv', 'CL-Drive ECG+EEG'),
            ('drivedb (7)', 'G', 'feat_drivedb.csv', 'drivedb'), ('WESAD (15)', 'H', 'feat_wesad.csv', 'WESAD'),
            ('COG-BCI (20)$^\\ddagger$', None, 'feat_cogbci.csv', 'COG-BCI')]
    out = []
    for name, pre, fn, nm in rows:
        f = rf(fn, nm)
        t = tr(pre, nm) if pre else [f.pop(0)] + ['--'] * 3
        out.append(f'{name} & ' + ' & '.join(t + f) + ' \\\\')
    body = '\n'.join(out)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{LOSO accuracy (\\%) across modality subsets, labels and datasets; transformer seed-averaged. A+F+J: full learned design; Session: transductive session z-score. $^{{*}}p<.05$, $^{{**}}p<.01$, Z vs.\\ zero calibration (Holm-adjusted Wilcoxon). $^\\ddagger$0/1/2-back, randomised order, ECG+EEG.}}
\\label{{tab:gen}}
\\setlength{{\\tabcolsep}}{{2.6pt}}
\\footnotesize
\\begin{{tabular}}{{lccccccc}}
\\toprule
& & \\multicolumn{{3}}{{c}}{{Transformer}} & \\multicolumn{{3}}{{c}}{{Random forest}} \\\\
\\cmidrule(lr){{3-5}}\\cmidrule(lr){{6-8}}
Setting & Floor & Zero & Z & A+F+J & Zero & Z & Session \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def write(name, tex):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), 'w').write(tex)
    print(f'--- {name}\n{tex}')


def main():
    df = load(res_dirs('rac-a', 'rac-bce', 'rac-dgh'))
    s = summary(df)
    write('tab_main.tex', main_table(df, s))
    write('tab_feat.tex', feat_table(df, s))
    write('tab_gen.tex', gen_table(df, s))


if __name__ == '__main__':
    main()
