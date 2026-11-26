#!/usr/bin/env python3
"""Figure 1: (a) protocol inflation on CL-Drive, (b) new-driver data vs accuracy (label-free rest vs labelled).

Palette: dataviz default categorical slots 1-3 (validated, light mode); the aqua slot is below 3:1 contrast, so
every series also has its own marker shape and a direct label.
usage: make_fig.py  -> paper/fig_main.pdf
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load, summary  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
BLUE, ORANGE, AQUA, GRAY, INK = '#2a78d6', '#eb6834', '#1baf7a', '#8a8a85', '#2b2b2a'
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'axes.edgecolor': '#6b6b66', 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.color': '#4a4a46', 'ytick.color': '#4a4a46',
                     'axes.labelcolor': INK, 'legend.frameon': False, 'pdf.fonttype': 42})


def summ(*slugs):
    dirs = [os.path.join(R, 'exp/results/raw', s, 'res') for s in slugs if os.path.isdir(os.path.join(R, 'exp/results/raw', s, 'res'))]
    return summary(load(dirs)) if dirs else pd.DataFrame()


def get(s, tag, col):
    return float(s.loc[tag, col]) if tag in s.index and col in s.columns and not pd.isna(s.loc[tag, col]) else np.nan


def main():
    loc, kag = summ('local'), summ('rac-a', 'rac-dgh')
    feat = pd.read_csv(os.path.join(R, 'exp/results/feat/feat_cldrive.csv'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.15), gridspec_kw={'width_ratios': [1.05, 1]})

    # (a) protocol ladder -----------------------------------------------------------------------------
    labels = ['Random 5-fold over windows', 'Held-out blocks (driver seen)', 'LOSO, best test epoch',
              'LOSO, last epoch', 'LOSO, validation drivers']
    deep = [get(loc, 'L_train_base_window', 'acc'), get(loc, 'L_train_base_block', 'acc'),
            get(loc, 'L_train_base', 'oracle_acc'), get(loc, 'L_train_base', 'last_acc'), get(loc, 'L_train_base', 'acc')]
    rf = feat[(feat.norm == 'train') & (feat.clf == 'rf')].groupby('protocol').acc.mean() * 100
    rfv = [rf.get('window', np.nan), rf.get('block', np.nan), np.nan, np.nan, rf.get('loso', np.nan)]
    sc = pd.read_csv(os.path.join(R, 'exp/results/feat/feat_shuffle_control.csv'))
    sc = sc[sc.setting.str.startswith('CL-Drive shuffled') & (sc.clf == 'rf')].groupby('protocol').acc.mean() * 100
    shv = [sc.get('window', np.nan), sc.get('block', np.nan), np.nan, np.nan, sc.get('loso', np.nan)]
    y = np.arange(len(labels))[::-1]
    floor = get(loc, 'L_train_base', 'floor')
    a1.axvline(floor, color=GRAY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    a1.text(floor + 0.8, y[-1] - 0.5, 'majority floor', color='#5c5c58', fontsize=6, va='center')
    for vals, col, mk, name, dy in ((deep, BLUE, 'o', 'Transformer', 0.22),
                                    (rfv, ORANGE, 's', 'Random forest', 0.0),
                                    (shv, AQUA, 'D', 'RF, shuffled labels', -0.22)):
        v = np.array(vals, float); ok = ~np.isnan(v)
        a1.scatter(v[ok], y[ok] + dy, s=22, color=col, marker=mk, edgecolor='white', linewidth=0.8, zorder=3, label=name)
        for xi, yi in zip(v[ok], y[ok] + dy):
            a1.text(xi + 1.2, yi, f'{xi:.1f}', fontsize=6, va='center', color=INK)
    a1.set_yticks(y); a1.set_yticklabels(labels)
    a1.set_xlim(30, 100); a1.set_xlabel('Accuracy (%)')
    a1.grid(axis='x', color='#ececea', lw=0.5); a1.set_axisbelow(True)
    a1.set_ylim(y[-1] - 0.8, y[0] + 1.0)
    a1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.5, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.1, frameon=True, framealpha=1, edgecolor='none', facecolor='white')
    a1.set_title('(a) Same data, different protocols', fontsize=7.5, loc='left', color=INK)

    # (b) new-driver data vs accuracy (held-out blocks of the test driver) ------------------------------
    rest_x, rest_y = [], []
    for b, tag in ((1, 'D_rest_base_b1'), (3, 'D_rest_base_b3'), (6, 'D_rest_base_b6')):
        if tag in kag.index:
            rest_x.append(10 * b); rest_y.append(get(kag, tag, 'eval_acc'))
    if 'A_rest_base' in kag.index:
        rest_x.append(105); rest_y.append(get(kag, 'A_rest_base', 'eval_acc'))
    ks = [1, 3, 6, 18]
    ftz = [get(kag, 'A_rest_base', f'ft{k}_acc') for k in ks]
    ft0 = [get(kag, 'A_train_base', f'ft{k}_acc') for k in ks]
    xs = [30 * k for k in ks]
    zc = get(kag, 'A_train_base', 'eval_acc')
    a2.axhline(zc, color=GRAY, lw=0.8, ls=(0, (3, 2)))
    a2.text(650, zc + 0.6, 'zero calibration', color='#5c5c58', fontsize=6, ha='right')
    series = ((rest_x, rest_y, BLUE, 'o', 'Unlabelled rest (Z)'),
              (xs, ftz, ORANGE, 's', 'Labelled, Z model'),
              (xs, ft0, AQUA, '^', 'Labelled, zero-cal. model'))
    for xv, yv, col, mk, name in series:
        if len(xv):
            a2.plot(xv, yv, color=col, lw=1.6, marker=mk, ms=4.5, mec='white', mew=0.7, label=name, zorder=3)
    a2.set_xscale('log'); a2.set_xticks([10, 30, 100, 300]); a2.set_xticklabels(['10 s', '30 s', '100 s', '300 s'])
    a2.set_xlim(8, 700); a2.set_xlabel('New-driver data used for calibration')
    a2.set_ylabel('Accuracy on held-out blocks (%)')
    a2.grid(axis='y', color='#ececea', lw=0.5); a2.set_axisbelow(True)
    a2.set_ylim(40, 70)
    a2.legend(loc='lower right', fontsize=6, handlelength=1.6, borderaxespad=0.2)
    a2.set_title('(b) New-driver calibration data vs accuracy', fontsize=7.5, loc='left', color=INK)
    fig.tight_layout(w_pad=1.2)
    out = (os.makedirs(os.path.join(R, 'paper'), exist_ok=True) or os.path.join(R, 'paper/fig_main.pdf'))
    fig.savefig(out); fig.savefig(out.replace('.pdf', '.png'), dpi=200)
    print('saved', out, '| deep', np.round(deep, 1), '| rf', np.round(rfv, 1), '| rest', rest_x, np.round(rest_y, 1),
          '| ftZ', np.round(ftz, 1), '| ft0', np.round(ft0, 1), '| zero-cal', round(zc, 1), '| shuffled', np.round(shv, 1))


if __name__ == '__main__':
    main()
