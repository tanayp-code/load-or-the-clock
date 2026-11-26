#!/usr/bin/env python3
"""Figure: validation of the trust check on simulated studies.
Top row, logistic regression (exp/results/trust/synth_lr.csv, 372 studies); bottom row, random forest
(synth_rf_share.csv: 102 studies without permutations, for the share; synth_rf.csv: 28 studies with 40 permutations,
for the flags). Left: estimated vs. true drift share; right: how often the check flags drift (R or T, each at .025).

Palette and style as make_fig.py (dataviz default slots; every series also has its own marker and a label).
usage: make_fig_trust.py -> paper/fig_trust.pdf
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
BLUE, ORANGE, AQUA, GRAY, INK = '#2a78d6', '#eb6834', '#1baf7a', '#8a8a85', '#2b2b2a'
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'axes.edgecolor': '#6b6b66', 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.color': '#4a4a46', 'ytick.color': '#4a4a46',
                     'axes.labelcolor': INK, 'legend.frameon': False, 'pdf.fonttype': 42})


def share_panel(ax, df, title, legend):
    ok = df[df.b > 0].dropna(subset=['share_true', 'share_tool'])
    for (order, c), col, mk, fill, lab in ((('fixed', 1.0), BLUE, 'o', True, 'fixed order'),
                                           (('random', 1.0), ORANGE, 's', True, 'random order'),
                                           (('fixed', 0.5), BLUE, 'o', False, 'fixed, rests drift half')):
        d = ok[(ok.order == order) & (ok.c == c)]
        ax.scatter(d.share_true, d.share_tool, s=7, marker=mk, linewidths=0.6,
                   facecolors=col if fill else 'none', edgecolors=col, alpha=0.75 if fill else 0.9, label=lab, zorder=3)
    lim = (-0.6, 1.25)
    ax.plot(lim, lim, color=GRAY, lw=0.8, ls='--', zorder=1)
    ax.set_xlim(lim); ax.set_ylim(-0.9, 1.45)
    ax.set_xlabel('True drift share'); ax.set_ylabel('Estimated drift share')
    ax.set_title(title, fontsize=7, color=INK)
    if legend:
        ax.legend(loc='lower right', fontsize=5.3, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.2)


def flag_panel(ax, df, title):
    nul = df[df.b == 0]; fx = df[(df.b > 0) & (df.order == 'fixed')]; rd = df[(df.b > 0) & (df.order == 'random')]
    flag = lambda d: float(((d.R_p < .025) | (d.T_p < .025)).mean())  # noqa: E731
    rows = [('Drift,\nfixed order', flag(fx), len(fx), BLUE), ('Drift,\nrandom order', flag(rd), len(rd), ORANGE),
            ('No drift', flag(nul), len(nul), GRAY)]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, n, col) in zip(y, rows):
        ax.barh(yi, 100 * v, height=0.55, color=col, zorder=2)
        ax.text(max(100 * v, 5) + 2.5, yi, f'{100 * v:.1f}%', va='center', fontsize=6, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([f'{r[0]}\n(n={r[2]})' for r in rows], fontsize=5.5, linespacing=0.95)
    ax.axvline(5, color=GRAY, lw=0.8, ls='--', zorder=1)
    ax.text(6, -0.75, '5%', fontsize=5.5, color=GRAY)
    ax.set_xlim(0, 118); ax.set_ylim(-0.9, len(rows) - 0.4)
    ax.set_xlabel('Studies flagged (%)')
    ax.set_title(title, fontsize=7, color=INK)


def main():
    rd = lambda f: pd.read_csv(os.path.join(R, 'exp/results/trust', f))  # noqa: E731
    lr, rf_share, rf = rd('synth_lr.csv'), rd('synth_rf_share.csv'), rd('synth_rf.csv')
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.55),
                            gridspec_kw={'width_ratios': [1, 0.82], 'wspace': 0.95, 'hspace': 0.62})
    share_panel(axs[0, 0], lr, '(a) Drift share, LR', legend=True)
    flag_panel(axs[0, 1], lr, '(b) Drift flagged, LR')
    share_panel(axs[1, 0], rf_share, '(c) Drift share, RF', legend=False)
    flag_panel(axs[1, 1], rf, '(d) Drift flagged, RF')
    out = (os.makedirs(os.path.join(R, 'paper'), exist_ok=True) or os.path.join(R, 'paper/fig_trust.pdf'))
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(out.replace('.pdf', '.png'), dpi=200, bbox_inches='tight', pad_inches=0.02)
    print('->', out)


if __name__ == '__main__':
    main()
