#!/usr/bin/env python3
"""Paper figure for virtual counterbalancing (paper/fig_fix.pdf), from exp/results/feat/counterbalance_*.csv and
counterbalance_synth2.csv. (a) CL-Drive random forest with Z: accuracy as recorded and with the clock scrambled;
(b) its labels for the held-out drivers' rests; (c) true clock share in the simulated studies (random forest).
usage: <venv python> exp/analysis/make_fig_fix.py"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))); F = os.path.join(R, 'exp/results/feat')
GRAY, PLA, BLUE, ORANGE, INK = '#7a7a75', '#c9c9c4', '#2a78d6', '#eb6834', '#1a1a1a'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'legend.frameon': False})


def load(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(F, pat))):
        d = pd.read_csv(f)
        if 'arm' not in d:
            d['arm'] = np.where(d['aug'], 'cb', 'plain'); d['seed'] = 0
        out.append(d)
    return pd.concat(out, ignore_index=True)


df = pd.concat([load('counterbalance_cldrive_true_s[0-9].csv'), load('counterbalance_cldrive_true_placebo_s[0-9].csv')])
df = df[df.clf == 'rf']
ARMS = [('plain', 'normal', GRAY), ('placebo', 'placebo', PLA), ('cb', 'fix', BLUE)]
fig = plt.figure(figsize=(7.16, 2.35))
ax1 = fig.add_axes([0.06, 0.2, 0.3, 0.68]); ax2 = fig.add_axes([0.44, 0.2, 0.13, 0.68]); ax3 = fig.add_axes([0.73, 0.2, 0.26, 0.68])
for i, (arm, name, col) in enumerate(ARMS):
    by = df[df.arm == arm].groupby('seed')[['M', 'M_swap', 'R_model']].mean() * 100
    for k, (c, hatch) in enumerate((('M', None), ('M_swap', '////'))):
        ax1.bar(i * 2.6 + k, by[c].mean(), 0.9, color=col, alpha=1 if k == 0 else 0.5, hatch=hatch,
                edgecolor=col if arm != 'placebo' else '#9a9a95', yerr=by[c].std(), capsize=2, ecolor=INK, lw=0.5)
        ax1.text(i * 2.6 + k, by[c].mean() + by[c].std() + 1.5, f'{by[c].mean():.1f}', ha='center', fontsize=6.5)
    ax2.bar(i, by.R_model.mean(), 0.75, color=col, yerr=by.R_model.std(), capsize=2, ecolor=INK,
            hatch='////' if arm == 'placebo' else None, edgecolor=col if arm != 'placebo' else '#9a9a95', lw=0.5)
    ax2.text(i, by.R_model.mean() + by.R_model.std() + 1.0, f'{by.R_model.mean():.1f}', ha='center', fontsize=6.5)
ax1.set_xticks([0.5, 3.1, 5.7]); ax1.set_xticklabels([a[1] for a in ARMS]); ax1.set_ylim(0, 90)
ax1.axhline(100 / 3, color=ORANGE, ls='--', lw=0.7); ax1.set_ylabel('balanced accuracy (%)')
ax1.set_title('(a) as recorded (solid), clock scrambled (hatched)', fontsize=7.5, loc='left')
ax2.set_xticks(range(3)); ax2.set_xticklabels([a[1] for a in ARMS], rotation=30); ax2.set_ylim(0, 50)
ax2.axhline(100 / 3, color=ORANGE, ls='--', lw=0.7); ax2.set_title('(b) rest test', fontsize=8, loc='left')
s = pd.read_csv(os.path.join(F, 'counterbalance_synth2.csv')); s = s[(s.b > 0) & (s.clf == 'rf')]
SC = [('base', 1.0, 'like task'), ('sat', 1.0, 'saturating'), ('accel', 1.0, 'accelerating'), ('heavy', 1.0, 'heavy tails'),
      ('small', 1.0, '10 subjects'), ('walk', 1.0, 'random walk'), ('carry', 1.0, 'carry-over'),
      ('base', 0.5, 'half drift'), ('rot', 1.0, 'rotated')]
for i, (scn, c, name) in enumerate(SC):
    y = len(SC) - 1 - i
    for arm, nm, col in ARMS:
        d = s[(s.scn == scn) & (s.c == c) & (s.arm == arm)]
        sh = (d.M0.mean() - 1 / 3) / (d.M.mean() - 1 / 3) * 100
        ax3.plot(sh, y, {'plain': 'o', 'placebo': 'D', 'cb': 's'}[arm], color=col if arm != 'placebo' else '#9a9a95',
                 mfc=col if arm != 'placebo' else 'white', ms=4.5, mew=0.9)
ax3.axhline(1.5, color='#b5b5b0', lw=0.6); ax3.axvline(0, color=GRAY, lw=0.6)
ax3.set_yticks(range(len(SC))); ax3.set_yticklabels([n for _, _, n in SC][::-1], fontsize=7)
ax3.set_xlim(-25, 70); ax3.set_xlabel('true clock share (%)'); ax3.tick_params(axis='y', length=0)
ax3.set_title('(c) simulations: true clock share', fontsize=8, loc='left')
for ax in (ax1, ax2):
    ax.tick_params(axis='x', length=0)
fig.savefig((os.makedirs(os.path.join(R, 'paper'), exist_ok=True) or os.path.join(R, 'paper/fig_fix.pdf'))); fig.savefig(os.path.join(R, 'paper/fig_fix.png'), dpi=200)
print('-> paper/fig_fix.pdf')
