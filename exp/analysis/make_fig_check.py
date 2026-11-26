#!/usr/bin/env python3
"""Figure: schematic of the four trust-check tests (D, S, R, T) on one fixed-order session.

Load classes use one blue ramp (light = low, dark = high), rests are gray; every block also carries a letter, so the
figure reads without colour. Style as make_fig.py / make_fig_trust.py.
usage: make_fig_check.py -> paper/fig_check.pdf (+ .png preview)
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, FancyArrowPatch  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
INK, MUTED, GRAY, EDGE = '#2b2b2a', '#6b6b66', '#8a8a85', '#c9c9c4'
CLS = {0: ('#c4dbf6', 'L', INK), 1: ('#6fa6e8', 'M', INK), 2: ('#1f5fae', 'H', 'white')}
REST = '#dcdcd8'
DASH = (0, (2, 1.5))
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})

ORDER = [0, 0, 1, 1, 2, 2]            # fixed ascending order, two blocks per class (CL-Drive: three)
SHUF = [1, 2, 0, 2, 0, 1]             # one permutation of the same six labels
RW, BW = 0.45, 1.25                   # widths of a rest and a task block (data units)
H = 0.62                              # strip height


def unused(ax, x, y, w):
    ax.add_patch(Rectangle((x + 0.02, y + 0.03), w - 0.04, H - 0.06, fc='white', ec=EDGE, lw=0.6, ls=DASH))


def strip(ax, x0, y, labels, rest_cls=None, task_mode='class', rest_mode='plain', rw=RW, bw=BW):
    """Rest/block pairs from x0; the first rest is the calibration rest. task_mode: 'class' | 'blank';
    rest_mode: 'plain' (gray) | 'class' (coloured by the adjacent block; calibration rest stays gray) | 'blank'."""
    x = x0
    for j, lab in enumerate(labels):
        if rest_mode == 'blank':
            unused(ax, x, y, rw)
        elif rest_mode == 'class' and j > 0:
            col, let, tc = CLS[rest_cls[j]]
            ax.add_patch(Rectangle((x, y), rw, H, fc=col, ec='white', lw=0.8))
            ax.text(x + rw / 2, y + H / 2, let, ha='center', va='center', fontsize=5.5, color=tc)
        else:
            ax.add_patch(Rectangle((x, y), rw, H, fc=REST, ec='white', lw=0.8))
            ax.text(x + rw / 2, y + H / 2, 'c' if j == 0 else 'r', ha='center', va='center', fontsize=5.5,
                    color=MUTED, style='italic')
        x += rw
        if task_mode == 'class':
            col, let, tc = CLS[lab]
            ax.add_patch(Rectangle((x, y), bw, H, fc=col, ec='white', lw=0.8))
            ax.text(x + bw / 2, y + H / 2, let, ha='center', va='center', fontsize=6.5, color=tc)
        else:
            unused(ax, x, y, bw)
        x += bw
    return x


def main():
    fig, ax = plt.subplots(figsize=(7.16, 2.35))
    X0 = 1.75                                               # strips start here; the left column holds the headings
    ax.set_xlim(-3.05, 20.75); ax.set_ylim(-0.62, 4.6); ax.axis('off')
    rows = [3.55, 2.5, 1.45, 0.3]
    heads = ['(D) Design', '(S) Shuffled labels', '(R) Rest-only', '(T) Drift-only']
    subs = ['does the class follow\nthe position?', 'same pipeline, block\nlabels permuted',
            'rests labelled with\nthe adjacent block', 'a model of the rests,\napplied to the task']
    for y, h, s in zip(rows, heads, subs):
        ax.text(-3.0, y + H - 0.02, h, ha='left', va='top', fontsize=7.6, color=INK, weight='bold')
        ax.text(-3.0, y + H - 0.30, s, ha='left', va='top', fontsize=6.2, color=MUTED, linespacing=1.05)
    end = strip(ax, X0, rows[0], ORDER)
    ax.annotate('', xy=(end + 0.05, rows[0] - 0.14), xytext=(X0, rows[0] - 0.14),
                arrowprops=dict(arrowstyle='-|>', color=GRAY, lw=0.6, mutation_scale=6))
    ax.text(end + 0.15, rows[0] - 0.14, 'time', ha='left', va='center', fontsize=6.1, color=GRAY)
    for k, nm in enumerate(['early', 'middle', 'late']):
        x0 = X0 + k * 2 * (RW + BW)
        ax.text(x0 + RW + BW + RW / 2, rows[0] - 0.32, nm, ha='center', va='center', fontsize=6.1, color=MUTED)
    strip(ax, X0, rows[1], SHUF)
    strip(ax, X0, rows[2], ORDER, rest_cls=ORDER, task_mode='blank', rest_mode='class')
    # T: training subjects' rests (labelled) -> held-out subject's task windows
    xa = strip(ax, X0, rows[3], ORDER, rest_cls=ORDER, task_mode='blank', rest_mode='class', rw=0.45, bw=0.27)
    ax.text((X0 + xa) / 2, rows[3] - 0.07, 'training subjects:\nrests only', ha='center', va='top', fontsize=6.1, linespacing=1.0,
            color=MUTED)
    ax.add_patch(FancyArrowPatch((xa + 0.15, rows[3] + H / 2), (xa + 1.0, rows[3] + H / 2), arrowstyle='-|>',
                                 mutation_scale=7, lw=0.8, color=INK))
    ax.text(xa + 0.575, rows[3] + H + 0.13, 'train', ha='center', va='center', fontsize=6.1, color=MUTED)
    xb0 = xa + 1.15
    xb = strip(ax, xb0, rows[3], ORDER, rest_mode='blank', rw=0.16, bw=0.62)
    ax.text((xb0 + xb) / 2, rows[3] - 0.07, 'held-out subject:\ntask windows', ha='center', va='top', linespacing=1.0,
            fontsize=6.1, color=MUTED)
    notes = ["class vs. position bin: Cramér's $V$ (here $V=1$)",
             "rerun: accuracy $M_S$; above the load-only bound $b$\nit is block identity, $s_S=(M_S-b)/(M-b)$",
             "LOSO on rests: accuracy $R$; above chance, the\nlabel is predictable without any task",
             "balanced accuracy $T$; drift share\n$s_T=(T-1/K)/(M-1/K)$"]
    for y, t in zip(rows, notes):
        ax.text(13.0, y + H / 2, t, ha='left', va='center', fontsize=6.9, color=INK, linespacing=1.2)
    # legend, placed entry by entry from the rendered text widths (no overlaps)
    ly = 4.36
    items = [(CLS[0][0], 'L: low load'), (CLS[1][0], 'M: medium load'), (CLS[2][0], 'H: high load'),
             (REST, 'r: rest (no task)'), (REST, 'c: calibration rest'), (None, 'dashed: not used')]
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    lx = X0
    for col, nm in items:
        if col is None:
            ax.add_patch(Rectangle((lx, ly), 0.42, 0.2, fc='white', ec=GRAY, lw=0.8, ls=(0, (1.5, 1)), zorder=5, clip_on=False))
        else:
            ax.add_patch(Rectangle((lx, ly), 0.42, 0.2, fc=col, ec='none'))
        t = ax.text(lx + 0.55, ly + 0.1, nm, ha='left', va='center', fontsize=6.3, color=INK)
        bb = t.get_window_extent(renderer=rend)
        lx = inv.transform((bb.x1, 0))[0] + 0.6
    out = (os.makedirs(os.path.join(R, 'paper'), exist_ok=True) or os.path.join(R, 'paper/fig_check.pdf'))
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(out.replace('.pdf', '.png'), dpi=220, bbox_inches='tight', pad_inches=0.02)
    print('->', out)


if __name__ == '__main__':
    main()
