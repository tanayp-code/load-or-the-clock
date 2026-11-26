#!/usr/bin/env python3
"""Negative-control datasets: decode the upcoming scenario's load class from REST windows only.

No task is performed during a rest, so above-chance LOSO decoding of the next scenario's class from rest
windows means the signals carry session-level drift / time-on-task / carry-over information that is
confounded with the (fixed, ascending) scenario order -- information a task-window model can exploit too.

restonly_all : X = every rest window (levels 1-9), labelled with the class of the scenario it precedes.
               Use with --norm train (no per-driver statistics).
restonly_l2  : X = rest windows of all rests except the driver's first rest; R = the first rest.
               Use with --norm rest: decodes drift relative to the session-start rest.
"""
import os
import numpy as np

SRC = os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_built/cldrive_common.npz')
OUT = os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_built/kaggle_restonly')


def main():
    d = np.load(SRC)
    R, rs, rb, ro, rt = d['R'], d['r_subject'], d['r_block'], d['r_order'], d['r_t']
    lvl = rb % 10
    y = np.where(lvl <= 3, 0, np.where(lvl <= 6, 1, 2)).astype(np.int64)
    common = dict(channels=d['channels'], modality=d['modality'], fs=d['fs'], win_s=d['win_s'], classes=d['classes'])
    os.makedirs(OUT, exist_ok=True)
    # all rests, no anchors needed (R is a dummy copy of the first rest so the loader works)
    first = np.zeros(len(rs), bool)
    for s in np.unique(rs):
        m = rs == s
        first |= m & (ro == ro[m].min())
    np.savez_compressed(os.path.join(OUT, 'cldrive_restonly_all.npz'), X=R, y=y, ycont=lvl.astype(np.float32),
                        subject=rs, block=rb, t=(rt - rt.min()).astype(np.float32),
                        R=R[first], r_subject=rs[first], r_order=np.zeros(first.sum(), np.int64), r_t=rt[first],
                        notes=np.array('rest-only negative control, all rests'), **common)
    keep = ~first
    np.savez_compressed(os.path.join(OUT, 'cldrive_restonly_l2.npz'), X=R[keep], y=y[keep], ycont=lvl[keep].astype(np.float32),
                        subject=rs[keep], block=rb[keep], t=(rt[keep] - rt.min()).astype(np.float32),
                        R=R[first], r_subject=rs[first], r_order=np.zeros(first.sum(), np.int64), r_t=rt[first],
                        notes=np.array('rest-only negative control, rests after the first; R = first rest'), **common)
    for name, m in (('all', np.ones(len(y), bool)), ('l2', keep)):
        print(name, 'windows', m.sum(), 'class counts', np.bincount(y[m]))


if __name__ == '__main__':
    main()
