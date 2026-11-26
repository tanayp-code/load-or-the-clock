#!/usr/bin/env python3
"""Shuffled block-label control: replace the load label by a label that is constant within each block but unrelated to
load (and, on CL-Drive, to session time): within every driver (CL-Drive) or session (COG-BCI) the true block labels are
randomly permuted across blocks (CL-Drive: 9 scenario blocks; COG-BCI: the three contiguous 0/1/2-back chunks).
Whatever a protocol 'decodes' from such labels is block identity, not load. Features/classifiers from feat.py.

Protocols: window = random 5-fold over windows; block = held-out blocks of seen drivers (fold j = j-th block of each
class); loso = leave one driver (person) out with 3 validation drivers.
usage: shuffle_control.py -> exp/results/feat/feat_shuffle_control.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import featurize, fit, folds  # noqa: E402

R = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


def shuffled_labels(y, unit, chunk, seed):
    """Permute the label among the chunks of every unit (driver or session); labels stay constant within a chunk."""
    rng = np.random.default_rng(seed); out = y.copy()
    for u in np.unique(unit):
        ch = np.unique(chunk[unit == u])
        lab = np.array([y[(unit == u) & (chunk == c)][0] for c in ch])
        perm = rng.permutation(lab)
        for c, l in zip(ch, perm):
            out[(unit == u) & (chunk == c)] = l
    return out


def evaluate(F, y, d, protocols, clfs, tag, n_val=3):
    rows = []
    for protocol in protocols:
        for clf in clfs:
            for tp, tr, va, te in folds(d, y, protocol, n_val):
                m = fit(clf, F[tr], y[tr], F[va], y[va]); pr = m.predict(F[te])
                rows.append(dict(setting=tag, protocol=protocol, clf=clf, fold=tp, acc=float((pr == y[te]).mean())))
    return rows


def main():
    rows = []
    # CL-Drive: chunk = scenario block, unit = driver
    d = dict(np.load(os.path.join(R, 'data_built/cldrive_common.npz'), allow_pickle=False))
    mods = [str(m) for m in d['modality']]
    F, _ = featurize(d['X'], mods, float(d['fs'])); y = d['y'].astype(int)
    rows += evaluate(F, y, d, ('window', 'block', 'loso'), ('rf',), 'CL-Drive true')
    for s in range(3):
        ys = shuffled_labels(y, d['subject'], d['block'], s)
        rows += evaluate(F, ys, d, ('window', 'block', 'loso'), ('rf',), f'CL-Drive shuffled{s}')
    # COG-BCI: chunk = the three contiguous blocks of one level within a session, unit = session; LOSO over persons
    c = dict(np.load(os.path.join(R, 'data_built/cogbci_rest_windows.npz'), allow_pickle=False))
    Fc, _ = featurize(c['X'], [str(m) for m in c['modality']], float(c['fs'])); yc = c['y'].astype(int)
    unit = c['subject'] * 10 + c['session']; chunk = unit * 10 + yc
    dc = {'subject': c['subject'], 'block': c['block']}
    rows += evaluate(Fc, yc, dc, ('window', 'block', 'loso'), ('rf',), 'COG-BCI true')
    for s in range(3):
        ys = shuffled_labels(yc, unit, chunk, s)
        rows += evaluate(Fc, ys, dc, ('window', 'block', 'loso'), ('rf',), f'COG-BCI shuffled{s}')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, 'exp/results/feat/feat_shuffle_control.csv'), index=False)
    df['label'] = np.where(df.setting.str.contains('shuffled'), 'shuffled', 'true')
    df['data'] = df.setting.str.split().str[0]
    print((df.groupby(['data', 'label', 'protocol']).acc.mean() * 100).round(1).unstack('protocol')[['window', 'block', 'loso']])


if __name__ == '__main__':
    main()
