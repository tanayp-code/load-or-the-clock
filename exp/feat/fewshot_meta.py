#!/usr/bin/env python3
"""Few-shot calibration with a meta-learned (episodic prototypical) model on the 116 features (added 2026-11-16).

The paper's limitation: "few-shot methods built for new subjects (e.g., meta-learning) may beat our three
labelled-calibration methods". Here an MLP embedding is trained episodically on the training drivers so that class
prototypes built from ONE block per class of a driver classify that driver's OTHER blocks -- exactly the test-time
situation. The held-out driver gives the first k windows of its first block of each class (k = 18: 3 min per class);
every method is scored on the same remaining blocks (as rac.py's 'eval' subset).

Compared on the eval blocks (balanced accuracy, LOSO, 3 validation drivers per fold as everywhere else):
  rf_zero, rf_Z, lr_Z      label-free baselines (zero calibration; first-rest z-score)
  proto_feat               nearest class mean of the k support windows in standardised Z-feature space (no training)
  meta                     episodic prototypical network on Z-features (3 seeds), support = the k labelled windows
  meta_S                   the same pipeline on shuffled block labels (one shuffle): what block identity/time alone gives
usage: fewshot_meta.py [--k 18] [--episodes 1500] -> exp/results/feat/fewshot_meta.csv
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'trust'))
from feat import featurize, normalise  # noqa: E402
from trustcheck import shuffled_labels  # noqa: E402

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
torch.set_num_threads(2)


def support_eval(y, block, k):
    """First k windows of the first block of each class -> support; eval = the class's other blocks."""
    sup, ev = [], np.ones(len(y), bool)
    for c in np.unique(y):
        bl = sorted(np.unique(block[y == c]))
        pos = np.where(block == bl[0])[0]
        sup += list(pos[:k])
        if len(bl) > 1:
            ev[pos] = False
        else:
            ev[pos[:k]] = False
    return np.array(sup), ev


class Enc(nn.Module):
    def __init__(self, p, h=128, d=64, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(p, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, d))

    def forward(self, x):
        return self.net(x)


def proto_logits(zs, ys, zq, K):
    P = torch.stack([zs[ys == c].mean(0) for c in range(K)])
    return -torch.cdist(zq, P) ** 2


def episode_split(y, block, k, rng):
    """Training episode for one driver: a random block per class gives the first k windows as support; the query is
    every window of the driver's other blocks."""
    sup, used = [], []
    for c in np.unique(y):
        bl = np.unique(block[y == c]); b = rng.choice(bl); used.append(b)
        sup += list(np.where(block == b)[0][:k])
    q = np.where(~np.isin(block, used))[0]
    return np.array(sup), q


def train_meta(X, y, subj, block, tr_s, va_s, k, K, seed, episodes):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    enc = Enc(X.shape[1]); opt = torch.optim.Adam(enc.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    best, state = -1, None
    for ep in range(1, episodes + 1):
        enc.train(); s = rng.choice(tr_s); m = np.where(subj == s)[0]
        sp, q = episode_split(y[m], block[m], k, rng)
        if len(q) == 0 or len(np.unique(y[m][sp])) < K:
            continue
        zs, zq = enc(Xt[m[sp]]), enc(Xt[m[q]])
        loss = nn.functional.cross_entropy(proto_logits(zs, torch.as_tensor(y[m][sp]), zq, K), torch.as_tensor(y[m][q]))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 100 == 0:
            accs = [evaluate(enc, Xt, y, subj, block, v, k, K)[0] for v in va_s]
            if np.mean(accs) > best:
                best, state = np.mean(accs), {kk: vv.clone() for kk, vv in enc.state_dict().items()}
    enc.load_state_dict(state)
    return enc


def evaluate(enc, Xt, y, subj, block, s, k, K):
    enc.eval(); m = np.where(subj == s)[0]
    sp, ev = support_eval(y[m], block[m], k)
    with torch.no_grad():
        z = enc(Xt[m])
        pr = proto_logits(z[sp], torch.as_tensor(y[m][sp]), z, K).argmax(1).numpy()
    return balanced_accuracy_score(y[m][ev], pr[ev]), pr, ev


def run(Fz, Ft, y, subj, block, k, episodes, seeds, tag):
    K = len(np.unique(y)); rows = []
    S = np.unique(subj)
    for tp in S:
        others = S[S != tp]
        va = np.random.default_rng(1000 + int(tp)).choice(others, size=3, replace=False)
        tr_s = np.setdiff1d(others, va); trm = np.isin(subj, tr_s); te = subj == tp
        mu, sd = np.nanmean(Fz[trm], 0), np.nanstd(Fz[trm], 0) + 1e-6
        X = np.nan_to_num(np.clip((Fz - mu) / sd, -10, 10))
        sp, ev = support_eval(y[te], block[te], k)
        r = dict(tag=tag, subject=int(tp))
        # label-free baselines on the same eval blocks
        if tag == 'true':
            for nm, F_, clf in (('rf_zero', Ft, 'rf'), ('rf_Z', Fz, 'rf'), ('lr_Z', Fz, 'lr')):
                mu2, sd2 = np.nanmean(F_[trm], 0), np.nanstd(F_[trm], 0) + 1e-6
                Xb = np.nan_to_num(np.clip((F_ - mu2) / sd2, -10, 10))
                m_ = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=2, random_state=0) if clf == 'rf' else \
                    LogisticRegression(C=0.1, max_iter=3000)
                pr = m_.fit(Xb[trm], y[trm]).predict(Xb[te])
                r[nm] = balanced_accuracy_score(y[te][ev], pr[ev])
            Xte = X[te]; P = np.stack([Xte[sp][y[te][sp] == c].mean(0) for c in range(K)])
            pr = ((Xte[:, None, :] - P[None]) ** 2).sum(-1).argmin(1)
            r['proto_feat'] = balanced_accuracy_score(y[te][ev], pr[ev])
        Xt = torch.as_tensor(X, dtype=torch.float32); accs = []
        for sd_ in seeds:
            enc = train_meta(X, y, subj, block, tr_s, va, k, K, sd_ * 1000 + int(tp), episodes)
            accs.append(evaluate(enc, Xt, y, subj, block, tp, k, K)[0])
        r['meta'] = float(np.mean(accs))
        rows.append(r)
        print(tag, tp, {kk: round(v, 3) for kk, v in r.items() if isinstance(v, float)}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=18); ap.add_argument('--episodes', type=int, default=1500)
    ap.add_argument('--out', default=os.path.join(R_, 'exp/results/feat/fewshot_meta.csv'))
    a = ap.parse_args(); t0 = time.time()
    d = dict(np.load(os.path.join(R_, 'data_built/cldrive_common.npz'), allow_pickle=False))
    ms = [str(m) for m in d['modality']]; fs = float(d['fs'])
    Ft, names = featurize(d['X'], ms, fs); Fr, _ = featurize(d['R'], ms, fs)
    eda = names.index('mean_3')
    Fz = normalise(Ft, Fr, d, 'rest', eda)
    y, subj, block = d['y'].astype(int), d['subject'], d['block']
    rows = run(Fz, Ft, y, subj, block, a.k, a.episodes, [0, 1, 2], 'true')
    ys = shuffled_labels(y, subj, block, 0)                       # S control: block labels permuted per driver
    bound = []                                                    # a perfect load decoder scored on shuffled labels
    for tp in np.unique(subj):
        te = subj == tp; _, ev = support_eval(ys[te], block[te], a.k)
        bound.append(balanced_accuracy_score(ys[te][ev], y[te][ev]))
    rs = run(Fz, Ft, ys, subj, block, a.k, a.episodes, [0], 'shuffled')
    df = pd.DataFrame(rows).merge(pd.DataFrame(rs)[['subject', 'meta']].rename(columns={'meta': 'meta_S'}), on='subject')
    df['bound_S'] = bound
    df.to_csv(a.out, index=False)
    print((df.drop(columns=['tag', 'subject']).mean() * 100).round(1).to_string())
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
