#!/usr/bin/env python3
"""
Rest-Anchored Calibration (RAC): honest leave-one-subject-out runner (Claude, 2026-11-08).

Input: a common-format npz (exp/data/README.md): task windows X (N,C,T) with y, ycont, subject, block, t,
and rest windows R (M,C,T) with r_subject, r_order (0 = the first rest of the session = calibration rest),
optionally r_block (the block a rest precedes).

Per-subject normalisation (--norm), always followed by a global z-score fit on the training subjects:
  train     zero calibration (no per-subject statistics)
  rest      label-free, causal: per-channel mean/std of the subject's first rest (first --budget windows)
  scenario  label-free, causal: each block z-scored with the rest recorded right before it (needs r_block)
  session   TRANSDUCTIVE reference: mean/std of the subject's whole task session (uses future data)
  calm      TRANSDUCTIVE reference (PAS-Net-like): median / 1.4826*MAD over the subject's calmest windows
Model (--model):
  base      encoder -> head
  anchor    the rest windows go through the same encoder; the head sees [h, h - h_rest]
  film      FiLM on the embedding from the subject's raw rest statistics (Law of Initial Values)
  both      anchor + film
--jitter    training subjects get their statistics/anchors from a random rest recording and a random
            contiguous run of its windows (test subjects always use the first rest).
Selection: the epoch with the best macro-F1 on --n_val validation subjects drawn from the training subjects.
Add-ons scored on the same trained models: seed ensemble, causal smoothing over the last k windows,
AdaBN (transductive), and labelled head fine-tuning with k windows per class (--ft).
"""
import os
import sys
import glob
import time
import json
import copy
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from sklearn.metrics import f1_score
from scipy.stats import pearsonr


# ----------------------------------------------------------------------------------------------- model
class Stem(nn.Module):
    """Per-modality 1D-CNN tokenizer (same layout as the project's MultimodalDriverTransformer stem)."""
    def __init__(self, cin, d, ntok, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, d // 2, 7, 2, 3), nn.BatchNorm1d(d // 2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(d // 2, d, 5, 2, 2), nn.BatchNorm1d(d), nn.GELU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(ntok), nn.Dropout(p))

    def forward(self, x):
        return self.net(x).transpose(1, 2)


def sinusoid(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe[None]


class Encoder(nn.Module):
    """Modality stems -> intra-modality transformer -> cross-modal transformer with a CLS token."""
    def __init__(self, groups, d=64, nhead=4, p=0.2, ntok=25, ff=128, n_intra=1, n_cross=2):
        super().__init__()
        self.slices = [sl for _, sl in groups]
        self.stems = nn.ModuleList([Stem(sl[1] - sl[0], d, ntok, p) for _, sl in groups])
        self.register_buffer('pe', sinusoid(ntok, d))
        self.mod_emb = nn.Embedding(len(groups), d)
        layer = lambda: nn.TransformerEncoderLayer(d, nhead, ff, p, activation='gelu', batch_first=True)
        self.intra = nn.ModuleList([nn.TransformerEncoder(layer(), n_intra, enable_nested_tensor=False) for _ in groups])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.cross = nn.TransformerEncoder(layer(), n_cross, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        toks = []
        for g, (a, b) in enumerate(self.slices):
            t = self.stems[g](x[:, a:b]) + self.pe + self.mod_emb.weight[g]
            toks.append(self.intra[g](t))
        z = torch.cat([self.cls.expand(len(x), -1, -1)] + toks, 1)
        return self.norm(self.cross(z)[:, 0])


class TCNBlock(nn.Module):
    """Bottleneck TCN residual block (Lee et al. 2026, Fig. 2a): 1x1 conv, dilated conv (k=3), 1x1 conv, BN + ReLU."""
    def __init__(self, c, dil):
        super().__init__()
        m = max(c // 2, 4)
        self.net = nn.Sequential(nn.Conv1d(c, m, 1), nn.BatchNorm1d(m), nn.ReLU(),
                                 nn.Conv1d(m, m, 3, padding=dil, dilation=dil), nn.BatchNorm1d(m), nn.ReLU(),
                                 nn.Conv1d(m, c, 1), nn.BatchNorm1d(c))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class PreActRes(nn.Module):
    """Pre-activation residual block with three BN-ReLU-conv (k=3) sets (Lee et al. 2026, Fig. 2b)."""
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(*[m for _ in range(3) for m in (nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, c, 3, padding=1))])

    def forward(self, x):
        return x + self.net(x)


class ECA(nn.Module):
    """Efficient channel attention (k = 3)."""
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(x.mean(2, keepdim=True).transpose(1, 2))).transpose(1, 2)


class LeeEncoder(nn.Module):
    """Re-implementation of Lee et al. 2026 (IEEE Access 14:165533): per modality a stem to 16 maps, three TCN
    bottleneck blocks (dilation 2^i) and six pre-activation residual blocks (k = 3); adaptive average pooling to the
    shortest length, ECA per modality, concatenation, two TCN bottleneck blocks with 64 channels, ECA, global average
    pooling and two fully connected layers with 64 units. Unstated details (bottleneck width c/2, dilations 1,2,4,
    a 1x1 projection 48->64 before fusion, dropout 0.2) are our choices."""
    def __init__(self, groups, fmap=16, d=64, p=0.2):
        super().__init__()
        self.slices = [sl for _, sl in groups]
        branch = lambda cin: nn.Sequential(nn.Conv1d(cin, fmap, 3, padding=1), nn.BatchNorm1d(fmap), nn.ReLU(),  # noqa: E731
                                           *[TCNBlock(fmap, 2 ** i) for i in range(3)], *[PreActRes(fmap) for _ in range(6)])
        self.branches = nn.ModuleList([branch(b - a) for a, b in self.slices])
        self.ecas = nn.ModuleList([ECA() for _ in self.slices])
        self.fuse = nn.Sequential(nn.Conv1d(fmap * len(self.slices), d, 1), nn.BatchNorm1d(d), nn.ReLU(),
                                  TCNBlock(d, 1), TCNBlock(d, 2), ECA())
        self.fc = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, d), nn.ReLU())

    def forward(self, x):
        feats = [br(x[:, a:b]) for br, (a, b) in zip(self.branches, self.slices)]
        L = min(f.shape[-1] for f in feats)
        feats = [eca(F.adaptive_avg_pool1d(f, L)) for eca, f in zip(self.ecas, feats)]
        return self.fc(self.fuse(torch.cat(feats, 1)).mean(-1))


def augment_lee(x, fs):
    """Lee et al. 2026 augmentation: per window one of Gaussian noise (SD 0.02), time warping (factor 0.9-1.1) or
    amplitude scaling (0.8-1.2); then, with p = 0.25, low-frequency masking of a random band (0, f_c], f_c ~ U(0.1, 2) Hz."""
    B, C, T = x.shape
    choice = torch.randint(0, 3, (B,), device=x.device)
    out = x.clone()
    m = choice == 0
    if m.any():
        out[m] = x[m] + 0.02 * torch.randn_like(x[m])
    m = choice == 2
    if m.any():
        out[m] = x[m] * (0.8 + 0.4 * torch.rand(int(m.sum()), 1, 1, device=x.device))
    for i in torch.where(choice == 1)[0].tolist():
        L = max(2, int(round(T * (0.9 + 0.2 * float(torch.rand(1))))))
        w = F.interpolate(x[i:i + 1], size=L, mode='linear', align_corners=False)
        out[i] = w[0, :, :T] if L >= T else F.pad(w, (0, T - L), mode='replicate')[0]
    lm = torch.rand(B, device=x.device) < 0.25
    if lm.any():
        Xf = torch.fft.rfft(out[lm], dim=-1)
        fr = torch.fft.rfftfreq(T, d=1.0 / fs).to(x.device)
        fc = 0.1 + 1.9 * torch.rand(int(lm.sum()), 1, 1, device=x.device)
        Xf = Xf.masked_fill((fr[None, None, :] > 0) & (fr[None, None, :] <= fc), 0)
        out[lm] = torch.fft.irfft(Xf, n=T, dim=-1)
    return out


class RACNet(nn.Module):
    def __init__(self, groups, ncls, anchor=False, film=False, n_stats=0, d=64, p=0.2, arch='transformer'):
        super().__init__()
        self.enc = LeeEncoder(groups, d=d, p=p) if arch == 'lee' else Encoder(groups, d=d, p=p)
        self.anchor, self.use_film = anchor, film
        if film:
            self.film = nn.Sequential(nn.Dropout(0.2), nn.Linear(n_stats, 32), nn.GELU(), nn.Linear(32, 2 * d))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)   # starts as identity
        hin = 2 * d if anchor else d
        self.cls = nn.Linear(hin, ncls) if arch == 'lee' else nn.Sequential(nn.Linear(hin, 32), nn.GELU(), nn.Dropout(p), nn.Linear(32, ncls))
        self.reg = nn.Sequential(nn.Linear(hin, 16), nn.GELU(), nn.Linear(16, 1))

    def modulate(self, h, f):
        if not self.use_film:
            return h
        g, b = self.film(f).chunk(2, -1)
        return h * (1 + g) + b

    def features(self, h, hA):
        return torch.cat([h, h - hA], -1) if self.anchor else h

    def head(self, z):
        return self.cls(z), self.reg(z).squeeze(-1)


# ----------------------------------------------------------------------------------------------- utils
def find(name):
    for root in [os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_built'), '.', '/kaggle/input']:
        hits = glob.glob(os.path.join(root, '**', name), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


def pearson_loss(p, t):
    vp, vt = p - p.mean(), t - t.mean()
    return 1 - (vp * vt).sum() / (torch.sqrt((vp ** 2).sum() + 1e-8) * torch.sqrt((vt ** 2).sum() + 1e-8))


def metrics(y, pred, K, yc=None, pc=None):
    rec = [float((pred[y == k] == k).mean()) if (y == k).any() else np.nan for k in range(K)]
    out = {'acc': float((pred == y).mean()),
           'f1': float(f1_score(y, pred, average='macro', labels=list(range(K)), zero_division=0)),
           'bacc': float(np.nanmean(rec))}
    out.update({f'rec{k}': rec[k] for k in range(K)})
    if yc is not None and pc is not None and np.std(pc) > 1e-6 and np.std(yc) > 1e-6:
        out['r'] = float(pearsonr(pc, yc)[0])
    return out


def smooth(arr, blocks, k):
    """Causal moving average over the last k rows within each block (rows of a block are in time order)."""
    if k <= 1:
        return arr
    out = np.empty_like(arr)
    for b in np.unique(blocks):
        ii = np.where(blocks == b)[0]
        c = np.cumsum(arr[ii], axis=0)
        for j in range(len(ii)):
            lo = j - k
            out[ii[j]] = (c[j] - (c[lo] if lo >= 0 else 0)) / min(j + 1, k)
    return out


# ----------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, path, mods, label, dev):
        d = np.load(path, allow_pickle=False)
        modality = [str(m) for m in d['modality']]
        keep = [i for i, m in enumerate(modality) if m in mods]
        order = sorted(keep, key=lambda i: (mods.index(modality[i]), i))      # contiguous groups in --mods order
        self.groups, start = [], 0
        for m in mods:
            n = sum(1 for i in order if modality[i] == m)
            if n:
                self.groups.append((m, (start, start + n))); start += n
        self.C = len(order)
        self.X = torch.as_tensor(d['X'][:, order].astype(np.float32), device=dev)
        self.R = torch.as_tensor(d['R'][:, order].astype(np.float32), device=dev)
        self.subject = d['subject'].astype(np.int64); self.block = d['block'].astype(np.int64)
        self.t = d['t'].astype(np.float32)
        if label in ('selfreport', 'selfreport2'):          # 9-point self-report: ternary 1-3/4-6/7-9 or binary >= 5
            yc = d['y_selfreport'].astype(np.float32); v = np.rint(yc)
            self.y = (np.where(v <= 3, 0, np.where(v <= 6, 1, 2)) if label == 'selfreport' else (v >= 5)).astype(np.int64)
            self.ycont = yc
        else:
            self.y = d['y'].astype(np.int64); self.ycont = d['ycont'].astype(np.float32)
        self.K = int(self.y.max()) + 1
        self.r_subject = d['r_subject'].astype(np.int64); self.r_order = d['r_order'].astype(np.int64)
        self.r_block = d['r_block'].astype(np.int64) if 'r_block' in d.files else np.full(len(self.r_subject), -1)
        self.r_t = d['r_t'].astype(np.float32) if 'r_t' in d.files else np.zeros(len(self.r_subject), np.float32)
        self.win_s = float(d['win_s']); self.fs = float(d['fs'])
        self.eda = [i for i, k in enumerate(order) if modality[k] == 'eda']
        self.subjects = np.unique(self.subject)
        # rest recordings per subject: list of window-index arrays in time order, first rest first
        self.rests = {}
        for s in self.subjects:
            ii = np.where(self.r_subject == s)[0]
            recs = []
            for o in np.unique(self.r_order[ii]):
                jj = ii[self.r_order[ii] == o]
                recs.append(jj)       # windows already stored in time order
            self.rests[int(s)] = recs


def stats(x):
    """Per-channel mean and std over windows and time: x (n, C, T)."""
    return x.mean((0, 2)), x.std((0, 2))


def subject_params(D, norm, budget, sd_floor):
    """Per-window (mu, sd) for the deterministic normalisation of all task windows (N,C) + per-subject rest stats."""
    N, C = len(D.y), D.C
    mu = torch.zeros(N, C, device=D.X.device); sd = torch.ones(N, C, device=D.X.device)
    first = {}
    for s in D.subjects:
        s = int(s)
        recs = D.rests.get(s, [])
        if recs:
            w = recs[0][:budget] if budget > 0 else recs[0]
            first[s] = stats(D.R[torch.as_tensor(w, device=D.X.device)]) + (w,)
        m = torch.as_tensor(D.subject == s, device=D.X.device)
        if norm == 'rest':
            mu[m], sd[m] = first[s][0], first[s][1]
        elif norm == 'scenario':
            for b in np.unique(D.block[D.subject == s]):
                jj = np.where(D.r_block == b)[0]
                mb = torch.as_tensor(D.block == b, device=D.X.device)
                if len(jj):
                    mu[mb], sd[mb] = stats(D.R[torch.as_tensor(jj, device=D.X.device)])
                else:                                                   # no rest before this block: first rest
                    mu[mb], sd[mb] = first[s][0], first[s][1]
        elif norm == 'session':
            mu[m], sd[m] = stats(D.X[m])
        elif norm == 'calm':
            ii = np.where(D.subject == s)[0]
            lvl = D.X[torch.as_tensor(ii, device=D.X.device)][:, D.eda].mean((1, 2)) if D.eda else \
                D.X[torch.as_tensor(ii, device=D.X.device)].abs().mean((1, 2))
            k = max(2, int(round(0.2 * len(ii))))
            calm = torch.as_tensor(ii, device=D.X.device)[torch.argsort(lvl)[:k]]
            v = D.X[calm].transpose(0, 1).reshape(C, -1)
            med = v.median(1).values
            mu[m], sd[m] = med, 1.4826 * (v - med[:, None]).abs().median(1).values
    if sd_floor is not None:
        sd = torch.maximum(sd, sd_floor[None])
    return mu, sd, first


# ----------------------------------------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='cldrive_common.npz')
    ap.add_argument('--mods', default='ecg,eda,eeg,gaze')
    ap.add_argument('--label', choices=['objective', 'selfreport', 'selfreport2'], default='objective')
    ap.add_argument('--arch', choices=['transformer', 'lee'], default='transformer', help='lee = re-implementation of Lee et al. 2026')
    ap.add_argument('--sched', choices=['cosine', 'plateau'], default='cosine', help='plateau: ReduceLROnPlateau(0.5, 15) on validation loss')
    ap.add_argument('--aug', choices=['none', 'lee'], default='none')
    ap.add_argument('--ls', type=float, default=0.05, help='label smoothing')
    ap.add_argument('--n_folds', type=int, default=5, help='window split: number of folds')
    ap.add_argument('--strat', action='store_true', help='window split: stratify folds by class')
    ap.add_argument('--ft_mode', default='head', help='labelled calibration: comma list of head, proto, full')
    ap.add_argument('--norm', choices=['train', 'rest', 'scenario', 'session', 'calm'], default='rest')
    ap.add_argument('--model', choices=['base', 'anchor', 'film', 'both', 'bcm'], default='base')
    ap.add_argument('--jitter', action='store_true')
    ap.add_argument('--budget', type=int, default=0, help='rest windows used for calibration (0 = all)')
    ap.add_argument('--n_anchor', type=int, default=3, help='anchor windows per subject per training batch')
    ap.add_argument('--aux', type=int, default=1, help='continuous auxiliary loss (ordinal labels only)')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--n_val', type=int, default=3)
    ap.add_argument('--smooth_s', type=float, default=60.0)
    ap.add_argument('--adabn', action='store_true')
    ap.add_argument('--ft', default='1,3,6,18', help='labelled head fine-tuning: windows per class ("" = off)')
    ap.add_argument('--folds', default='')
    ap.add_argument('--split', choices=['loso', 'window', 'block'], default='loso',
                    help='loso = leave-one-subject-out; window = random 5-fold over windows (leaky); '
                         'block = subject-dependent, fold j holds out the j-th block of every class')
    ap.add_argument('--n_train', type=int, default=0, help='LOSO: random subset of this many training drivers (0 = all)')
    ap.add_argument('--max_steps', type=int, default=0, help='debug: cap steps per epoch')
    ap.add_argument('--shuffle_blocks', type=int, default=-1,
                    help='trust check S: permute the labels among each subject\'s blocks (constant within a block) with this seed (-1 = off)')
    ap.add_argument('--drift_only', action='store_true',
                    help='trust check T: train on rest windows labelled with the class of the block that follows (each '
                         'subject\'s first rest excluded), validate on the validation subjects\' rests, test on the held-out '
                         'subject\'s task windows (LOSO, --norm train or rest)')
    ap.add_argument('--perm_rest', type=int, default=-1,
                    help='with --drift_only: permute the rest labels among each subject\'s rest blocks (permutation null; -1 = off)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', default='')
    # tuning knobs (added 2026-11-16; defaults = the configuration of every earlier run)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--d', type=int, default=64, help='model width'); ap.add_argument('--drop', type=float, default=0.2)
    ap.add_argument('--rest_min_t', type=float, default=0.0,
                    help='with --drift_only: use only rest windows starting at least this many seconds into each rest '
                         '(60 = the late half of a CL-Drive rest; guards against carry-over)')
    ap.add_argument('--cb', action='store_true',
                    help='virtual counterbalancing on raw signals (2026-11-16): every training window gets the per-channel '
                         'level and spread of the rest before a random other block of its session instead of those of '
                         'its own block (rest statistics smoothed with a quadratic in the block index); labels unchanged')
    ap.add_argument('--clock_tests', action='store_true',
                    help='per seed, also score the held-out driver with the clock swapped to random other blocks '
                         '(variant seed<s>_swap, 5 draws) and on its rest breaks against the next block\'s class '
                         '(variant seed<s>_restmodel)')
    a = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mods = a.mods.split(',')
    D = Data(find(a.data), mods, a.label, dev)
    if a.shuffle_blocks >= 0:     # shuffled block labels: the same pipeline on labels that carry no load information
        rs = np.random.default_rng(a.shuffle_blocks); y2, c2 = D.y.copy(), D.ycont.copy()
        for s_ in D.subjects:
            bl = np.unique(D.block[D.subject == s_]); src = rs.permutation(bl)
            for b_, b2 in zip(bl, src):
                m_, m2 = (D.subject == s_) & (D.block == b_), (D.subject == s_) & (D.block == b2)
                y2[m_], c2[m_] = D.y[m2][0], D.ycont[m2][0]
        print(f'shuffled block labels (seed {a.shuffle_blocks}): {np.mean(y2 != D.y):.1%} of windows changed label', flush=True)
        D.y, D.ycont = y2, c2
    is_rest = np.zeros(len(D.y), bool)
    if (a.cb or a.clock_tests) and (a.split != 'loso' or a.norm not in ('train', 'rest') or a.model != 'base'
                                    or a.jitter or a.drift_only):
        sys.exit('--cb/--clock_tests need --split loso, --norm train|rest, --model base, no --jitter, no --drift_only')
    if a.drift_only:
        if a.split != 'loso' or a.norm not in ('train', 'rest') or a.model != 'base' or a.ft:
            sys.exit('--drift_only needs --split loso, --norm train|rest, --model base and --ft ""')
        cls = {int(b): (int(D.y[D.block == b][0]), float(D.ycont[D.block == b][0])) for b in np.unique(D.block)}
        first_o = {int(s_): D.r_order[D.r_subject == s_].min() for s_ in np.unique(D.r_subject)}
        ri = np.array([i for i in range(len(D.r_subject)) if D.r_order[i] != first_o[int(D.r_subject[i])]
                       and int(D.r_block[i]) in cls and D.r_t[i] >= a.rest_min_t], dtype=np.int64)
        n_task = len(D.y)
        D.X = torch.cat([D.X, D.R[torch.as_tensor(ri, device=dev)]])
        D.y = np.concatenate([D.y, [cls[int(b)][0] for b in D.r_block[ri]]]).astype(np.int64)
        D.ycont = np.concatenate([D.ycont, [cls[int(b)][1] for b in D.r_block[ri]]]).astype(np.float32)
        D.subject = np.concatenate([D.subject, D.r_subject[ri]]).astype(np.int64)
        D.block = np.concatenate([D.block, -1 - D.r_block[ri]]).astype(np.int64)    # rest blocks kept apart
        D.t = np.concatenate([D.t, np.zeros(len(ri), np.float32)])
        is_rest = np.r_[np.zeros(n_task, bool), np.ones(len(ri), bool)]
        if a.perm_rest >= 0:       # null: rest-block labels permuted within each subject (as trustcheck.shuffled_labels)
            rg = np.random.default_rng(a.perm_rest); ir = np.where(is_rest)[0]
            yr, cr, sr, br = D.y[ir].copy(), D.ycont[ir].copy(), D.subject[ir], D.block[ir]
            for s_ in np.unique(sr):
                bl = np.unique(br[sr == s_])
                lab = {b_: (D.y[ir][(sr == s_) & (br == b_)][0], D.ycont[ir][(sr == s_) & (br == b_)][0]) for b_ in bl}
                for b_, b2 in zip(bl, rg.permutation(bl)):
                    m_ = (sr == s_) & (br == b_); yr[m_], cr[m_] = lab[b2]
            chg = float(np.mean(yr != D.y[ir])); D.y[ir], D.ycont[ir] = yr, cr
            print(f'rest labels permuted (seed {a.perm_rest}): {chg:.1%} of rest windows changed class', flush=True)
        print(f'drift-only: {len(ri)} rest windows appended (first rests excluded); classes {np.bincount(D.y[is_rest])}', flush=True)
    dname = os.path.basename(a.data).replace('_common.npz', '').replace('.npz', '')
    tag = a.tag or f'{dname}_{a.label}_{"-".join(mods)}_{a.norm}_{a.model}{"_j" if a.jitter else ""}{f"_b{a.budget}" if a.budget else ""}' \
        f'{"" if a.split == "loso" else "_" + a.split}{f"_n{a.n_train}" if a.n_train else ""}'
    out = a.out or ('/kaggle/working/res' if os.path.isdir('/kaggle/working') else os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'exp/results/raw'))
    os.makedirs(out, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(',')]
    ft_ks = [int(k) for k in a.ft.split(',') if k]
    ft_modes = [m for m in a.ft_mode.split(',') if m]
    k_smooth = max(1, int(round(a.smooth_s / D.win_s)))
    anchor_model = a.model in ('anchor', 'both')                  # head sees [h, h - h_rest]
    film_model = a.model in ('film', 'both', 'bcm')                # FiLM on h
    bcm = a.model == 'bcm'                                         # FiLM input = rest embedding (Kwak-style), else rest stats
    emb_needed = anchor_model or bcm                               # rest windows go through the encoder
    rest_based = a.norm in ('rest', 'scenario')
    if (anchor_model or film_model or a.jitter) and not rest_based:
        sys.exit('anchor/film/jitter need --norm rest or scenario')
    if 'full' in ft_modes and (emb_needed or film_model):
        sys.exit('--ft_mode full supports --model base only')
    print(f'[{tag}] {dev} {torch.cuda.get_device_name(0) if dev.type == "cuda" else ""} N={len(D.y)} C={D.C} '
          f'groups={D.groups} K={D.K} subjects={len(D.subjects)} rest windows={len(D.r_subject)} k_smooth={k_smooth}', flush=True)

    # population floor for the per-subject std (guards against flat rest channels)
    raw_sd = torch.stack([stats(D.X[torch.as_tensor((D.subject == s) & ~is_rest, device=dev)])[1] for s in D.subjects])
    sd_floor = 0.1 * raw_sd.median(0).values + 1e-6
    mu_w, sd_w, first = subject_params(D, a.norm, a.budget, sd_floor if a.norm != 'train' else None)
    Xs = (D.X - mu_w[:, :, None]) / sd_w[:, :, None] if a.norm != 'train' else D.X
    # FiLM input: raw first-rest statistics [mean, log std] per channel
    fstat = {s: torch.cat([v[0], torch.log(v[1] + 1e-6)]) for s, v in first.items()}

    N = len(D.y)
    if a.split == 'loso':
        test_list = [int(x) for x in a.folds.split(',')] if a.folds else [int(s) for s in D.subjects]
    else:                         # subject-dependent protocols (inflation analysis): folds over windows/blocks
        if a.split == 'window':   # random window-level 5-fold CV: every driver and block in train and test
            fold_of = np.empty(N, np.int64); r7 = np.random.default_rng(7)
            if a.strat:
                for c in range(D.K):
                    ic = np.where(D.y == c)[0]; fold_of[r7.permutation(ic)] = np.arange(len(ic)) % a.n_folds
            else:
                fold_of[r7.permutation(N)] = np.arange(N) % a.n_folds
        else:                     # block-disjoint: fold j holds out the j-th block (session order) of every class
            fold_of = np.zeros(N, np.int64)
            for s in D.subjects:
                for c in range(D.K):
                    for j, b in enumerate(sorted(np.unique(D.block[(D.subject == s) & (D.y == c)]))):
                        fold_of[(D.subject == s) & (D.block == b)] = j
        test_list = sorted(np.unique(fold_of).tolist()); ft_ks = []
        if a.folds:
            test_list = [f for f in test_list if f in {int(x) for x in a.folds.split(',')}]
    rows, store, t0 = [], {k: [] for k in ('idx', 'prob', 'cont', 'ftprob', 'ftcal', 'evalmask')}, time.time()
    clock_rows = []           # --clock_tests: per-seed swap / rest-break scores
    for fi, tp in enumerate(test_list):
        if a.split == 'loso':
            others = D.subjects[D.subjects != tp]
            val_s = np.random.default_rng(1000 + tp).choice(others, size=a.n_val, replace=False)
            tr_s = np.setdiff1d(others, val_s)
            if a.n_train:
                tr_s = np.sort(np.random.default_rng(2000 + tp).choice(tr_s, size=min(a.n_train, len(tr_s)), replace=False))
            tr_mask = np.isin(D.subject, tr_s)
            va_idx = np.where(np.isin(D.subject, val_s))[0]; te_idx = np.where(D.subject == tp)[0]
            if a.drift_only:      # train and select on rests only, test on the held-out subject's task windows
                tr_mask &= is_rest
                va_idx = np.where(np.isin(D.subject, val_s) & is_rest)[0]; te_idx = np.where((D.subject == tp) & ~is_rest)[0]
        else:                     # validation = random 10% of the non-test windows, as such papers do
            te_idx = np.where(fold_of == tp)[0]; pool = np.where(fold_of != tp)[0]
            va_idx = np.sort(np.random.default_rng(1000 + tp).choice(pool, size=len(pool) // 10, replace=False))
            tr_mask = np.zeros(N, bool); tr_mask[np.setdiff1d(pool, va_idx)] = True
            tr_s = np.unique(D.subject[tr_mask])
        tr_t = torch.as_tensor(tr_mask, device=dev)
        g_mu = Xs[tr_t].mean((0, 2)); g_sd = Xs[tr_t].std((0, 2)) + 1e-6
        Xn = torch.clamp((Xs - g_mu[None, :, None]) / g_sd[None, :, None], -20, 20)
        if rest_based:
            fs_tr = torch.stack([fstat[int(s)] for s in tr_s]); f_mu, f_sd = fs_tr.mean(0), fs_tr.std(0) + 1e-6
        tr_idx = np.where(tr_mask)[0]

        def norm_rest(windows, mu, sd):          # rest windows -> same normalisation as task windows
            return torch.clamp(((D.R[windows] - mu[None, :, None]) / sd[None, :, None] - g_mu[None, :, None]) / g_sd[None, :, None], -20, 20)

        def fnorm(v):
            return torch.clamp((v - f_mu) / f_sd, -5, 5)

        BS = {}                    # (subject, block) -> (mean, std) per channel of the preceding rest, model input space
        if a.cb or a.clock_tests:
            for s_ in D.subjects:
                s_ = int(s_); ri_ = np.where(D.r_subject == s_)[0]
                m0, sd0 = (first[s_][0], torch.maximum(first[s_][1], sd_floor)) if a.norm == 'rest' else (None, None)
                pts = []
                for b_ in np.unique(D.r_block[ri_]):
                    w_ = torch.as_tensor(ri_[D.r_block[ri_] == b_], device=dev)
                    xr = norm_rest(w_, m0, sd0) if a.norm == 'rest' else torch.clamp((D.R[w_] - g_mu[None, :, None]) / g_sd[None, :, None], -20, 20)
                    pts.append((int(b_), xr.mean((0, 2)), torch.log(xr.std((0, 2)) + 1e-6)))
                pts.sort(key=lambda z: z[0])
                jj = np.array([z[0] % 10 for z in pts], float); V = torch.stack([torch.cat([z[1], z[2]]) for z in pts])
                blocks_s = sorted(np.unique(D.block[D.subject == s_]).tolist())
                if len(pts) >= 4:          # quadratic in the block index through the first (anchor) rest
                    j0 = jj[0]; A = np.c_[jj[1:] - j0, (jj[1:] - j0) ** 2]
                    coef = np.linalg.lstsq(A, (V[1:] - V[0]).cpu().numpy(), rcond=None)[0]
                    for b_ in blocks_s:
                        u = b_ % 10 - j0; v = V[0] + torch.as_tensor(np.r_[u, u ** 2] @ coef, device=dev, dtype=V.dtype)
                        BS[(s_, b_)] = (v[:D.C], torch.exp(v[D.C:]))
                else:
                    for b_ in blocks_s:    # raw rest statistics; a block without its own rest keeps the latest one
                        cand = [z for z in pts if z[0] <= b_] or pts[:1]
                        BS[(s_, b_)] = (cand[-1][1], torch.exp(cand[-1][2]))

        def swap_clock(x, idx, rng):
            """x: model-input windows of task windows idx; each gets the rest level/spread of a random block of its
            session instead of its own block's (labels unchanged)."""
            x = x.clone()
            for s_ in np.unique(D.subject[idx]):
                pos = np.where(D.subject[idx] == s_)[0]; bl = sorted(np.unique(D.block[D.subject == s_]).tolist())
                tgt = rng.choice(bl, len(pos))
                for b_ in np.unique(D.block[idx][pos]):
                    for b2 in np.unique(tgt[D.block[idx][pos] == b_]):
                        q = pos[(D.block[idx][pos] == b_) & (tgt == b2)]; qt = torch.as_tensor(q, device=dev)
                        (m1, s1), (m2, s2) = BS[(int(s_), int(b_))], BS[(int(s_), int(b2))]
                        x[qt] = (x[qt] - m1[None, :, None]) / s1[None, :, None] * s2[None, :, None] + m2[None, :, None]
            return x

        def probs_x(model, x):
            model.eval(); P = []
            with torch.no_grad():
                for s0 in range(0, len(x), 256):
                    lg, _ = model.head(model.features(model.modulate(model.enc(x[s0:s0 + 256]), None), None))
                    P.append(torch.softmax(lg, 1).cpu().numpy())
            return np.concatenate(P)

        def eval_context(s):
            """Deterministic anchor embedding input + FiLM stats for a validation/test subject (first rest)."""
            m, sdv, w = first[int(s)]
            sdv = torch.maximum(sdv, sd_floor)
            return norm_rest(torch.as_tensor(w, device=dev), m, sdv), fnorm(torch.cat([m, torch.log(sdv + 1e-6)]))

        def predict(model, idx, adabn_idx=None):
            model.eval()
            if adabn_idx is not None:
                model = copy.deepcopy(model)
                bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
                for bn in bns:
                    bn.reset_running_stats(); bn.momentum = None; bn.train()
                with torch.no_grad():
                    for s0 in range(0, len(adabn_idx), 256):
                        model.enc(Xn[torch.as_tensor(adabn_idx[s0:s0 + 256], device=dev)])
                model.eval()
            P, Cc, Z = np.zeros((len(idx), D.K), np.float32), np.zeros(len(idx), np.float32), []
            with torch.no_grad():
                for s in np.unique(D.subject[idx]):
                    pos = np.where(D.subject[idx] == s)[0]
                    hA, f = None, None
                    if rest_based and (emb_needed or film_model):
                        rn, f = eval_context(s)
                        if emb_needed:
                            hA = torch.cat([model.enc(rn[i:i + 256]) for i in range(0, len(rn), 256)]).mean(0, keepdim=True)
                        if bcm:
                            f, hA = hA[0], None
                    for s0 in range(0, len(pos), 256):
                        bi = idx[pos[s0:s0 + 256]]
                        h = model.enc(Xn[torch.as_tensor(bi, device=dev)])
                        ff = f[None].expand(len(h), -1) if f is not None else None
                        h = model.modulate(h, ff)
                        hAm = model.modulate(hA, f[None]) if hA is not None else None
                        z = model.features(h, hAm.expand(len(h), -1) if hAm is not None else None)
                        lg, pc = model.head(z)
                        P[pos[s0:s0 + 256]] = torch.softmax(lg, 1).cpu().numpy(); Cc[pos[s0:s0 + 256]] = pc.cpu().numpy()
                        Z.append((pos[s0:s0 + 256], z.cpu()))
            Zf = torch.zeros(len(idx), Z[0][1].shape[1])
            for pos, z in Z:
                Zf[torch.as_tensor(pos)] = z
            return P, Cc, Zf

        def train_batch_context(b, rng):
            """Normalised batch + anchors/FiLM stats for training subjects (optionally jittered)."""
            sb = D.subject[b]; us, inv = np.unique(sb, return_inverse=True)
            if not a.jitter:
                xb = Xn[torch.as_tensor(b, device=dev)]
                ctx = [first[int(s)] for s in us]
                ctx = [(m, torch.maximum(sd, sd_floor), w) for m, sd, w in ctx]
            else:
                ctx, xs = [], []
                xb = torch.empty(len(b), D.C, D.X.shape[2], device=dev)
                for ui, s in enumerate(us):
                    recs = D.rests[int(s)]
                    w = recs[rng.integers(len(recs))]
                    n = int(rng.integers(1, len(w) + 1)); st = int(rng.integers(0, len(w) - n + 1)); w = w[st:st + n]
                    if n >= 2:
                        m, sd = stats(D.R[torch.as_tensor(w, device=dev)])
                    else:
                        m, sd = D.R[int(w[0])].mean(1), D.R[int(w[0])].std(1)
                    sd = torch.maximum(sd, sd_floor)
                    ctx.append((m, sd, w))
                    sel = np.where(inv == ui)[0]
                    raw = D.X[torch.as_tensor(b[sel], device=dev)]
                    xb[torch.as_tensor(sel, device=dev)] = torch.clamp(((raw - m[None, :, None]) / sd[None, :, None] - g_mu[None, :, None]) / g_sd[None, :, None], -20, 20)
            anc, a_owner = None, None
            if emb_needed:
                al, ao = [], []
                for ui, (m, sd, w) in enumerate(ctx):
                    pick = rng.choice(w, size=min(a.n_anchor, len(w)), replace=False)
                    al.append(norm_rest(torch.as_tensor(pick, device=dev), m, sd)); ao += [ui] * len(pick)
                anc, a_owner = torch.cat(al), torch.as_tensor(ao, device=dev)
            f = torch.stack([fnorm(torch.cat([m, torch.log(sd + 1e-6)])) for m, sd, _ in ctx]) if (film_model and not bcm) else None
            return xb, torch.as_tensor(inv, device=dev), anc, a_owner, f, len(us)

        def train_one(seed):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            model = RACNet(D.groups, D.K, anchor_model, film_model, a.d if bcm else 2 * D.C, d=a.d, p=a.drop,
                           arch=a.arch).to(dev)
            opt = AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
            sch = ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=15) if a.sched == 'plateau' else CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)
            ce, hub = nn.CrossEntropyLoss(label_smoothing=a.ls), nn.SmoothL1Loss(beta=0.5)
            y_t = torch.as_tensor(D.y, device=dev); yc_t = torch.as_tensor(D.ycont, device=dev)
            best = (-1.0, None, 0)
            for ep in range(1, a.epochs + 1):
                model.train()
                perm = rng.permutation(tr_idx)
                nb = len(perm) // a.bs if not a.max_steps else min(a.max_steps, len(perm) // a.bs)
                for bi in range(nb):
                    b = perm[bi * a.bs:(bi + 1) * a.bs]
                    xb, inv, anc, a_owner, f, U = train_batch_context(b, rng)
                    if a.cb:
                        xb = swap_clock(xb, b, rng)
                    if a.aug == 'lee':
                        xb = augment_lee(xb, D.fs)
                    if anc is not None:
                        h_all = model.enc(torch.cat([xb, anc])); h, ha = h_all[:len(b)], h_all[len(b):]
                        hA = torch.zeros(U, h.shape[1], device=dev).index_add_(0, a_owner, ha)
                        hA = hA / torch.bincount(a_owner, minlength=U).clamp(min=1)[:, None].float()
                    else:
                        h, hA = model.enc(xb), None
                    if bcm:
                        f, hA = hA, None
                    if f is not None:
                        h = model.modulate(h, f[inv])
                        if hA is not None:
                            hA = model.modulate(hA, f)
                    z = model.features(h, hA[inv] if hA is not None else None)
                    lg, pc = model.head(z)
                    bt = torch.as_tensor(b, device=dev)
                    loss = ce(lg, y_t[bt])
                    if a.aux:
                        loss = 0.5 * loss + hub(pc, yc_t[bt]) + 0.3 * pearson_loss(pc, yc_t[bt])
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                pv, _, _ = predict(model, va_idx)
                if a.sched == 'plateau':
                    sch.step(float(-np.log(np.clip(pv[np.arange(len(va_idx)), D.y[va_idx]], 1e-7, 1)).mean()))
                else:
                    sch.step()
                fv = metrics(D.y[va_idx], pv.argmax(1), D.K)['f1']
                pt, _, _ = predict(model, te_idx)                     # logged only: never used for selection
                test_curve.append(float((pt.argmax(1) == D.y[te_idx]).mean()))
                if fv > best[0]:
                    best = (fv, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            model.load_state_dict(best[1])
            vals.append(best[0])                                 # best validation macro-F1 (for honest tuning)
            return model, best[2]

        def finetune(model, Z, cal_pos, steps=100):
            """Labelled calibration: retrain the head (classifier + regressor) on k labelled windows per class."""
            head = copy.deepcopy(nn.ModuleDict({'cls': model.cls, 'reg': model.reg})).to('cpu')
            opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
            zc = Z[torch.as_tensor(cal_pos)]
            yt = torch.as_tensor(D.y[te_idx][cal_pos]); yc = torch.as_tensor(D.ycont[te_idx][cal_pos])
            for _ in range(steps):
                head.train(); lg = head['cls'](zc); loss = F.cross_entropy(lg, yt)
                if a.aux:
                    loss = loss + 0.5 * F.smooth_l1_loss(head['reg'](zc).squeeze(-1), yc, beta=0.5)
                opt.zero_grad(); loss.backward(); opt.step()
            head.eval()
            with torch.no_grad():
                return torch.softmax(head['cls'](Z), 1).numpy()

        def proto(Z, cal_pos):
            """Labelled calibration without training: nearest class mean of the k labelled windows in embedding space."""
            zc, yc_ = Z[torch.as_tensor(cal_pos)], D.y[te_idx][cal_pos]
            mus = torch.stack([zc[torch.as_tensor(yc_ == c)].mean(0) if (yc_ == c).any() else torch.full((Z.shape[1],), 1e6) for c in range(D.K)])
            return torch.softmax(-torch.cdist(Z, mus) ** 2, 1).numpy()

        def full_ft(model, cal_pos, steps=100, lam=1e-2):
            """Labelled calibration: fine-tune all weights on the k labelled windows per class (Adam 1e-4, L2-SP towards the
            trained weights, batch-norm statistics frozen)."""
            m = copy.deepcopy(model); m.train()
            for mm in m.modules():
                if isinstance(mm, nn.modules.batchnorm._BatchNorm):
                    mm.eval()
            ref = [q.detach().clone() for q in m.parameters()]
            opt_ = torch.optim.Adam(m.parameters(), lr=1e-4)
            xb = Xn[torch.as_tensor(te_idx[cal_pos], device=dev)]; yt = torch.as_tensor(D.y[te_idx][cal_pos], device=dev)
            for _ in range(steps):
                lg, _ = m.head(m.features(m.enc(xb), None))
                loss = F.cross_entropy(lg, yt) + lam * sum(((q - r) ** 2).sum() for q, r in zip(m.parameters(), ref))
                opt_.zero_grad(); loss.backward(); opt_.step()
            m.eval(); P = []
            with torch.no_grad():
                for s0 in range(0, len(te_idx), 256):
                    lg, _ = m.head(m.features(m.enc(Xn[torch.as_tensor(te_idx[s0:s0 + 256], device=dev)]), None))
                    P.append(torch.softmax(lg, 1).cpu().numpy())
            return np.concatenate(P)

        # labelled-calibration split for the test subject: the first block of each class gives the
        # calibration windows; evaluation (for every method) excludes those blocks when the class has
        # other blocks, otherwise it excludes the first max(k) windows of that block.
        yt_all, bt_all, tt = D.y[te_idx], D.block[te_idx], D.t[te_idx]
        cal_lists, evalmask = {k: [] for k in ft_ks}, np.ones(len(te_idx), bool)
        kmax = max(ft_ks) if ft_ks else 0
        for c in range(D.K):
            blocks_c = [b for b in np.unique(bt_all[yt_all == c])]
            if not blocks_c:
                continue
            first_b = sorted(blocks_c)[0]                               # block ids increase with session time
            pos = np.where(bt_all == first_b)[0]                       # time order within block
            for k in ft_ks:
                cal_lists[k] += list(pos[:k])
            if len(blocks_c) > 1:
                evalmask[pos] = False
            else:
                evalmask[pos[:kmax]] = False

        S = len(seeds)
        prob = np.zeros((len(te_idx), S, 2, D.K), np.float32); cont = np.zeros((len(te_idx), S, 2), np.float32)
        ftprob = np.zeros((len(te_idx), S, len(ft_ks), D.K), np.float32)
        ptprob = np.zeros((len(te_idx), S, len(ft_ks) if 'proto' in ft_modes else 0, D.K), np.float32)
        ffprob = np.zeros((len(te_idx), S, len(ft_ks) if 'full' in ft_modes else 0, D.K), np.float32)
        eps, curves, vals = [], [], []
        for si, sd_ in enumerate(seeds):
            test_curve = []
            model, ep = train_one(sd_ * 1000 + tp); eps.append(ep); curves.append(test_curve)
            if a.clock_tests:
                rg_ = np.random.default_rng(10_000 + sd_ * 1000 + tp); xte = Xn[torch.as_tensor(te_idx, device=dev)]
                sw = [metrics(D.y[te_idx], probs_x(model, swap_clock(xte, te_idx, rg_)).argmax(1), D.K)['bacc'] for _ in range(5)]
                clock_rows.append({'subject': tp, 'variant': f'seed{sd_}_swap', 'k': 1, 'subset': 'all', 'bacc': float(np.mean(sw))})
                cls_ = {int(b_): int(D.y[D.block == b_][0]) for b_ in np.unique(D.block)}
                f_o = D.r_order[D.r_subject == tp].min()
                rw = np.array([i for i in np.where(D.r_subject == tp)[0] if D.r_order[i] != f_o and int(D.r_block[i]) in cls_])
                if len(rw):
                    m0, sd0 = (first[int(tp)][0], torch.maximum(first[int(tp)][1], sd_floor)) if a.norm == 'rest' else (None, None)
                    rt = torch.as_tensor(rw, device=dev)
                    xr = norm_rest(rt, m0, sd0) if a.norm == 'rest' else torch.clamp((D.R[rt] - g_mu[None, :, None]) / g_sd[None, :, None], -20, 20)
                    yr_ = np.array([cls_[int(b_)] for b_ in D.r_block[rw]])
                    clock_rows.append({'subject': tp, 'variant': f'seed{sd_}_restmodel', 'k': 1, 'subset': 'all',
                                       'bacc': metrics(yr_, probs_x(model, xr).argmax(1), D.K)['bacc']})
            p0, c0, Z = predict(model, te_idx)
            prob[:, si, 0], cont[:, si, 0] = p0, c0
            if a.adabn:
                prob[:, si, 1], cont[:, si, 1], _ = predict(model, te_idx, adabn_idx=te_idx)
            for ki, k in enumerate(ft_ks):
                if 'head' in ft_modes:
                    ftprob[:, si, ki] = finetune(model, Z, np.array(cal_lists[k]))
                if 'proto' in ft_modes:
                    ptprob[:, si, ki] = proto(Z, np.array(cal_lists[k]))
                if 'full' in ft_modes:
                    ffprob[:, si, ki] = full_ft(model, np.array(cal_lists[k]))
        store['idx'].append(te_idx); store['prob'].append(prob); store['cont'].append(cont)
        store['ftprob'].append(ftprob); store['evalmask'].append(evalmask)
        store.setdefault('ptprob', []).append(ptprob); store.setdefault('ffprob', []).append(ffprob)
        store['ftcal'].append(np.stack([np.isin(np.arange(len(te_idx)), cal_lists[k]) for k in ft_ks]) if ft_ks else np.zeros((0, len(te_idx)), bool))

        yc_t = D.ycont[te_idx]
        floor = float((yt_all == np.bincount(D.y[tr_mask], minlength=D.K).argmax()).mean())
        variants = {f'seed{s}': (prob[:, si, 0], cont[:, si, 0]) for si, s in enumerate(seeds)}
        variants['ens'] = (prob[:, :, 0].mean(1), cont[:, :, 0].mean(1))
        if a.adabn:
            variants['ens_adabn'] = (prob[:, :, 1].mean(1), cont[:, :, 1].mean(1))
        for vname, (pr, co) in variants.items():
            for k in sorted({1, k_smooth}):
                m = metrics(yt_all, smooth(pr, bt_all, k).argmax(1), D.K, yc_t, smooth(co[:, None], bt_all, k)[:, 0])
                rows.append({'subject': tp, 'variant': vname, 'k': k, 'subset': 'all', 'floor': floor, **m})
            m = metrics(yt_all[evalmask], pr[evalmask].argmax(1), D.K, yc_t[evalmask], co[evalmask])
            rows.append({'subject': tp, 'variant': vname, 'k': 1, 'subset': 'eval', 'floor': floor, **m})
        for si, s in enumerate(seeds):     # protocols other papers may (implicitly) use, for the inflation analysis
            rows.append({'subject': tp, 'variant': f'seed{s}_oracle', 'k': 1, 'subset': 'all', 'floor': floor, 'acc': max(curves[si])})
            rows.append({'subject': tp, 'variant': f'seed{s}_last', 'k': 1, 'subset': 'all', 'floor': floor, 'acc': curves[si][-1]})
            rows.append({'subject': tp, 'variant': f'seed{s}_valf1', 'k': 1, 'subset': 'val', 'floor': floor, 'f1': vals[si]})
        for nm, arr, mode in (('pt', ptprob, 'proto'), ('ff', ffprob, 'full')):
            if mode not in ft_modes:
                continue
            for ki, k in enumerate(ft_ks):
                for si, s in enumerate(seeds):
                    m = metrics(yt_all[evalmask], arr[evalmask, si, ki].argmax(1), D.K)
                    rows.append({'subject': tp, 'variant': f'seed{s}_{nm}{k}', 'k': 1, 'subset': 'eval', 'floor': floor, **m})
                m = metrics(yt_all[evalmask], arr[evalmask, :, ki].mean(1).argmax(1), D.K)
                rows.append({'subject': tp, 'variant': f'ens_{nm}{k}', 'k': 1, 'subset': 'eval', 'floor': floor, **m})
        for ki, k in enumerate(ft_ks if 'head' in ft_modes else []):
            for si, s in enumerate(seeds):
                m = metrics(yt_all[evalmask], ftprob[evalmask, si, ki].argmax(1), D.K)
                rows.append({'subject': tp, 'variant': f'seed{s}_ft{k}', 'k': 1, 'subset': 'eval', 'floor': floor, **m})
            m = metrics(yt_all[evalmask], ftprob[evalmask, :, ki].mean(1).argmax(1), D.K)
            rows.append({'subject': tp, 'variant': f'ens_ft{k}', 'k': 1, 'subset': 'eval', 'floor': floor, **m})
        fr = [r for r in rows if r['subject'] == tp and r['subset'] == 'all' and r['k'] == 1]
        single = np.mean([r['acc'] for r in fr if r['variant'].startswith('seed')])
        ens = next(r['acc'] for r in fr if r['variant'] == 'ens')
        print(f'[{tag}] {fi + 1}/{len(test_list)} subj {tp}: eps {eps} single {single:.3f} ens {ens:.3f} floor {floor:.3f} '
              f'| {time.time() - t0:.0f}s', flush=True)

    import pandas as pd
    rows += clock_rows
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'res_{tag}.csv'), index=False)
    np.savez_compressed(os.path.join(out, f'preds_{tag}.npz'), idx=np.concatenate(store['idx']),
                        prob=np.concatenate(store['prob']), cont=np.concatenate(store['cont']),
                        ftprob=np.concatenate(store['ftprob']), evalmask=np.concatenate(store['evalmask']),
                        ptprob=np.concatenate(store['ptprob']), ffprob=np.concatenate(store['ffprob']),
                        ftcal=np.concatenate(store['ftcal'], axis=1), ft_ks=np.array(ft_ks, np.int64),
                        seeds=np.array(seeds))
    df['single'] = df['variant'].str.match(r'^seed\d+$')
    df['single_ft'] = df['variant'].str.match(r'^seed\d+_(ft|pt|ff)')
    df['v'] = np.where(df['single'], 'single', np.where(df['single_ft'], df['variant'].str.replace(r'^seed\d+_', 'single_', regex=True), df['variant']))
    g = df.groupby(['v', 'subset', 'k'])[['acc', 'f1', 'bacc', 'floor'] + (['r'] if 'r' in df else [])].mean()
    summ = {'tag': tag, 'args': vars(a), 'runtime_s': round(time.time() - t0, 1), 'device': str(dev),
            'table': {f'{v}|{s}|k{k}': {c: (round(float(x) * 100, 2) if c != 'r' else round(float(x), 3)) for c, x in row.items() if not pd.isna(x)}
                      for (v, s, k), row in g.iterrows()}}
    with open(os.path.join(out, 'summary.jsonl'), 'a') as f:
        f.write(json.dumps(summ) + '\n')
    print('SUMMARY', json.dumps(summ))
    print((g * 100).round(1).to_string())


if __name__ == '__main__':
    main()
