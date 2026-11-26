#!/usr/bin/env python3
"""Classical pipeline: hand-crafted features + LR / RF / gradient boosting, same honest protocol as rac.py.

Checks that (i) the effect of label-free rest normalisation, (ii) the rest-only negative control and
(iii) the protocol-inflation ladder are not artefacts of the deep model.

usage: feat.py <dataset.npz> [--out exp/results/feat] [--n_val 3] [--clfs lr,rf,hgb] [--restonly]
Protocols: loso (val = n_val held-out drivers, rng 1000+test id, as rac.py), window (random 5-fold over
windows), block (fold j = j-th block of each class per driver); restonly (CL-Drive: rest windows labelled with
the upcoming scenario's class). Only LR's C is selected (macro-F1 on the validation set); RF/HGB use fixed
settings chosen a priori.
"""
import os
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import scipy.signal as ss
import scipy.stats as st
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score

warnings.filterwarnings('ignore')
EEG_BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]


def bp(f, P, lo, hi):
    m = (f >= lo) & (f < hi)
    return P[..., m].sum(-1) * (f[1] - f[0])


def ecg_hrv(x, fs):
    """x (n, T) -> HR (bpm), SDNN (ms), RMSSD (ms) from R peaks of the 5-15 Hz band-passed, squared ECG."""
    b, a = ss.butter(3, [5 / (fs / 2), min(15, 0.45 * fs) / (fs / 2)], 'band')
    e = ss.filtfilt(b, a, x, axis=-1) ** 2
    out = np.full((len(x), 3), np.nan)
    for i in range(len(x)):
        pk, _ = ss.find_peaks(e[i], distance=int(0.33 * fs), height=0.2 * np.percentile(e[i], 99))
        ibi = np.diff(pk) / fs
        ibi = ibi[(ibi > 0.33) & (ibi < 1.5)]
        if len(ibi) >= 3:
            out[i] = [60 / ibi.mean(), ibi.std() * 1e3, np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1e3]
    return out


def featurize(X, mods, fs):
    """X (n, C, T) -> F (n, p), names. Generic per-channel statistics + modality-specific spectral/HRV features."""
    n, C, T = X.shape
    X = np.nan_to_num(X.astype(np.float64))
    tc = np.arange(T) / fs; tc -= tc.mean()
    F, names = [], []
    gen = {'mean': X.mean(2), 'sd': X.std(2), 'slope': (X * tc).sum(2) / (tc ** 2).sum(),
           'dsd': np.diff(X, axis=2).std(2), 'skew': st.skew(X, axis=2), 'kurt': st.kurtosis(X, axis=2)}
    for k, v in gen.items():
        F.append(v); names += [f'{k}_{c}' for c in range(C)]
    f, P = ss.welch(X, fs=fs, nperseg=int(min(T, 8 * fs)), axis=2)
    for c, m in enumerate(mods):
        if m == 'eeg':
            pw = np.stack([bp(f, P[:, c], lo, min(hi, 0.48 * fs)) for lo, hi in EEG_BANDS], 1)
            F.append(np.log(pw + 1e-12)); names += [f'eeg{c}_{lo}-{hi}' for lo, hi in EEG_BANDS]
            F.append(np.log(pw[:, 3:4] + 1e-12) - np.log(pw[:, 1:2] + pw[:, 2:3] + 1e-12)); names.append(f'eeg{c}_engage')
        elif m == 'ecg':
            band = (f >= 0.7) & (f <= 3.0)
            F.append((f[band][P[:, c][:, band].argmax(1)] * 60)[:, None]); names.append(f'ecg{c}_domhr')
            F.append(ecg_hrv(X[:, c], fs)); names += [f'ecg{c}_hr', f'ecg{c}_sdnn', f'ecg{c}_rmssd']
        elif m == 'eda':
            F.append(np.log(bp(f, P[:, c], 0.05, 1.0) + 1e-12)[:, None]); names.append(f'eda{c}_phasic')
        elif m == 'resp':
            band = (f >= 0.1) & (f <= 0.7)
            F.append(np.stack([f[band][P[:, c][:, band].argmax(1)] * 60, np.log(bp(f, P[:, c], 0.1, 0.7) + 1e-12)], 1))
            names += [f'resp{c}_rate', f'resp{c}_pow']
        elif m == 'emg':
            F.append(np.log(bp(f, P[:, c], 20, 0.5 * fs) + 1e-12)[:, None]); names.append(f'emg{c}_hf')
        elif m == 'gaze':
            F.append(np.stack([np.log(bp(f, P[:, c], 0.05, 1) + 1e-12), np.log(bp(f, P[:, c], 1, 5) + 1e-12)], 1))
            names += [f'gaze{c}_lf', f'gaze{c}_mf']
    F = np.concatenate([v if v.ndim == 2 else v[:, None] for v in F], 1)
    F[~np.isfinite(F)] = np.nan
    return F, names


def zstats(A):
    return np.nanmean(A, 0), np.nanstd(A, 0)


def normalise(Ft, Fr, d, norm, eda_col):
    """Per-driver feature normalisation (label-free). Returns the matrix fed to the classifier."""
    subj, block, rs, ro = d['subject'], d['block'], d['r_subject'], d['r_order']
    rb = d['r_block'] if 'r_block' in d else np.full(len(rs), -1)
    if norm == 'train':
        return Ft.copy()
    first = {s: (rs == s) & (ro == ro[rs == s].min()) for s in np.unique(rs)}
    sd_floor = 0.1 * np.nanmedian(np.stack([zstats(Fr[first[s]])[1] for s in first]), 0) + 1e-9
    out = np.zeros((len(Ft), Ft.shape[1] * (2 if norm == 'restdiff' else 1)))
    for s in np.unique(subj):
        m = subj == s
        if norm in ('rest', 'restdiff'):
            mu, sd = zstats(Fr[first[s]])
        elif norm == 'session':
            mu, sd = zstats(Ft[m])
        elif norm == 'calm':
            ii = np.where(m)[0]; k = max(2, int(round(0.2 * len(ii))))
            calm = ii[np.argsort(Ft[ii, eda_col])[:k]]
            mu = np.nanmedian(Ft[calm], 0); sd = 1.4826 * np.nanmedian(np.abs(Ft[calm] - mu), 0)
        if norm == 'scenario':
            for b in np.unique(block[m]):
                mb = m & (block == b); jj = (rs == s) & (rb == b)
                mu, sd = zstats(Fr[jj] if jj.any() else Fr[first[s]])
                out[mb] = (Ft[mb] - mu) / np.maximum(sd, sd_floor)
            continue
        mu = np.where(np.isfinite(mu), mu, 0); sd = np.where(np.isfinite(sd), sd, 1)
        z = (Ft[m] - mu) / np.maximum(sd, sd_floor)
        out[m] = np.concatenate([Ft[m], Ft[m] - mu], 1) if norm == 'restdiff' else z
    return np.clip(out, -1e6, 1e6) if norm == 'restdiff' else np.clip(out, -10, 10)


def make(clf, C=0.1):
    if clf == 'lr':
        m = LogisticRegression(C=C, max_iter=3000)
    elif clf == 'rf':
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=4, random_state=0)
    else:
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                           random_state=0)
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), m)


def fit(clf, Xtr, ytr, Xva, yva):
    if clf != 'lr' or Xva is None or len(Xva) == 0:
        return make(clf).fit(Xtr, ytr)
    best = max(((f1_score(yva, make('lr', C).fit(Xtr, ytr).predict(Xva), average='macro'), C) for C in (0.01, 0.1, 1.0)))
    return make('lr', best[1]).fit(Xtr, ytr)


def folds(d, y, protocol, n_val):
    subj = d['subject']; N = len(y); S = np.unique(subj)
    if protocol in ('loso', 'restonly'):
        for tp in S:
            others = S[S != tp]
            val_s = np.random.default_rng(1000 + int(tp)).choice(others, size=n_val, replace=False)
            yield int(tp), np.isin(subj, np.setdiff1d(others, val_s)), np.isin(subj, val_s), subj == tp
        return
    if protocol == 'window':
        fo = np.empty(N, int); fo[np.random.default_rng(7).permutation(N)] = np.arange(N) % 5
    else:
        fo = np.zeros(N, int)
        for s in S:
            for c in np.unique(y):
                for j, b in enumerate(sorted(np.unique(d['block'][(subj == s) & (y == c)]))):
                    fo[(subj == s) & (d['block'] == b)] = j
    for f in np.unique(fo):
        pool = np.where(fo != f)[0]
        va = np.random.default_rng(1000 + int(f)).choice(pool, size=len(pool) // 10, replace=False)
        tr = np.zeros(N, bool); tr[np.setdiff1d(pool, va)] = True
        vam = np.zeros(N, bool); vam[va] = True
        yield int(f), tr, vam, fo == f


def run(Fx, y, d, protocol, norm, clf, n_val, name, ycont=None):
    rows = []
    for tp, tr, va, te in folds(d, y, protocol, n_val):
        model = fit(clf, Fx[tr], y[tr], Fx[va], y[va])
        pr = model.predict(Fx[te])
        floor = float((y[te] == np.bincount(y[tr]).argmax()).mean())
        rows.append({'dataset': name, 'protocol': protocol, 'norm': norm, 'clf': clf, 'fold': tp, 'n': int(te.sum()),
                     'acc': float((pr == y[te]).mean()), 'f1': f1_score(y[te], pr, average='macro'),
                     'bacc': balanced_accuracy_score(y[te], pr), 'floor': floor})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('--out', default=os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'exp/results/feat'))
    ap.add_argument('--n_val', type=int, default=3); ap.add_argument('--clfs', default='lr,rf,hgb')
    ap.add_argument('--norms', default='train,rest,restdiff,scenario,session,calm')
    ap.add_argument('--protocols', default='loso,window,block'); ap.add_argument('--restonly', action='store_true')
    ap.add_argument('--suffix', default='')
    ap.add_argument('--mods', default='', help='comma list of modalities to keep (default all)')
    ap.add_argument('--label', default='objective', choices=['objective', 'selfreport'])
    a = ap.parse_args()
    d = dict(np.load(a.data, allow_pickle=False))
    name = os.path.basename(a.data).replace('_common.npz', '').replace('_rest_windows.npz', '').replace('.npz', '')
    if a.mods:
        keep = [i for i, m in enumerate(d['modality']) if str(m) in a.mods.split(',')]
        d['X'], d['R'], d['modality'] = d['X'][:, keep], d['R'][:, keep], d['modality'][keep]
    if a.label == 'selfreport':
        v = np.rint(d['y_selfreport']); d['y'] = np.where(v <= 3, 0, np.where(v <= 6, 1, 2))
    mods = [str(m) for m in d['modality']]; fs = float(d['fs']); y = d['y'].astype(int)
    t0 = time.time()
    Ft, names = featurize(d['X'], mods, fs); Fr, _ = featurize(d['R'], mods, fs)
    eda_col = next((names.index(f'mean_{c}') for c, m in enumerate(mods) if m == 'eda'), names.index('mean_0'))
    print(f'{name}: task {Ft.shape} rest {Fr.shape} features in {time.time() - t0:.0f}s; '
          f'nan frac {np.isnan(Ft).mean():.3f}', flush=True)
    clfs = a.clfs.split(','); norms = [n for n in a.norms.split(',') if n != 'scenario' or 'r_block' in d]
    rows = []
    nb = min(np.median([len(np.unique(d['block'][(d['subject'] == s) & (y == c)])) for s in np.unique(d['subject'])]) for c in np.unique(y))
    for protocol in [x for x in a.protocols.split(',') if x]:
        if protocol == 'block' and nb < 2:
            print('  block protocol skipped: some class has a single block per driver'); continue
        for norm in (norms if protocol == 'loso' else ['train']):
            Fx = normalise(Ft, Fr, d, norm, eda_col)
            for clf in clfs:
                r = run(Fx, y, d, protocol, norm, clf, a.n_val, name); rows += r
                print(f'  {protocol:7s} {norm:9s} {clf:4s} acc {100 * np.mean([x["acc"] for x in r]):5.1f} '
                      f'f1 {100 * np.mean([x["f1"] for x in r]):5.1f} floor {100 * np.mean([x["floor"] for x in r]):5.1f} '
                      f'| {time.time() - t0:.0f}s', flush=True)
    if a.restonly:          # rest windows labelled with the class of the scenario that follows them
        lvl = d['r_block'] % 10; yr = np.where(lvl <= 3, 0, np.where(lvl <= 6, 1, 2))
        rs, ro = d['r_subject'], d['r_order']
        first = np.zeros(len(rs), bool)
        for s in np.unique(rs):
            first |= (rs == s) & (ro == ro[rs == s].min())
        dr = {'subject': rs, 'block': d['r_block']}
        for norm in ('train', 'rest'):
            keep = np.ones(len(rs), bool) if norm == 'train' else ~first
            if norm == 'train':
                Fx = Fr
            else:
                dd = {'subject': rs[keep], 'block': d['r_block'][keep], 'r_subject': rs, 'r_order': ro}
                Fx = normalise(Fr[keep], Fr, dd, 'rest', eda_col)
            for clf in clfs:
                r = run(Fx, yr[keep], {k: v[keep] for k, v in dr.items()}, 'restonly', norm, clf, a.n_val, name); rows += r
                print(f'  restonly {norm:9s} {clf:4s} acc {100 * np.mean([x["acc"] for x in r]):5.1f} '
                      f'bacc {100 * np.mean([x["bacc"] for x in r]):5.1f} floor {100 * np.mean([x["floor"] for x in r]):5.1f}', flush=True)
        # drift-only predictor: trained on (first-rest-anchored) later rests -> upcoming class, applied to the
        # held-out driver's TASK windows. Above-chance accuracy = load labels predictable without task information.
        Ftz = normalise(Ft, Fr, d, 'rest', eda_col)
        dd = {'subject': rs[~first], 'block': d['r_block'][~first], 'r_subject': rs, 'r_order': ro}
        Frz = normalise(Fr[~first], Fr, dd, 'rest', eda_col); yrl = yr[~first]; srl = rs[~first]
        for clf in clfs:
            r = []
            for tp in np.unique(d['subject']):
                others = np.unique(srl[srl != tp])
                val_s = np.random.default_rng(1000 + int(tp)).choice(others, size=a.n_val, replace=False)
                tr = np.isin(srl, np.setdiff1d(others, val_s)); va = np.isin(srl, val_s); te = d['subject'] == tp
                pr = fit(clf, Frz[tr], yrl[tr], Frz[va], yrl[va]).predict(Ftz[te])
                r.append({'dataset': name, 'protocol': 'rest2task', 'norm': 'rest', 'clf': clf, 'fold': int(tp),
                          'n': int(te.sum()), 'acc': float((pr == y[te]).mean()), 'f1': f1_score(y[te], pr, average='macro'),
                          'bacc': balanced_accuracy_score(y[te], pr), 'floor': float((y[te] == np.bincount(yrl[tr]).argmax()).mean())})
            rows += r
            print(f'  rest2task rest      {clf:4s} acc {100 * np.mean([x["acc"] for x in r]):5.1f} '
                  f'bacc {100 * np.mean([x["bacc"] for x in r]):5.1f} f1 {100 * np.mean([x["f1"] for x in r]):5.1f}', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, f'feat_{name}{a.suffix}.csv'), index=False)
    # paired tests (LOSO): every norm vs train, per classifier
    lo = df[df.protocol == 'loso'] if 'protocol' in df else df
    if not len(lo):
        clfs = []
    for clf in clfs:
        base = lo[(lo.norm == 'train') & (lo.clf == clf)].set_index('fold').acc
        for norm in norms[1:]:
            x = lo[(lo.norm == norm) & (lo.clf == clf)].set_index('fold').acc.reindex(base.index)
            dlt = (x - base) * 100
            p = wilcoxon(x, base).pvalue if (dlt != 0).any() else 1.0
            print(f'  {clf} {norm} vs train: {dlt.mean():+.1f} pp, improved {(dlt > 0).sum()}/{len(dlt)}, p={p:.4f}')
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
