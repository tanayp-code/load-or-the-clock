#!/usr/bin/env python3
"""Trust check for cross-subject state classification (cognitive load, stress, ...): how much of an accuracy
could come from session time (drift, carry-over, block identity) instead of the labelled state?

Checks (none uses the held-out subject's labels):
  D  design      dependence of the label on block position within each session (Cramer's V at block level;
                 permutation p with labels permuted among each session's blocks). V = 1: labels follow a fixed
                 order; V near 0: order independent of the label.
  S  shuffle     block labels permuted within each session (constant within a block), same protocol and classifier.
                 What survives is what the protocol can learn from block identity alone (Li et al. 2021, TPAMI;
                 Spaltro et al. 2026 use a similar permutation).
  R  rest-only   windows without any task (rests that precede blocks) labelled with the upcoming block's class,
                 leave-one-subject-out (LOSO). Above chance: the label is predictable without the task.
  T  drift-only  classifier trained only on the training subjects' rests (upcoming class), applied to the held-out
                 subject's task windows. Drift share = (bacc_T - chance) / (bacc_method - chance): the part of the
                 method's above-chance balanced accuracy that a model of the rests alone already reaches.
D and S need block ids and positions; R and T need rests between blocks. All accuracies are balanced (chance 1/K).
The verdict rules are fixed here, before the real datasets are audited (see verdict()).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, chi2_contingency
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'feat'))
from feat import fit, folds  # noqa: E402  (classifier factory with LR's C chosen on validation subjects; protocols)


def loso(subject, n_val=3):
    """Leave-one-subject-out folds with n_val validation subjects drawn per fold (rng 1000 + id, as in feat.py)."""
    S = np.unique(subject)
    for tp in S:
        others = S[S != tp]
        val = np.random.default_rng(1000 + int(tp)).choice(others, size=min(n_val, len(others) - 1), replace=False)
        yield int(tp), np.isin(subject, np.setdiff1d(others, val)), np.isin(subject, val), subject == tp


def cramers_v(a, b):
    tab = pd.crosstab(np.asarray(a), np.asarray(b)).values
    if min(tab.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1))))


def design(y, unit, block, pos, n_perm=2000, seed=0):
    """D: label vs position bin (block rank within its session cut into K bins); permutation p over sessions."""
    df = pd.DataFrame(dict(y=y, unit=unit, block=block, pos=pos)).groupby(['unit', 'block'], sort=False) \
        .agg(y=('y', 'first'), pos=('pos', 'mean')).reset_index()
    K = df.y.nunique()
    r = df.groupby('unit').pos.rank(method='first') - 1
    df['bin'] = np.minimum((r / df.groupby('unit').pos.transform('count') * K).astype(int), K - 1)
    V = cramers_v(df.y, df.bin)
    rng = np.random.default_rng(seed); groups = [np.where(df.unit.values == u)[0] for u in df.unit.unique()]
    yv, null = df.y.values, np.empty(n_perm)
    for i in range(n_perm):
        yp = yv.copy()
        for g in groups:
            yp[g] = rng.permutation(yv[g])
        null[i] = cramers_v(yp, df.bin.values)
    return dict(V=V, p=float((1 + (null >= V - 1e-12).sum()) / (1 + n_perm)), V_null95=float(np.percentile(null, 95)),
                n_blocks=len(df))


def shuffled_labels(y, unit, block, seed):
    """Permute the block labels among the blocks of every session; labels stay constant within a block."""
    rng = np.random.default_rng(seed); out = y.copy()
    for u in np.unique(unit):
        m = unit == u; bl = np.unique(block[m])
        lab = np.array([y[m & (block == b)][0] for b in bl])
        for b, lb in zip(bl, rng.permutation(lab)):
            out[m & (block == b)] = lb
    return out


def protocol_bacc(F, y, subject, block, protocol, clf, n_val=3):
    """Mean balanced accuracy over the folds of a protocol ('loso', 'window' 5-fold, 'block' held-out blocks)."""
    d = {'subject': subject, 'block': block}; out = []
    for _, tr, va, te in folds(d, y, protocol, n_val):
        out.append(balanced_accuracy_score(y[te], fit(clf, F[tr], y[tr], F[va], y[va]).predict(F[te])))
    return float(np.mean(out))


def shuffle_bound(y, subject, unit, block, protocol, n_shuffles=3, n_val=3):
    """What a perfect load decoder without block information scores on the shuffled labels: the true labels scored
    against the shuffled ones, fold by fold as in protocol_bacc. Equals chance only if a shuffle never keeps a label;
    with few blocks or unbalanced classes many windows keep their true label and the bound lies above chance."""
    out = []
    for s in range(n_shuffles):
        ys = shuffled_labels(y, unit, block, s)
        out.append(np.mean([balanced_accuracy_score(ys[te], y[te])
                            for _, tr, va, te in folds({'subject': subject, 'block': block}, ys, protocol, n_val)]))
    return float(np.mean(out))


def shuffle_test(F, y, subject, unit, block, protocol, clf, n_shuffles=3, n_val=3):
    """S: true vs shuffled block labels under one protocol. share = (shuffled - ref) / (true - ref) with ref = the
    larger of chance and shuffle_bound(): the part of the accuracy above what load alone could give on shuffled labels
    that survives. share_chance = the same with ref = chance (first definition)."""
    ch = 1 / len(np.unique(y))
    true = protocol_bacc(F, y, subject, block, protocol, clf, n_val)
    sh = float(np.mean([protocol_bacc(F, shuffled_labels(y, unit, block, s), subject, block, protocol, clf, n_val)
                        for s in range(n_shuffles)]))
    bd = shuffle_bound(y, subject, unit, block, protocol, n_shuffles, n_val); ref = max(ch, bd)
    return dict(protocol=protocol, true=true, shuffled=sh, bound=bd,
                share=float((sh - ref) / (true - ref)) if true - ref > 0.01 else np.nan,
                share_chance=float((sh - ch) / (true - ch)) if true - ch > 0.01 else np.nan)


def method_loso(F, y, subject, clf, n_val=3, F_eval=None):
    """Per-subject balanced accuracy of the audited pipeline under LOSO (optionally also scored on F_eval)."""
    acc, acc2 = {}, {}
    for tp, tr, va, te in loso(subject, n_val):
        m = fit(clf, F[tr], y[tr], F[va], y[va])
        acc[tp] = balanced_accuracy_score(y[te], m.predict(F[te]))
        if F_eval is not None:
            acc2[tp] = balanced_accuracy_score(y[te], m.predict(F_eval[te]))
    return (pd.Series(acc), pd.Series(acc2)) if F_eval is not None else pd.Series(acc)


def rest_only(Fr, r_next, r_subject, clf, n_val=3):
    """R: LOSO on rest windows labelled with the upcoming block's class. Per-subject balanced accuracy."""
    out = {}
    for tp, tr, va, te in loso(r_subject, n_val):
        if te.any() and len(np.unique(r_next[tr])) > 1:
            out[tp] = balanced_accuracy_score(r_next[te], fit(clf, Fr[tr], r_next[tr], Fr[va], r_next[va]).predict(Fr[te]))
    return pd.Series(out)


def drift_only(Fr, r_next, r_subject, F, y, subject, clf, n_val=3):
    """T: train on the training subjects' rests (upcoming class), score the held-out subject's task windows."""
    out = {}
    for tp in np.unique(subject):
        others = np.unique(r_subject[r_subject != tp])
        val = np.random.default_rng(1000 + int(tp)).choice(others, size=min(n_val, len(others) - 1), replace=False)
        tr = np.isin(r_subject, np.setdiff1d(others, val)); va = np.isin(r_subject, val); te = subject == tp
        if tr.any() and te.any():
            out[tp] = balanced_accuracy_score(y[te], fit(clf, Fr[tr], r_next[tr], Fr[va], r_next[va]).predict(F[te]))
    return pd.Series(out)


def above_chance(s, ch):
    """Wilcoxon over subjects. Anti-conservative for R and T: LOSO folds share most training data, so the per-subject
    scores are not independent (synthetic validation: 9-18% false alarms at alpha .05). Kept for description only;
    decisions use rest_drift_perm()."""
    s = pd.Series(s).dropna()
    p = wilcoxon(s - ch, alternative='greater').pvalue if (s != ch).any() else 1.0
    return dict(bacc=float(s.mean()), p=float(p), above=int((s > ch).sum()), n=len(s))


def rest_drift_perm(Fr, r_next, r_subject, r_block, F, y, subject, clf, n_perm=50, n_val=3, seed=0, r_unit=None):
    """R and T with a permutation null that keeps the LOSO dependence: the upcoming-class labels of the rest blocks
    are permuted among each subject's rest blocks and both analyses are rerun. p = (1 + #null >= obs) / (1 + n_perm)."""
    Ro = rest_only(Fr, r_next, r_subject, clf, n_val); To = drift_only(Fr, r_next, r_subject, F, y, subject, clf, n_val)
    nR, nT = np.empty(n_perm), np.empty(n_perm)
    for i in range(n_perm):
        rp = shuffled_labels(r_next, r_subject if r_unit is None else r_unit, r_block, seed + 1 + i)
        nR[i] = rest_only(Fr, rp, r_subject, clf, n_val).mean()
        nT[i] = drift_only(Fr, rp, r_subject, F, y, subject, clf, n_val).mean()
    pv = lambda obs, null: float((1 + (null >= obs - 1e-12).sum()) / (1 + len(null))) if len(null) else np.nan  # noqa: E731
    mean = lambda v: float(v.mean()) if len(v) else np.nan  # noqa: E731
    q95 = lambda v: float(np.percentile(v, 95)) if len(v) else np.nan  # noqa: E731
    R = dict(bacc=float(Ro.mean()), p=pv(Ro.mean(), nR), null_mean=mean(nR), null95=q95(nR),
             above=int((Ro > 1 / len(np.unique(r_next))).sum()), n=len(Ro))
    T = dict(bacc=float(To.mean()), p=pv(To.mean(), nT), null_mean=mean(nT), null95=q95(nT),
             above=int((To > 1 / len(np.unique(y))).sum()), n=len(To))
    return R, T, Ro, To


def drift_share(m, t, ch, n_boot=5000, seed=0):
    """(mean T - chance) / (mean method - chance) with a percentile bootstrap CI over subjects (paired)."""
    s = m.index.intersection(t.index); mv, tv = m[s].values, t[s].values
    if mv.mean() - ch < 0.02:
        return np.nan, (np.nan, np.nan)
    idx = np.random.default_rng(seed).integers(0, len(s), (n_boot, len(s)))
    den = mv[idx].mean(1) - ch
    bs = np.where(den > 0.005, (tv[idx].mean(1) - ch) / np.maximum(den, 0.005), np.nan)
    return float((tv.mean() - ch) / (mv.mean() - ch)), tuple(np.nanpercentile(bs, [2.5, 97.5]))


def verdict(rep, alpha=.05, split=False):
    """Fixed rules. rep may contain D, S (list over protocols), protocol, M, R, T (permutation p), share, share_ci.
    NOT TRUSTWORTHY: the evaluated protocol keeps >= 50% of its gain with shuffled block labels.
    NO SIGNAL: the method is not above chance (or less than 2 pp above it).
    Drift detected (R or T above its permutation null): MOSTLY DRIFT if share >= 50%, else PARTLY DRIFT.
    No drift detected: TRUSTWORTHY (share and its CI reported). Order confound without rests: UNVERIFIED.
    split=False is the rule fixed before the real audit (alpha for R and for T); split=True tests each at alpha / 2
    (Bonferroni for the two tests), added after the simulation showed 6.1% false alarms for 'R or T' at .05 each."""
    notes, level = [], None
    D = rep.get('D')
    if D is not None:
        notes.append(f"labels follow block order (V={D['V']:.2f}, p={D['p']:.3g})" if D['V'] >= .5 and D['p'] < alpha
                     else f"block order independent of label (V={D['V']:.2f}, p={D['p']:.3g})")
    for s in rep.get('S', []):
        if s['share'] == s['share']:
            notes.append(f"{s['protocol']}: shuffled block labels {100 * s['shuffled']:.1f}% vs true {100 * s['true']:.1f}% "
                         f"({100 * s['share']:.0f}% of the gain survives)")
            if s['protocol'] == rep.get('protocol', 'loso') and s['share'] >= .5:
                level = 'NOT TRUSTWORTHY (protocol decodes block identity)'
    M = rep.get('M')
    if M is not None and (M['p'] >= alpha or M['bacc'] - M.get('chance', 0) < .02):
        return level or 'NO SIGNAL', notes + ['method not above chance']
    R, T = rep.get('R'), rep.get('T')
    for nm, x in (('rest-only', R), ('drift-only', T)):
        if x is not None:
            notes.append(f"{nm}: {100 * x['bacc']:.1f}% (permutation null {100 * x['null_mean']:.1f}%, p={x['p']:.3g})")
    sh, ci = rep.get('share'), rep.get('share_ci', (np.nan, np.nan))
    if sh is not None and sh == sh:
        notes.append(f"drift share {100 * sh:.0f}% (95% CI {100 * ci[0]:.0f} to {100 * ci[1]:.0f}%)")
    if level:
        return level, notes
    if R is None and T is None:
        if D is not None and D['V'] >= .5 and D['p'] < alpha:
            return 'UNVERIFIED (order confound, no rests to measure drift)', notes
        return 'TRUSTWORTHY (order independent of label)', notes
    drift = any(x is not None and x['p'] < (alpha / 2 if split else alpha) for x in (R, T))
    if not drift:
        return 'TRUSTWORTHY', notes
    return ('MOSTLY DRIFT' if sh == sh and sh >= .5 else 'PARTLY DRIFT'), notes
