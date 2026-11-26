#!/usr/bin/env python3
"""What do the CL-Drive rests do over a session? (added 2026-11-16; descriptive, no model)

For three readable signals (skin conductance level, heart rate, pupil diameter), each driver's values are z-scored
with that driver's first rest (as the Z pipeline does). Then, for every later rest (before levels 2-9):
  level trend   the rest's mean against the level it precedes: per-driver Spearman rho, and how many drivers rise.
                Under a randomised order with no carry-over this trend would be flat; with a fixed ascending order,
                slow drift and carry-over both make it rise.
  within-rest   the slope of the signal across the rest's 10-s windows. Recovery from the preceding drive
                (carry-over) shows as a falling slope; slow drift alone would not fall.
Also the task windows' mean per level, for comparison.
usage: rest_dynamics.py -> exp/results/trust/rest_dynamics.csv (+ printed summary)
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'feat'))
from feat import featurize  # noqa: E402

R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


def main():
    d = dict(np.load(os.path.join(R_, 'data_built/cldrive_common.npz'), allow_pickle=False))
    ms = [str(m) for m in d['modality']]; fs = float(d['fs'])
    Ft, names = featurize(d['X'], ms, fs); Fr, _ = featurize(d['R'], ms, fs)
    ix = {n: i for i, n in enumerate(names)}
    sig = {'skin conductance': [ix['mean_3']], 'heart rate': [ix['ecg0_hr'], ix['ecg1_hr'], ix['ecg2_hr']],
           'pupil diameter': [ix['mean_9'], ix['mean_10']]}
    rs, ro, rb, rt = d['r_subject'], d['r_order'], d['r_block'], d['r_t']
    rows, slopes, trend = [], [], []
    for s in np.unique(d['subject']):
        mr = rs == s; first = mr & (ro == ro[mr].min()); mt = d['subject'] == s
        for nm, cols in sig.items():
            def z(F, m):
                v = np.nanmean(F[np.ix_(m, cols)], 1)
                ref = np.nanmean(Fr[np.ix_(first, cols)], 1)
                return (v - np.nanmean(ref)) / max(np.nanstd(ref), 1e-6)
            lv, means = [], []
            for o in np.unique(ro[mr & ~first]):
                m = mr & (ro == o); lvl = int(rb[m][0] % 10); v = z(Fr, m); t = rt[m]
                ok = np.isfinite(v)
                sl = np.polyfit(t[ok] / 10, v[ok], 1)[0] if ok.sum() >= 4 else np.nan
                rows.append(dict(subject=int(s), signal=nm, kind='rest', level=lvl, mean=float(np.nanmean(v)), slope=sl))
                slopes.append(dict(subject=int(s), signal=nm, level=lvl, slope=sl))
                lv.append(lvl); means.append(np.nanmean(v))
            for lvl in np.unique(d['level'][mt]):
                m = mt & (d['level'] == lvl)
                rows.append(dict(subject=int(s), signal=nm, kind='task', level=int(lvl), mean=float(np.nanmean(z(Ft, m))),
                                 slope=np.nan))
            ok = np.isfinite(means)
            if ok.sum() >= 4:
                trend.append(dict(subject=int(s), signal=nm, rho=spearmanr(np.array(lv)[ok], np.array(means)[ok])[0]))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(R_, 'exp/results/trust/rest_dynamics.csv'), index=False)
    tr, sl = pd.DataFrame(trend), pd.DataFrame(slopes)
    for nm in sig:
        t = tr[tr.signal == nm].rho.dropna(); x = sl[sl.signal == nm].groupby('subject').slope.mean().dropna()
        print(f'{nm:17s} level trend of rest means: median rho {t.median():+.2f}, rising in {(t > 0).sum()}/{len(t)} drivers '
              f'(Wilcoxon p={wilcoxon(t).pvalue:.3g}) | within-rest slope (z per 10 s) mean {x.mean():+.3f}, falling in '
              f'{(x < 0).sum()}/{len(x)} drivers (p={wilcoxon(x).pvalue:.3g})')
    g = df.groupby(['signal', 'kind', 'level'])['mean'].mean().unstack('level').round(2)
    print(g.to_string())


if __name__ == '__main__':
    main()
