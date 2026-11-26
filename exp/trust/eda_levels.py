#!/usr/bin/env python3
"""Skin conductance (GSR conductance channel, microsiemens) of every CL-Drive rest and drive, per level (2026-11-16).
Median over drivers of each recording's mean, plus the within-rest slope. -> exp/results/trust/eda_levels.csv"""
import os
import numpy as np
import pandas as pd
R_ = os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
d = np.load(os.path.join(R_, 'data_built/cldrive_common.npz'), allow_pickle=False)
ch = list(d['channels']).index('GSR Conductance CAL')
er, et = d['R'][:, ch, :].mean(1), d['X'][:, ch, :].mean(1)
rs, ro, rb, rt = d['r_subject'], d['r_order'], d['r_block'], d['r_t']
rows, slopes = [], []
for s in np.unique(rs):
    for o in np.unique(ro[rs == s]):
        m = (rs == s) & (ro == o)
        rows.append(dict(subject=int(s), kind='rest', level=int(rb[m][0] % 10), uS=float(er[m].mean())))
        if o != ro[rs == s].min() and m.sum() >= 4:
            slopes.append(np.polyfit(rt[m] / 10, er[m], 1)[0])
    for lv in np.unique(d['level'][d['subject'] == s]):
        m = (d['subject'] == s) & (d['level'] == lv)
        rows.append(dict(subject=int(s), kind='drive', level=int(lv), uS=float(et[m].mean())))
df = pd.DataFrame(rows)
med = df.groupby(['kind', 'level']).uS.agg(['median', 'count']).reset_index()
med.to_csv(os.path.join(R_, 'exp/results/trust/eda_levels.csv'), index=False)
print(med.pivot(index='kind', columns='level', values='median').round(2).to_string())
sl = np.array(slopes)
print(f'within-rest slope (uS per 10 s, later rests): median {np.median(sl):+.4f}, falling in {(sl < 0).sum()} of {len(sl)}')
