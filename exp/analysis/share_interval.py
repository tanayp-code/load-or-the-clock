#!/usr/bin/env python3
"""A calibrated interval for the drift share (added 2026-11-16).

The paper reports the drift share without an interval because its subject bootstrap covered the true share in only
40% of simulated studies. Here the interval comes from split-conformal calibration on the validation simulation,
using the signed errors e = estimated - true share of the calibration studies:
  interval = [estimate - q_hi, estimate - q_lo], with q_lo, q_hi the conformal 5% and 95% quantiles of e
(two one-sided bounds at 5% each: 90% coverage if the real study behaves like the calibration studies). The errors are
lopsided (the share is underestimated when the model has little load signal or the rests drift less), so this
interval is asymmetric. Calibration set: fixed-order studies with drift (the situation D reports for CL-Drive) from
synth_lr.csv (logistic regression) and synth_rf_share.csv (random forest). Coverage is then measured on the fresh
studies of synth2.csv (new seeds, misspecified drift, carry-over, heavy noise, 10 subjects), which played no part.
usage: share_interval.py -> printed table + exp/results/trust/share_interval.csv
"""
import os
import numpy as np
import pandas as pd

R_ = os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'exp/results/trust')


def conformal_q(e, level):
    """Finite-sample conformal quantile: the ceil((n + 1) level)-th smallest value (upper side)."""
    e = np.sort(np.asarray(e)); n = len(e); k = int(np.ceil((n + 1) * level))
    return float(e[min(max(k, 1), n) - 1])


def bounds(e, alpha=.10):
    lo = -conformal_q(-np.asarray(e), 1 - alpha / 2)      # lower 5% quantile, conservative side
    hi = conformal_q(e, 1 - alpha / 2)
    return lo, hi


def main():
    out, cal = [], {}
    for clf, f in (('lr', 'synth_lr.csv'), ('rf', 'synth_rf_share.csv')):
        s = pd.read_csv(os.path.join(R_, f))
        c = s[(s.order == 'fixed') & (s.b > 0)].dropna(subset=['share_true', 'share_tool'])
        e = (c.share_tool - c.share_true).values; lo, hi = bounds(e); cal[clf] = (lo, hi)
        inside = (c.share_true >= c.share_tool - hi) & (c.share_true <= c.share_tool - lo)
        out.append(dict(part='calibration', clf=clf, scn='validation grid', n=len(c), e_lo=lo, e_hi=hi,
                        coverage=float(inside.mean()), mae=float(np.abs(e).mean())))
    f2 = os.path.join(R_, 'synth2.csv')
    if os.path.exists(f2):
        s2 = pd.read_csv(f2); lo, hi = cal['lr']
        t = s2[(s2.order == 'fixed') & (s2.b > 0)].dropna(subset=['share_true', 'share_tool'])
        t = t.assign(inside=(t.share_true >= t.share_tool - hi) & (t.share_true <= t.share_tool - lo),
                     err=t.share_tool - t.share_true)
        for scn, g in list(t.groupby('scn', sort=False)) + [('all', t)]:
            out.append(dict(part='test (synth2)', clf='lr', scn=scn, n=len(g), e_lo=lo, e_hi=hi,
                            coverage=float(g.inside.mean()), mae=float(g.err.abs().mean()), bias=float(g.err.mean())))
    real = pd.read_csv(os.path.join(R_, 'real_cl_p100.csv'))
    for _, r in real.iterrows():
        lo, hi = cal[r.clf]
        out.append(dict(part='CL-Drive', clf=r.clf, scn=r.norm, share=r.share, lo=r.share - hi, hi=r.share - lo))
    df = pd.DataFrame(out); df.to_csv(os.path.join(R_, 'share_interval.csv'), index=False)
    pd.set_option('display.width', 200)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
