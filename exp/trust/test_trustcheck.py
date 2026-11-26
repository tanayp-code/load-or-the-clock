#!/usr/bin/env python3
"""Tests with obvious answers for the trust check (run: python test_trustcheck.py; ~5-10 min on a busy laptop).

Each case is a small simulated study (synth.simulate) whose correct verdict is known by construction:
  no load, no drift                      -> NO SIGNAL
  labels only track time (no load)       -> MOSTLY DRIFT
  load, no drift                         -> TRUSTWORTHY
  load + drift, randomised order         -> TRUSTWORTHY  (drift exists but cannot follow the labels)
  load + drift, fixed order              -> drift detected (PARTLY or MOSTLY DRIFT)
Verdicts use the two-test correction (split=True: R and T each at .025). With .05 each, one of ten small random-order
studies (seed 11) was flagged although its true drift share was .07 (expected ~6% false alarms, see synth_lr).
plus invariants of the helpers (shuffled labels constant within blocks, label counts kept, design V) and the
shuffle test (window split keeps most of its accuracy on shuffled labels, LOSO does not).
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trustcheck import (design, shuffled_labels, shuffle_test, method_loso, rest_drift_perm, above_chance,  # noqa: E402
                        drift_share, verdict)
from synth import simulate, anchor  # noqa: E402

N_PERM = 49          # smallest p = 1/50 = .02 < .025 (two tests at .025 each)
SMALL = dict(n_sub=12, W=10, R=6, p=12)


def run_case(a, b, order, seed=11, clf='lr'):
    d = simulate(a=a, b=b, c=1.0, order=order, seed=seed, **SMALL)
    Z, Z0, Zr, yr, sr, rb = anchor(d); ch = 1 / 3
    D = design(d['y'], d['subject'], d['block'], d['pos'], n_perm=300, seed=seed)
    M = method_loso(Z, d['y'], d['subject'], clf)
    R, T, Rs, Ts = rest_drift_perm(Zr, yr, sr, rb, Z, d['y'], d['subject'], clf, n_perm=N_PERM, seed=seed)
    sh, ci = drift_share(M, Ts, ch, n_boot=1000)
    Mi = above_chance(M, ch); Mi['chance'] = ch
    v, notes = verdict(dict(D=D, M=Mi, R=R, T=T, share=sh, share_ci=ci), split=True)
    return v, dict(V=D['V'], M=Mi['bacc'], R=R['bacc'], R_p=R['p'], T=T['bacc'], T_p=T['p'], share=sh)


def test_helpers():
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(4), 90); block = unit * 100 + np.tile(np.repeat(np.arange(9), 10), 4)
    y = np.tile(np.repeat(np.repeat(np.arange(3), 3), 10), 4)
    for s in range(5):
        ys = shuffled_labels(y, unit, block, s)
        for b_ in np.unique(block):
            assert len(np.unique(ys[block == b_])) == 1, 'shuffled label not constant within a block'
        for u in range(4):
            assert sorted(ys[unit == u]) == sorted(y[unit == u]), 'shuffle changed a session\'s label counts'
    pos = np.tile(np.repeat(np.arange(9), 10), 4)
    assert design(y, unit, block, pos, n_perm=200)['V'] > .99, 'fixed order should give V = 1'
    yr = y.copy()
    for u in range(4):                     # random order: permute block labels per session
        yr[unit == u] = shuffled_labels(y[unit == u], unit[unit == u], block[unit == u], 100 + u)
    Vr = design(yr, unit, block, pos, n_perm=200)
    assert Vr['p'] > .01 or Vr['V'] < .9, 'random order should not look like a fixed order'
    del rng
    print('helpers ok')


def test_shuffle():
    d = simulate(a=1.0, b=1.0, order='random', seed=5, block_sd=1.5, **SMALL)   # blocks with their own signature
    Z = anchor(d)[0]
    w = shuffle_test(Z, d['y'], d['subject'], d['subject'], d['block'], 'window', 'rf', n_shuffles=2)
    lo = shuffle_test(Z, d['y'], d['subject'], d['subject'], d['block'], 'loso', 'rf', n_shuffles=2)
    print(f"shuffle: window true {w['true']:.3f} shuffled {w['shuffled']:.3f} share {w['share']:.2f} | "
          f"loso true {lo['true']:.3f} shuffled {lo['shuffled']:.3f} share {lo['share']:.2f}")
    assert w['share'] > .5, 'a forest under a window split should keep most of its accuracy on shuffled labels'
    assert w['share'] > lo['share'], 'window split should keep more of its accuracy on shuffled labels than LOSO'
    assert lo['share'] < .5, 'LOSO should not keep half its gain on shuffled labels'


CASES = [  # (a, b, order, accepted verdict prefixes)
    (0.0, 0.0, 'fixed', ('NO SIGNAL',)),
    (0.0, 1.0, 'fixed', ('MOSTLY DRIFT',)),
    (1.0, 0.0, 'fixed', ('TRUSTWORTHY',)),
    (1.0, 1.0, 'random', ('TRUSTWORTHY',)),
    (1.0, 1.0, 'fixed', ('PARTLY DRIFT', 'MOSTLY DRIFT')),
]


def main():
    t0 = time.time(); fails = []
    test_helpers()
    test_shuffle()
    for a, b, order, ok in CASES:
        v, x = run_case(a, b, order)
        good = v.startswith(ok)
        print(f"{'ok  ' if good else 'FAIL'} load {a} drift {b} {order:6s} -> {v:13s} "
              + ' '.join(f'{k} {val:.3f}' for k, val in x.items()))
        if not good:
            fails.append((a, b, order, v))
    print(f'{len(CASES) - len(fails)}/{len(CASES)} verdict cases as expected, {time.time() - t0:.0f}s')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
