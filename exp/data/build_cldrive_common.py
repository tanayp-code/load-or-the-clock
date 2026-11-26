#!/usr/bin/env python3
"""Build CL-Drive in the common rest-anchored format (CPU only).

Task windows X are taken unchanged from the project's existing archive
(cldrive_windowed_100hz.npz: 172 driver x level blocks x 18 windows of 10 s @ 100 Hz, 12 channels),
so results stay comparable with the earlier honest-LOSO runs.

Rest windows R come from the per-scenario `*_baseline_level_k.csv` recordings (~120 s, recorded
immediately before each scenario: baseline timestamps 0-120 s, task 120-300 s). Same channels, the
same np.interp-onto-100 Hz grid as the task windows; the first 10 s are skipped as settling time,
leaving 11 non-overlapping 10 s windows per rest.

CL-Drive does not document the scenario order, so r_order = level - 1 is an ASSUMPTION; the
deployable "first rest" in all experiments is the Level-1 rest (as in the earlier work).

Output: data_built/cldrive_common.npz
"""
import os
import numpy as np
import pandas as pd

RAW = os.environ.get('CLDRIVE_RAW', os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_raw/cldrive'))
SRC = os.environ.get('CLDRIVE_WIN_NPZ', os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_raw/cldrive_windowed_100hz.npz'))
OUT = os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_built/cldrive_common.npz')
CHANNELS = {
    'ECG': ['ECG LL-RA CAL', 'ECG LA-RA CAL', 'ECG Vx-RL CAL'],
    'EDA': ['GSR Conductance CAL', 'GSR Resistance CAL'],
    'EEG': ['TP9', 'AF7', 'AF8', 'TP10'],
    'Gaze': ['ET_PupilLeft', 'ET_PupilRight', 'Gaze Velocity'],
}
FS, WIN, SKIP = 100, 1000, 10.0


def rest_windows(p, lvl):
    """(n_win, 12, 1000) rest windows for one driver x level, or None if a modality file is missing."""
    chans, t0s, t1s = [], [], []
    series = []
    for mod, cols in CHANNELS.items():
        path = os.path.join(RAW, mod, str(p), f'{mod.lower()}_baseline_level_{lvl}.csv')
        if not os.path.isfile(path):
            return None
        df = pd.read_csv(path, usecols=lambda c: c in cols or c == 'Timestamp')
        ts = df['Timestamp'].values.astype(float)
        series.append((ts, [df[c].values.astype(float) if c in df.columns else None for c in cols]))
        t0s.append(np.nanmin(ts)); t1s.append(np.nanmax(ts))
    t0, t1 = max(t0s) + SKIP, min(t1s)
    n_win = int((t1 - t0) * FS) // WIN
    if n_win < 1:
        return None
    grid = t0 + np.arange(n_win * WIN) / FS
    for ts, vals in series:
        for v in vals:
            if v is None:
                chans.append(np.zeros(len(grid))); continue
            ok = ~np.isnan(ts) & ~np.isnan(v)
            chans.append(np.interp(grid, ts[ok], v[ok]) if ok.sum() >= 2 else np.zeros(len(grid)))
    arr = np.nan_to_num(np.stack(chans).astype(np.float32))           # (12, n_win*WIN)
    return arr.reshape(12, n_win, WIN).transpose(1, 0, 2)              # (n_win, 12, WIN)


def main():
    d = np.load(SRC)
    X, P, L, yraw = d['X'].astype(np.float32), d['participant'].astype(np.int64), d['level'].astype(np.int64), d['y_raw']
    block = P * 10 + L
    t = np.zeros(len(X), np.float32)
    for b in np.unique(block):
        ii = np.where(block == b)[0]                                    # stored in time order
        t[ii] = np.arange(len(ii)) * 10.0
    y = np.where(L <= 3, 0, np.where(L <= 6, 1, 2)).astype(np.int64)

    R, rs, rb, ro, rt = [], [], [], [], []
    for p in np.unique(P):
        for lvl in range(1, 10):
            w = rest_windows(int(p), lvl)
            if w is None:
                print(f'  no rest: {p} level {lvl}'); continue
            R.append(w); rs += [p] * len(w); rb += [p * 10 + lvl] * len(w); ro += [lvl - 1] * len(w)
            rt += list(np.arange(len(w)) * 10.0 + SKIP)
        print(f'{p}: {sum(1 for s in rs if s == p)} rest windows', flush=True)
    R = np.concatenate(R)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(
        OUT, X=X, y=y, ycont=L.astype(np.float32), y_selfreport=yraw.astype(np.float32),
        subject=P, block=block, t=t, level=L,
        R=R, r_subject=np.array(rs, np.int64), r_block=np.array(rb, np.int64),
        r_order=np.array(ro, np.int64), r_t=np.array(rt, np.float32),
        channels=np.array(sum(CHANNELS.values(), [])),
        modality=np.array(['ecg'] * 3 + ['eda'] * 2 + ['eeg'] * 4 + ['gaze'] * 3),
        fs=np.float32(FS), win_s=np.float32(10.0), classes=np.array(['low', 'medium', 'high']),
        notes=np.array('CL-Drive; y from objective level (1-3/4-6/7-9); ycont = level; r_order = level-1 '
                       '(scenario order undocumented, assumption); rest = per-scenario baseline, first 10 s skipped'))
    print('saved', OUT, X.shape, R.shape)


if __name__ == '__main__':
    main()
