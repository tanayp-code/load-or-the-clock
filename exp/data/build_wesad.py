"""Build WESAD chest-RespiBAN rest-anchored windows -> npz.
Usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python exp/data/build_wesad.py WESAD_DIR OUT.npz
WESAD_DIR contains S*/S*.pkl (extracted from official WESAD.zip). Pickles are trusted official files, loaded
with encoding='latin1' (python2 pickles).
"""
import sys, os, pickle, numpy as np
from scipy.signal import resample_poly

RAW = sys.argv[1]; OUT = sys.argv[2]
FS_RAW, DEC = 700, 10
FS = FS_RAW / DEC  # 70 Hz
WIN = 20.0; T = int(FS * WIN)
CAL_S = 300.0; GAP_S = WIN
CH = ['ECG', 'EDA', 'EMG', 'Resp', 'Temp']; MOD = ['ecg', 'eda', 'emg', 'resp', 'temp']
CLS = {1: 0, 2: 1, 3: 2}  # baseline, stress, amusement

def runs(lab):
    ch = np.flatnonzero(np.diff(lab) != 0) + 1
    st = np.r_[0, ch]; en = np.r_[ch, len(lab)]
    return [(int(a), int(b), int(lab[a])) for a, b in zip(st, en)]

def main():
    subs = sorted([d for d in os.listdir(RAW) if d.startswith('S') and os.path.isfile(os.path.join(RAW, d, d + '.pkl'))], key=lambda s: int(s[1:]))
    X, y, sub, blk, tt, R, rsub, rt = [], [], [], [], [], [], [], []
    bid = 0; log = []; nbad = 0
    for sid, s in enumerate(subs, 1):
        with open(os.path.join(RAW, s, s + '.pkl'), 'rb') as f: d = pickle.load(f, encoding='latin1')
        lab = np.asarray(d['label']).ravel().astype(int)
        ch = d['signal']['chest']
        arr = np.stack([resample_poly(np.asarray(ch[c], float).ravel(), 1, DEC) for c in CH]).astype(np.float32)
        n = min(arr.shape[1], len(lab) // DEC); arr = arr[:, :n]
        lab10 = lab[:n * DEC].reshape(n, DEC)[:, DEC // 2]  # label at decimated rate
        # gaps: interpolate short NaNs, none expected
        if not np.isfinite(arr).all():
            for k in range(arr.shape[0]):
                bad = ~np.isfinite(arr[k]); arr[k, bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), arr[k, ~bad])
        rr = runs(lab10)
        base = [r for r in rr if r[2] == 1]
        first = base[0]
        # baseline must be first labelled run (protocol)
        firstlab = [r for r in rr if r[2] in (1, 2, 3, 4)][0]
        assert firstlab[2] == 1, (s, 'baseline not first')
        a0, b0 = first[0], first[1]
        durs = {k: sum(b - a for a, b, l in rr if l == k) / FS for k in (1, 2, 3, 4)}
        ncal = int(CAL_S * FS)
        # calibration rest: first 300 s of the first baseline run
        for k in range(int(CAL_S // WIN)):
            i = a0 + int(k * WIN * FS); w = arr[:, i:i + T]
            if w.shape[1] == T and (lab10[i:i + T] == 1).all(): R.append(w); rsub.append(sid); rt.append(k * WIN)
            else: nbad += 1
        nR = sum(1 for q in rsub if q == sid)
        for a, b, l in rr:
            if l not in CLS: continue
            start = a + (ncal + int(GAP_S * FS) if (l == 1 and a == a0) else 0)
            bid += 1; k = 0
            while start + (k + 1) * T <= b:
                i = start + k * T
                X.append(arr[:, i:i + T]); y.append(CLS[l]); sub.append(sid); blk.append(bid); tt.append((i - a) / FS); k += 1
        log.append((s, durs, nR))
        print(s, {k: round(v) for k, v in durs.items()}, 'cal windows', nR, 'N so far', len(X))
    y = np.array(y, np.int64)
    # t: window start (s) from block start; for the first baseline block start is the end of the cal+gap period (already includes offset)
    notes = (f'WESAD (Schmidt 2018) chest RespiBAN, 700Hz -> {FS}Hz (polyphase antialias, factor {DEC}). Window {WIN}s (T={T}). Units as in pkl (ECG mV, EDA uS, EMG mV, Resp %, Temp C). '
             f'R = first {CAL_S}s of baseline (r_order 0). Test baseline starts {GAP_S}s after calibration end; stress/amusement from label runs; windows entirely inside one label run. '
             f'Meditation/transient dropped. Subjects kept: {subs} (ids 1..{len(subs)} in this order, WESAD S-number = subs[id-1]). Dropped cal windows (label mismatch): {nbad}.')
    np.savez_compressed(OUT, X=np.stack(X), y=y, ycont=y.astype(np.float32), subject=np.array(sub, np.int64), block=np.array(blk, np.int64),
        t=np.array(tt, np.float32), R=np.stack(R), r_subject=np.array(rsub, np.int64), r_order=np.zeros(len(R), np.int64), r_t=np.array(rt, np.float32),
        channels=np.array(CH), modality=np.array(MOD), fs=FS, win_s=WIN, classes=np.array(['baseline', 'stress', 'amusement']), notes=notes)
    print('N per class', np.bincount(y), 'R per subj', np.bincount(rsub)[1:])

if __name__ == '__main__': main()
