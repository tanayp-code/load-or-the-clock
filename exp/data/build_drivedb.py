"""Build drivedb (Healey & Picard) rest-anchored windows -> npz.
Usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python exp/data/build_drivedb.py RAW_DIR OUT.npz
Segmentation: see README_data2.md (marker spike detection + duration sanity checks).
"""
import sys, os, numpy as np, wfdb
from math import gcd
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get('REPO_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), 'data_raw/drivedb')
OUT = sys.argv[2] if len(sys.argv) > 2 else 'drivedb_rest_windows.npz'
FS, WIN = 62.0, 20.0
T = int(FS * WIN)
CH = ['ECG', 'EMG', 'foot GSR', 'RESP']
MOD = ['ecg', 'emg', 'eda', 'resp']
TRIM = 60.0  # seconds dropped after each boundary and before each boundary
DROP_REASON = {
 'drive01': 'no marker channel', 'drive03': 'no marker channel (and no EMG)',
 'drive14': 'bit-identical duplicate of drive13 (all signals+marker)',
 'drive16': 'marker events not detectable (only 2 found)', 'drive17a': 'partial experiment (part 1 of 17a/17b, 29 min), no driving/final-rest segmentation',
 'drive17b': 'partial experiment (part 2 of 17a/17b), no usable markers',
}

def events(m, fs):
    base = median_filter(m, size=int(fs * 60), mode='nearest')
    dev = np.abs(m - base)
    thr = max(7.0, 8 * np.median(dev) + 4)
    idx = np.flatnonzero(dev > thr)
    ev = []
    for i in idx:
        if ev and i - ev[-1][-1] <= fs * 20: ev[-1].append(i)
        else: ev.append([i])
    return [e[0] / fs for e in ev]  # seconds

def segment(ev, dur):
    """Return (dict seg->(a,b) seconds, reason_if_rejected)."""
    if len(ev) not in (7, 8): return None, f'{len(ev)} marker events (expected 7-8: [start], rest-end, 4 interior, final-rest-start, end)'
    Ea, c1, h0, h1, c2, Eb, end = ev[-7], ev[-6], ev[-5], ev[-4], ev[-3], ev[-2], ev[-1]
    # interior events: ev[-6] city->highway, ev[-5],ev[-4] within highway, ev[-3] highway->city
    start = ev[0] if len(ev) == 8 else Ea - 15 * 60
    chk = {'rest0': (Ea - start) / 60, 'city1': (c1 - Ea) / 60, 'hwy': (c2 - c1) / 60, 'city2': (Eb - c2) / 60, 'rest1': (end - Eb) / 60}
    lim = {'rest0': (14, 16), 'city1': (12, 18), 'hwy': (17, 26), 'city2': (10, 20), 'rest1': (14, 16.5)}
    bad = [k for k, v in chk.items() if not lim[k][0] <= v <= lim[k][1]]
    if dur - end > 90: bad.append('end-gap')
    if bad: return None, 'duration check failed: ' + ','.join(f'{k}={chk[k]:.1f}' for k in bad)
    return {'rest0': (start, Ea), 'city1': (Ea, c1), 'hwy': (c1, c2), 'city2': (c2, Eb), 'rest1': (Eb, end)}, None

def load(rec):
    r = wfdb.rdrecord(os.path.join(RAW, rec), smooth_frames=False)
    sig = {}
    for n, e in zip(r.sig_name, r.e_p_signal):
        sig[n] = (np.asarray(e, float), len(e) / (len(r.e_p_signal[r.sig_name.index('marker')]) if 'marker' in r.sig_name else 1) * r.fs)
    return r, sig

def rs(x, fin):
    up, down = int(round(FS * 2)), int(round(fin * 2))  # fs ratio with 0.5 Hz resolution
    g = gcd(up, down)
    return resample_poly(x - x[0] * 0, up // g, down // g).astype(np.float32)

def main():
    recs = sorted(f[:-4] for f in os.listdir(RAW) if f.endswith('.hea'))
    X, y, sub, blk, tt, R, rsub, rt = [], [], [], [], [], [], [], []
    bid = 0; sid = 0; kept = []; table = []; nflat = 0
    for rec in recs:
        if rec in DROP_REASON: print(rec, 'DROP', DROP_REASON[rec]); table.append((rec, 'drop', DROP_REASON[rec])); continue
        r, sig = load(rec)
        if 'marker' not in sig or any(c not in sig for c in CH):
            print(rec, 'DROP missing channels', r.sig_name); table.append((rec, 'drop', 'missing ' + str(r.sig_name))); continue
        dur = r.sig_len / r.fs
        ev = events(sig['marker'][0], r.fs)
        seg, why = segment(ev, dur)
        print(rec, f'dur={dur/60:.1f}min events(min)={[round(e/60,1) for e in ev]}')
        if seg is None: print('   DROP', why); table.append((rec, 'drop', why)); continue
        print('   ' + ' '.join(f'{k}={(b-a)/60:.1f}' for k, (a, b) in seg.items()))
        # resample channels
        n = min(int(len(sig[c][0]) / sig[c][1] * FS) for c in CH)
        arr = np.stack([rs(sig[c][0], sig[c][1])[:n] for c in CH])
        if not np.isfinite(arr).all(): arr = np.nan_to_num(arr)  # none expected
        sid += 1; kept.append(rec); table.append((rec, 'keep', ''))
        def wins(a, b):
            s0, s1 = a + TRIM, b - TRIM; out = []
            k = 0
            while s0 + (k + 1) * WIN <= s1:
                i = int(round((s0 + k * WIN) * FS)); w = arr[:, i:i + T]
                if w.shape[1] == T and not (w.std(1) == 0).any(): out.append((w, k * WIN))
                else: out.append((None, k * WIN))
                k += 1
            return out
        for w, t in wins(*seg['rest0']):
            if w is None: nflat += 1; continue
            R.append(w); rsub.append(sid); rt.append(t)
        for name, cls in [('city1', 2), ('hwy', 1), ('city2', 2), ('rest1', 0)]:
            bid += 1
            for w, t in wins(*seg[name]):
                if w is None: nflat += 1; continue
                X.append(w); y.append(cls); sub.append(sid); blk.append(bid); tt.append(t)
    y = np.array(y, np.int64)
    notes = (f'drivedb (Healey&Picard). Windows {WIN}s @ {FS}Hz (T={T}). ECG 496Hz->62 (antialiased), EDA/RESP 31Hz and EMG 15.5Hz upsampled to 62 (band-limited). '
             f'Units: raw mV as in PhysioNet headers. Segmentation by marker spikes; {TRIM}s trimmed after/before every boundary. '
             f'Class 0=FINAL rest, 1=highway, 2=city (city1+city2). R=initial rest (r_order 0). Records kept (subject id = order): {kept}. '
             f'Subject ids = record ids (person identity not published; drive13 duplicates drive14). Dropped flat-line windows: {nflat}.')
    np.savez_compressed(OUT, X=np.stack(X).astype(np.float32), y=y, ycont=y.astype(np.float32), subject=np.array(sub, np.int64),
        block=np.array(blk, np.int64), t=np.array(tt, np.float32), R=np.stack(R).astype(np.float32), r_subject=np.array(rsub, np.int64),
        r_order=np.zeros(len(R), np.int64), r_t=np.array(rt, np.float32), channels=np.array(CH), modality=np.array(MOD), fs=FS, win_s=WIN,
        classes=np.array(['rest', 'highway', 'city']), notes=notes)
    print('N per class', np.bincount(y), 'subjects', kept, 'R per subj', np.bincount(rsub)[1:], 'flat dropped', nflat)

if __name__ == '__main__': main()
