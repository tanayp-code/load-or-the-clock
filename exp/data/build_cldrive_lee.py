"""CL-Drive windows preprocessed as in Lee et al. 2026 (IEEE Access, 'Lightweight multimodal network with
modality-consistent temporal encoding', Sec. IV-A), for a re-implementation of their model.

Input: data_built/cldrive_common.npz (100 Hz, 10-s windows, contiguous within each 3-min block and each rest).
Steps: keep EEG (4), ECG (3) and EDA (2) channels (the paper uses a third EDA channel, GSR RAW, that our common file
does not keep); concatenate the windows of every block (and every rest) in time order, filter the continuous signal,
and cut it back into the same windows. Filters (4th-order Butterworth, zero-phase): EEG low-pass 20 Hz, ECG
band-pass 0.5-40 Hz, EDA band-pass 0.05-3 Hz. The paper's 'normalized' step is unspecified; normalisation is
left to the training script (--norm). Deviation: 100 Hz instead of native 256/512/128 Hz (all filters < 50 Hz).
usage: build_cldrive_lee.py IN_cldrive_common.npz OUT.npz
"""
import sys
import numpy as np
from scipy.signal import butter, sosfiltfilt

d = np.load(sys.argv[1], allow_pickle=False)
fs = float(d['fs'])
mod = d['modality']
keep = np.where(np.isin(mod, ['eeg', 'ecg', 'eda']))[0]
SOS = {'eeg': butter(4, 20, 'lowpass', fs=fs, output='sos'),
       'ecg': butter(4, [0.5, 40], 'bandpass', fs=fs, output='sos'),
       'eda': butter(4, [0.05, 3], 'bandpass', fs=fs, output='sos')}


def filt(W, order):
    """W: (n, C, T) windows of one contiguous segment, order: time order -> filtered windows (same order as W)."""
    n, C, T = W.shape
    seg = W[order].transpose(1, 0, 2).reshape(C, n * T).astype(np.float64)
    out = np.empty_like(seg)
    for c in range(C):
        x = seg[c] - seg[c].mean()
        pad = min(3 * T, len(x) - 1)
        out[c] = sosfiltfilt(SOS[mod[keep][c]], x, padlen=pad)
    back = out.reshape(C, n, T).transpose(1, 0, 2).astype(np.float32)
    res = np.empty_like(back); res[order] = back
    return res


X = d['X'][:, keep]; R = d['R'][:, keep]
Xf = np.empty_like(X); Rf = np.empty_like(R)
for b in np.unique(d['block']):
    idx = np.where(d['block'] == b)[0]
    Xf[idx] = filt(X[idx], np.argsort(d['t'][idx]))
for s, o in sorted(set(zip(d['r_subject'].tolist(), d['r_order'].tolist()))):
    idx = np.where((d['r_subject'] == s) & (d['r_order'] == o))[0]
    Rf[idx] = filt(R[idx], np.argsort(d['r_t'][idx]))
out = {k: d[k] for k in d.files}
out.update(X=Xf, R=Rf, channels=d['channels'][keep], modality=mod[keep],
           notes=np.array(str(d['notes']) + ' | DERIVED (build_cldrive_lee.py): EEG/ECG/EDA only; per block and per rest '
                          'continuous 4th-order Butterworth zero-phase filters as in Lee et al. 2026: EEG LP 20 Hz, '
                          'ECG BP 0.5-40 Hz, EDA BP 0.05-3 Hz (segment mean removed first).'))
np.savez_compressed(sys.argv[2], **out)
print('X', Xf.shape, 'R', Rf.shape, 'channels', list(out['channels']), 'finite', np.isfinite(Xf).all(), np.isfinite(Rf).all())
