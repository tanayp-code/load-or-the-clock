"""drivedb with only the last N windows (default 15 x 20 s = 5 min) of the initial rest as calibration rest R.
Tests whether electrode settling during the 15-min rest explains why rest anchoring does not help on drivedb.
usage: build_drivedb_lastrest.py IN_drivedb_rest_windows.npz OUT.npz [N]
"""
import sys
import numpy as np

d = np.load(sys.argv[1], allow_pickle=False)
last = int(sys.argv[3]) if len(sys.argv) > 3 else 15
keep = []
for s in np.unique(d['r_subject']):
    idx = np.where((d['r_subject'] == s) & (d['r_order'] == 0))[0]
    keep += list(idx[np.argsort(d['r_t'][idx])][-last:])
keep = np.array(sorted(keep))
out = {k: d[k] for k in d.files}
for k in ('R', 'r_subject', 'r_order', 'r_t', 'r_block'):
    if k in d.files:
        out[k] = d[k][keep]
np.savez_compressed(sys.argv[2], **out)
print('kept', len(keep), 'rest windows')
