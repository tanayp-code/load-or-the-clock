"""WESAD without the baseline class (stress vs amusement) -> npz, same rest anchor R (first 5 min of baseline).
Tests whether the rest gain on WESAD comes only from the anchor being part of the baseline class.
usage: build_wesad_sa.py IN_wesad_rest_windows.npz OUT.npz
"""
import sys
import numpy as np

d = np.load(sys.argv[1], allow_pickle=False)
keep = d['y'] != 0
out = {k: d[k] for k in d.files}
for k in ('X', 'subject', 'block', 't'):
    out[k] = d[k][keep]
out['y'] = (d['y'][keep] - 1).astype(np.int64)
out['ycont'] = out['y'].astype(np.float32)
out['classes'] = np.array(['stress', 'amusement'])
out['notes'] = np.array(str(d['notes']) + ' | DERIVED: baseline class removed (stress=0, amusement=1); R unchanged.')
np.savez_compressed(sys.argv[2], **out)
print('N', keep.sum(), 'of', len(keep), 'per class', np.bincount(out['y']), 'subjects', len(np.unique(out['subject'])),
      'R', d['R'].shape)
