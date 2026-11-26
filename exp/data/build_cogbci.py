"""Build COG-BCI (Hinss et al. 2023, Zenodo 7413650, CC BY 4.0) N-back rest-anchored windows -> npz.
Usage: CUDA_VISIBLE_DEVICES="" python -I exp/data/build_cogbci.py RAW_DIR OUT.npz
RAW_DIR has sub-XX/ses-SY/eeg/{zeroBACK,oneBACK,twoBACK,RS_Beg_EO,RS_Beg_EC,RS_End_EO,RS_End_Ec}.set/.fdt
(fetched by fetch_cogbci.py) plus notebook.mat. The download is only parsed as data (scipy.io.loadmat, np.fromfile).
"""
import sys, os, json, numpy as np, scipy.io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly

RAW = os.path.abspath(sys.argv[1]); OUT = sys.argv[2]
FS_RAW, DEC = 500, 5; FS = FS_RAW / DEC          # 100 Hz
WIN = 10.0; T = int(FS * WIN)
EEG = ['Fz', 'F3', 'F4', 'C3', 'C4', 'Pz', 'P3', 'P4', 'Oz']   # Cz omitted: not recorded for sub 1-9
CH = ['ECG'] + EEG; MOD = ['ecg'] + ['eeg'] * len(EEG)
LEVELS = {'zeroBACK': 0, 'oneBACK': 1, 'twoBACK': 2}
NB_TASK = {'twoBACK': 3, 'oneBACK': 4, 'zeroBACK': 5}          # notebook task numbers
RS = [('RS_Beg_EO', 0, 0), ('RS_Beg_EC', 0, 1), ('RS_End_EO', 1, 0), ('RS_End_Ec', 1, 1)]  # (file, pos 0=begin 1=end, kind 0=EO 1=EC)
LEVEL_OF_TASK = {5: 0, 4: 1, 3: 2}  # notebook task number -> n-back level; MATB 6,7,8 -> 3,4,5; PVT 1 -> 6; Flanker 2 -> 7
NEXT = {5: 0, 4: 1, 3: 2, 6: 3, 7: 4, 8: 5, 1: 6, 2: 7}
SOS_E = butter(4, [0.5, 45], 'bandpass', fs=FS_RAW, output='sos')
SOS_C = butter(4, [0.5, 45], 'bandpass', fs=FS_RAW, output='sos')

def load(path):
    m = sio.loadmat(path + '.set', squeeze_me=True, struct_as_record=False)
    n, p = int(m['nbchan']), int(m['pnts'])
    d = np.fromfile(path + '.fdt', '<f4').reshape(p, n).T if os.path.getsize(path + '.fdt') == 4 * n * p else None
    if d is None: raise IOError(path + ': fdt size mismatch')
    labs = [str(c.labels) for c in m['chanlocs']]
    ev = m['event']; ev = ev if hasattr(ev, '__len__') else [ev]
    return d, labs, [(str(e.type), float(e.latency)) for e in ev], int(m['srate'])

def prep(d, labs):
    idx = [labs.index('ECG1' if c == 'ECG' else c) for c in CH]
    x = d[idx].astype(np.float64)
    nanfix = 0
    for k in range(x.shape[0]):
        bad = ~np.isfinite(x[k])
        if bad.any():
            nanfix += int(bad.sum()); x[k, bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[k, ~bad])
    x = sosfiltfilt(SOS_E, x, axis=1)                      # 0.5-45 Hz zero phase (also the anti-alias band-limit)
    x = resample_poly(x, 1, DEC, axis=1, window=('kaiser', 8.0))  # FIR antialias polyphase 500->100 Hz
    return x.astype(np.float32), nanfix

def wins(x, a, b):
    out = []; k = 0
    while a + (k + 1) * T <= b: out.append((x[:, a + k * T:a + (k + 1) * T], k * WIN)); k += 1
    return out

def ok(w): return np.isfinite(w).all() and (w.std(axis=1) > 1e-6).all()

def main():
    nb = sio.loadmat(os.path.join(RAW, 'notebook.mat'))['notebook'][0, 0]
    subs = sorted(int(d[4:]) for d in os.listdir(RAW) if d.startswith('sub-'))
    X, y, sub, blk, tt, ses, pos = [], [], [], [], [], [], []
    R, rsub, rord, rblk, rt, rses, rkind, rpos, rnext = [], [], [], [], [], [], [], [], []
    bid = 0; dropped_task = dropped_rest = nanfix = 0; table = []; blkinfo = []
    for s in subs:
        sj = nb['SBJ_%d' % s][0, 0]
        for se in (1, 2, 3):
            order = [int(v) for v in sj['SESS_%d' % se][0, 0]['Order'].ravel()]
            # some per-subject zips unpack as sub-XX/ses-*, others as sub-XX/sub-XX/ses-*; RS and N-back files may sit in either
            cands = [os.path.join(RAW, 'sub-%02d' % s, 'ses-S%d' % se, 'eeg'), os.path.join(RAW, 'sub-%02d' % s, 'sub-%02d' % s, 'ses-S%d' % se, 'eeg')]
            def find(f):
                for c in cands:
                    if os.path.exists(os.path.join(c, f + '.set')) and os.path.exists(os.path.join(c, f + '.fdt')): return os.path.join(c, f)
                return None
            if not all(find(f) for f in list(LEVELS) + [r[0] for r in RS]):
                print('skip incomplete', s, se); continue
            first = order[0]; first_blk = -1
            lvl_blocks = {}
            for f, lv in LEVELS.items():
                d, labs, ev, fs0 = load(find(f)); assert fs0 == FS_RAW
                x, nf = prep(d, labs); nanfix += nf
                ends = sorted(l for t, l in ev if t == ('6012', '6112', '6212')[lv])
                starts = sorted(l for t, l in ev if t == ('6011', '6111', '6211')[lv])
                trials = sorted(l for t, l in ev if len(t) == 4 and t[:2] == '6%d' % lv and t[2] == '2' and t[3] in '123')
                assert len(ends) == 3, (s, se, f, len(ends))
                # block start = first trial onset after the LAST block-start marker preceding each block end (some files carry a duplicate
                # 6x11 marker ~4 s before; instruction screens precede the first trial); end = block-end marker
                st, en = [], []
                for e_ in ends:
                    b0 = max(l for l in starts if l < e_)
                    st.append(min(l for l in trials if l >= b0)); en.append(e_)
                p = order.index(NB_TASK[f]) + 1
                for a, b in zip(st, en):
                    bid += 1; lvl_blocks.setdefault(lv, []).append(bid)
                    a0 = int(round(a / DEC)); b0 = int(round(b / DEC))
                    n0 = 0
                    for w, t0 in wins(x, a0, b0):
                        if not ok(w): dropped_task += 1; continue
                        X.append(w); y.append(lv); sub.append(s); blk.append(bid); tt.append(t0); ses.append(se); pos.append(p); n0 += 1
                    blkinfo.append((s, se, lv, bid, p, n0))
            if first in NB_TASK.values(): first_blk = lvl_blocks[LEVEL_OF_TASK[first]][0]
            for f, pp, kd in RS:
                d, labs, ev, fs0 = load(find(f)); x, nf = prep(d, labs); nanfix += nf
                for w, t0 in wins(x, int(0.5 * FS), x.shape[1]):   # skip first 0.5 s (filter edge)
                    if not ok(w): dropped_rest += 1; continue
                    R.append(w); rsub.append(s); rord.append(pp * 2 + kd); rt.append(t0); rses.append(se); rkind.append(kd); rpos.append(pp)
                    rblk.append(first_blk if pp == 0 else -1); rnext.append(NEXT[first] if pp == 0 else -1)
            names = {1: 'PVT', 2: 'Flanker', 3: '2back', 4: '1back', 5: '0back', 6: 'MATBe', 7: 'MATBm', 8: 'MATBd'}
            table.append((s, se, [names[o] for o in order]))
        print('sub', s, 'N', len(X), 'R', len(R), flush=True)
    y = np.array(y, np.int64); rsub = np.array(rsub, np.int64)
    notes = (f'COG-BCI N-back (Hinss et al. 2023, Zenodo 7413650, CC BY 4.0). Levels 0/1/2-back (classes 0,1,2), 3 blocks of ~2 min per level per session (events 6x11/6x12 = block start/end), '
             f'3 sessions/subject one week apart. Task order across the 8 tasks of a session (PVT, Flanker, 0/1/2-back, MATB easy/medium/difficult) is pseudorandomised per subject and session (Database Notebook); '
             f'the 3 blocks of one level are contiguous. Signals: ECG (electrode named ECG1, left 5th intercostal) + 9 EEG channels {EEG} (Cz not recorded for sub 1-9; EEG ref=common/as provided), 500 Hz, units as stored in the .fdt (EEGLAB, microvolts). '
             f'Filter: zero-phase 4th-order Butterworth 0.5-45 Hz on the 500 Hz record of each file, then polyphase FIR decimation by {DEC} (Kaiser beta 8) to {FS:g} Hz. No amplitude normalisation. '
             f'Windows {WIN:g} s (T={T}), non-overlapping from block start, partial trailing window dropped. t = window start from block start. Windows with non-finite or flat (std<1e-6) channel dropped: task {dropped_task}, rest {dropped_rest}; non-finite samples linearly interpolated: {nanfix}. '
             f'Rest: four 1-min resting-state files per session: RS_Beg_EO, RS_Beg_EC (start of session) and RS_End_EO, RS_End_Ec (end). r_order within session = 2*pos+kind (pos 0 begin/1 end, kind 0 EO/1 EC); the true acquisition order of EO vs EC is not documented, so r_order 0/1 among beginning rests is by convention. First 0.5 s of each rest file skipped. '
             f'There is NO rest between blocks: r_block = first n-back block of the session for the Beginning rests IF the first task of that session is an n-back level, else -1 (End rests always -1). r_next = code of the first task after the beginning rest (0-2 n-back, 3-5 MATB e/m/d, 6 PVT, 7 Flanker; -1 for End rests). '
             f'Extra keys: session (1-3), task_pos (1-8 position of the block file in the session order), r_session, r_kind (0 EO,1 EC), r_pos (0 begin,1 end), r_next. Block ids unique across all subjects/sessions. Subjects: {subs}.')
    np.savez_compressed(OUT, X=np.stack(X), y=y, ycont=y.astype(np.float32), subject=np.array(sub, np.int64), block=np.array(blk, np.int64), t=np.array(tt, np.float32),
        R=np.stack(R), r_subject=rsub, r_order=np.array(rord, np.int64), r_block=np.array(rblk, np.int64), r_t=np.array(rt, np.float32),
        channels=np.array(CH), modality=np.array(MOD), fs=FS, win_s=WIN, classes=np.array(['0-back', '1-back', '2-back']), notes=notes,
        session=np.array(ses, np.int64), task_pos=np.array(pos, np.int64), r_session=np.array(rses, np.int64), r_kind=np.array(rkind, np.int64), r_pos=np.array(rpos, np.int64), r_next=np.array(rnext, np.int64))
    with open(OUT.replace('.npz', '_order_table.json'), 'w') as f: json.dump({'table': table, 'blocks': blkinfo}, f)
    print('X', X[0].shape, 'N per class', np.bincount(y), 'R per subj', {int(k): int((rsub == k).sum()) for k in subs}, 'dropped', dropped_task, dropped_rest, 'nanfix', nanfix)

if __name__ == '__main__': main()
