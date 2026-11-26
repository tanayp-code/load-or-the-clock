# COG-BCI (N-back) rest-anchored windows: data note

Builder: `exp/data/build_cogbci.py`; downloader: `exp/data/fetch_cogbci.py`. Output: `data_built/cogbci_rest_windows.npz`
(+ `cogbci_rest_windows_order_table.json`). Raw files: `data_raw/cogbci/` (9.2 GB, outside git).

## Source, licence, access
- COG-BCI database, Hinss, Jahanpour, Somon, Pluchon, Dehais, Roy (Toulouse/ISAE-SUPAERO; ethics CER 2021-342). Zenodo record
  https://zenodo.org/records/7413650 (DOI 10.5281/zenodo.7413650). Licence: CC BY 4.0. Open, no login, no request form.
  Accessed 2026-11-09. Whole record 31.7 GB (29 subject zips of ~1.1 GB, BIDS-like, EEGLAB .set/.fdt).
- We took subjects 1-20 only (first 20 of 29), and only the N-back (zeroBACK, oneBACK, twoBACK) and the four resting-state files of each of the
  3 sessions. The fetcher reads members out of the zips by HTTP range requests (Zenodo supports them), so PVT, Flanker and MATB were not downloaded
  (sub-01 additionally holds a few MATB/RS files from an aborted first pass). Aggregate speed with 6-10 parallel streams was 1.2-4 MB/s
  (a single stream only ~0.2-0.35 MB/s, below the 0.5 MB/s threshold, hence the parallel streams).
- Also saved: `COG-BCI_info.pdf`, `triggerlist.txt`, `notebook.mat` (task order per subject/session) next to the data.
- Nothing from the download was executed: only `scipy.io.loadmat` (MATLAB v5 .set headers) and `np.fromfile` (float32 .fdt).

## Quoted evidence (COG-BCI_info.pdf, Tasks section)
- Order randomisation: "For each participant and session, the order of tasks was pseudorandomized and is reported in the Database Notebook."
  The 8 task files per session are PVT, Flanker, 2-back, 1-back, 0-back, MATB easy, MATB medium, MATB difficult, in a per-subject,
  per-session shuffled order (notebook.mat, `SBJ_x.SESS_y.Order`; table below). Within a task file the three blocks of one n-back level
  are contiguous: "Participants completed three blocks of each a 0-back, a 1-back and a 2-back condition ( for a total of 9 blocks)", "The total
  time to complete 3 blocks of one condition was 6 minutes". So the order of LEVELS is randomised across files; order of the 3 blocks within a level is not an issue (same level).
- Rest structure: "a resting state (one minute of eyes open and one minute of eyes closed) was collected at the beginning and the end of each
  session." Files: RS_Beg_EO, RS_Beg_EC, RS_End_EO, RS_End_Ec. There is NO rest between task blocks.
- Sessions: "three individual sessions ... (spaced exactly one week apart)". Signals: 64-channel ActiCHamp EEG at 500 Hz, ECG on electrode 10
  (named ECG1/ECG; left fifth intercostal). No EDA, respiration or gaze. "For participants 1-9, electrode Cz could not be recorded".
- Level order is therefore randomised, not strictly counterbalanced: realised mean position of each level among the 8 tasks (60 sessions):
  0-back 4.70, 1-back 4.80, 2-back 4.02 (2-back slightly earlier; position histograms below). The only "counterbalancing" evidence is the word pseudorandomized.

## What the npz contains
- 10 channels: ECG + 9 EEG (Fz, F3, F4, C3, C4, Pz, P3, P4, Oz). 100 Hz, 10 s windows (T=1000), non-overlapping, from first trial onset to block end marker.
  Filter: zero-phase Butterworth 0.5-45 Hz, then polyphase FIR decimation 500->100 Hz. Units as in file (microvolts; ECG std ~360, EEG std 7-25). No normalisation.
- Classes 0/1/2 = 0-back/1-back/2-back; y = ycont (ordinal). block = unique id per 2-min block (540 blocks). subject 1..20; extra keys: session, task_pos
  (position 1-8 of the n-back file among the session's tasks), r_session, r_kind (0 EO, 1 EC), r_pos (0 begin, 1 end), r_next.
- Rest: 5 windows x 4 files x 3 sessions = 60 R windows per subject (1200 total); r_order = 2*pos+kind within the session (0 BegEO, 1 BegEC, 2 EndEO, 3 EndEC);
  the true acquisition order of EO vs EC is not documented (trigger codes only), so 0/1 are by convention. The first 0.5 s of each rest file is skipped.
- r_block: only the beginning rests can precede a task, and only the first task of the session. r_block = id of the FIRST block of the first task when the session starts with
  an n-back file (24 of 60 sessions, 240 beginning-rest windows: upcoming class 0: 80, 1: 60, 2: 100), else -1; End rests always -1.
  r_next gives the first task for all beginning rests (0-2 n-back, 3-5 MATB e/m/d, 6 PVT, 7 Flanker; window counts per first task are in the npz).
  Consequence for the drift control: a rest-only classifier of the upcoming level has only 240 labelled windows (24 sessions), low power, but since the upcoming level is randomised,
  above-chance prediction there would not be explainable by a fixed ascending order.
  Caveat: a rest is NOT immediately before each block, and the rest is once per session, not per block, so the CL-Drive design (rest before every level) does not transfer one-to-one. Session-level
  rest normalisation with RS_Beg is the natural analogue; compare against normalising with RS_End (carry-over) and with a shuffled-position reference.

## Counts
- X (4995, 10, 1000): windows per class 1665 / 1665 / 1665; 495 blocks of 9 windows (96 s, 48 trials x 2 s) and 45 blocks of 12 windows (~123 s; only subjects 1-4, some sessions, which used a slower trial timing). Dropped flat/non-finite windows: 0 task, 0 rest; non-finite samples interpolated: 0.
- Windows per subject: sub-01 297, sub-02..04 270, sub-05..20 243 (all classes equal within subject).
- Rest windows per subject: 60 (20 per session). 20 subjects x 3 sessions = 60 sessions.

## Caveats
- ECG at 100 Hz is crude for HRV (R peaks blurred); the raw record is 500 Hz if you want to rebuild at 250 Hz (change DEC/FS in the builder).
- Different blocks within a session are separated by only seconds and different tasks, no rest: block-level drift within a session is still possible,
  but its order is randomised across sessions, which is exactly what the control needs.
- 20 of 29 subjects kept for the ~10 GB budget; sub 21-29 can be fetched with `fetch_cogbci.py` and are picked up automatically by the builder.
- N-back load labels are task-defined (no per-block NASA-TLX; the dataset has KSS/RSME questionnaires only), difficulty effect of 0 vs 1-back is small.
- Some zips unpack as sub-XX/ses-* and others as sub-XX/sub-XX/ses-*: the builder checks both.

## Candidates considered (not chosen)
- Shin et al. 2018 Sci Data (TU Berlin EEG+NIRS n-back 0/2/3): search summary of the paper says "0->2->3->2->3->0->3->0->2" counterbalanced within each session
  (three sessions, same sequence for every subject), but PMC was not fetchable from here (reCAPTCHA) and there is no ECG/EDA (EEG, NIRS, EOG), so not verified further or downloaded.
- MAUS (IEEE DataPort, 22 subjects, ECG/PPG/GSR, n-back): requires a free IEEE account to download; level order not verified (documentation PDF behind the DataPort page). STOP per rules.
- Attention and Cognitive Workload (figshare 28184417): ECG/EDA/EEG/resp, rests, but page returned HTTP 403 and order of difficulty levels unclear.
- UNIVERSE (Zenodo 10371068): no ECG. CLARE: host unclear.

## Per-subject task order (sessions 1, 2, 3; position 1 -> 8)
| subject | session 1 | session 2 | session 3 |
|---|---|---|---|
| 1 | 1back > MATBe > 2back > PVT > 0back > MATBm > Flanker > MATBd | MATBd > MATBe > 2back > PVT > MATBm > Flanker > 0back > 1back | 2back > 0back > Flanker > MATBe > MATBd > PVT > 1back > MATBm |
| 2 | 0back > MATBm > 2back > MATBe > 1back > Flanker > MATBd > PVT | MATBe > 1back > 2back > MATBd > 0back > PVT > MATBm > Flanker | 0back > MATBe > MATBm > PVT > 2back > MATBd > Flanker > 1back |
| 3 | 0back > PVT > MATBd > 1back > 2back > MATBm > Flanker > MATBe | MATBm > 2back > MATBd > Flanker > 1back > MATBe > 0back > PVT | MATBm > 1back > MATBe > 0back > 2back > Flanker > MATBd > PVT |
| 4 | PVT > MATBm > MATBe > MATBd > 2back > 0back > Flanker > 1back | PVT > 2back > 1back > MATBm > MATBd > 0back > Flanker > MATBe | MATBe > 2back > PVT > MATBm > 1back > Flanker > MATBd > 0back |
| 5 | MATBe > MATBm > PVT > 1back > 0back > 2back > Flanker > MATBd | Flanker > PVT > MATBe > MATBd > MATBm > 1back > 0back > 2back | MATBd > Flanker > MATBe > PVT > 0back > 2back > MATBm > 1back |
| 6 | Flanker > PVT > MATBd > 2back > 1back > 0back > MATBm > MATBe | MATBd > 0back > 2back > MATBm > PVT > Flanker > MATBe > 1back | 0back > 2back > PVT > 1back > MATBm > MATBd > Flanker > MATBe |
| 7 | PVT > Flanker > 2back > MATBe > 0back > 1back > MATBd > MATBm | 2back > PVT > MATBm > 1back > MATBe > MATBd > Flanker > 0back | MATBd > Flanker > 0back > PVT > MATBm > 2back > MATBe > 1back |
| 8 | 1back > PVT > MATBd > 2back > 0back > MATBe > MATBm > Flanker | 2back > PVT > Flanker > MATBm > MATBd > 0back > MATBe > 1back | 2back > MATBm > MATBd > PVT > MATBe > 1back > 0back > Flanker |
| 9 | 2back > MATBe > MATBd > 1back > MATBm > 0back > Flanker > PVT | PVT > MATBm > 0back > Flanker > MATBd > MATBe > 1back > 2back | 2back > Flanker > PVT > 1back > MATBm > MATBd > MATBe > 0back |
| 10 | MATBd > MATBm > PVT > Flanker > 0back > 2back > 1back > MATBe | 1back > MATBe > PVT > 0back > MATBd > MATBm > 2back > Flanker | 2back > MATBm > MATBe > Flanker > PVT > 1back > 0back > MATBd |
| 11 | MATBd > MATBm > MATBe > 1back > 2back > Flanker > 0back > PVT | PVT > MATBm > Flanker > 0back > 1back > 2back > MATBe > MATBd | MATBe > 2back > MATBm > Flanker > 0back > MATBd > 1back > PVT |
| 12 | MATBe > Flanker > MATBm > 1back > PVT > 0back > 2back > MATBd | PVT > 2back > MATBe > Flanker > MATBm > 1back > 0back > MATBd | PVT > MATBd > MATBe > 0back > 1back > 2back > Flanker > MATBm |
| 13 | PVT > 1back > MATBe > 2back > Flanker > 0back > MATBm > MATBd | 2back > MATBm > 1back > MATBe > MATBd > Flanker > 0back > PVT | PVT > 1back > MATBe > MATBm > Flanker > MATBd > 2back > 0back |
| 14 | Flanker > 0back > MATBe > MATBd > MATBm > PVT > 2back > 1back | Flanker > 1back > MATBm > MATBe > 2back > MATBd > PVT > 0back | MATBe > 2back > MATBm > MATBd > 0back > PVT > Flanker > 1back |
| 15 | MATBd > Flanker > PVT > MATBe > 0back > 2back > 1back > MATBm | Flanker > MATBe > 1back > MATBm > 0back > 2back > PVT > MATBd | 0back > PVT > MATBm > 1back > 2back > MATBd > Flanker > MATBe |
| 16 | 1back > MATBe > 2back > 0back > MATBm > Flanker > PVT > MATBd | 0back > MATBe > PVT > Flanker > MATBm > 2back > 1back > MATBd | 1back > 2back > MATBd > MATBm > PVT > MATBe > 0back > Flanker |
| 17 | PVT > MATBm > MATBd > MATBe > 1back > 0back > Flanker > 2back | 2back > MATBd > Flanker > 0back > 1back > MATBe > MATBm > PVT | PVT > MATBe > 0back > 2back > 1back > MATBm > Flanker > MATBd |
| 18 | 0back > 2back > MATBd > MATBe > PVT > Flanker > 1back > MATBm | MATBe > 0back > 1back > MATBd > MATBm > PVT > 2back > Flanker | MATBe > 2back > MATBm > MATBd > 0back > PVT > Flanker > 1back |
| 19 | 0back > Flanker > 2back > MATBe > 1back > PVT > MATBm > MATBd | PVT > 1back > Flanker > 0back > 2back > MATBd > MATBm > MATBe | 1back > PVT > MATBm > MATBd > 0back > Flanker > 2back > MATBe |
| 20 | PVT > 0back > 1back > Flanker > 2back > MATBm > MATBd > MATBe | 2back > MATBm > MATBd > 0back > 1back > MATBe > PVT > Flanker | Flanker > PVT > MATBd > MATBm > 1back > 2back > 0back > MATBe |

### Position histogram of each n-back level (sessions starting at position 1..8)
- 0-back: 8 5 3 8 13 8 10 5; 1-back: 6 6 5 9 12 5 7 10; 2-back: 10 10 8 4 9 10 6 3
