"""Selectively download COG-BCI (Zenodo 7413650, CC BY 4.0) members from per-subject zips via HTTP range.
Only N-back (zero/one/twoBACK) and resting-state (COGBCI_KEEP env, comma list of name substrings) sets are fetched; PVT/Flanker are skipped.
Usage: python -I fetch_cogbci.py OUTDIR SUBJ [SUBJ ...]   (never executes anything from the download)"""
import sys, os, io, zipfile, requests, time
URL = "https://zenodo.org/records/7413650/files/sub-%02d.zip"
KEEP = tuple(os.environ.get("COGBCI_KEEP", "BACK,RS_").split(","))
class RangeFile(io.RawIOBase):
    def __init__(s, url):
        s.url, s.pos = url, 0
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        s.size = int(r.headers["Content-Range"].split("/")[1]); s.n = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else s.pos + o if w == 1 else s.size + o; return s.pos
    def read(s, n=-1):
        if n < 0 or s.pos + n > s.size: n = s.size - s.pos
        if n <= 0: return b""
        for k in range(5):
            try:
                r = requests.get(s.url, headers={"Range": f"bytes={s.pos}-{s.pos+n-1}"}, timeout=120)
                if r.status_code == 206: break
            except Exception: pass
            time.sleep(5 * (k + 1))
        else: raise IOError("range failed")
        s.pos += len(r.content); s.n += len(r.content); return r.content
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)
def main(out, subs):
    for sj in subs:
        rf = RangeFile(URL % sj); z = zipfile.ZipFile(io.BufferedReader(rf, 1 << 20))
        if sj == subs[0] and not os.environ.get("QUIET"):
            for i in z.infolist():
                print(i.filename, i.file_size, i.compress_size, i.compress_type)
        for i in z.infolist():
            base = os.path.basename(i.filename)
            if i.is_dir() or not any(k in base for k in KEEP) or not base.endswith((".set", ".fdt")): continue
            dst = os.path.normpath(os.path.join(out, i.filename))
            if not dst.startswith(os.path.abspath(out) + os.sep): continue  # zip-slip guard
            if os.path.exists(dst) and os.path.getsize(dst) == i.file_size: continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(i) as f, open(dst + ".part", "wb") as g:
                while True:
                    b = f.read(1 << 22)
                    if not b: break
                    g.write(b)
            os.rename(dst + ".part", dst)
        print("done sub", sj, "bytes fetched", rf.n, flush=True)
if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), [int(a) for a in sys.argv[2:]])
