"""Stream a .tar.gz from a URL and keep only the small files (no full download on disk).

Usage: python -I stream_extract_small.py <url> <out_dir> <max_bytes>
Writes <out_dir>/_members.tsv (every member name, size) and <out_dir>/files/<member> for small files.
"""
import os
import sys
import tarfile
import time
import urllib.request

url, out, max_bytes = sys.argv[1], os.path.abspath(sys.argv[2]), int(sys.argv[3])
os.makedirs(out, exist_ok=True)
files_root = os.path.join(out, "files")


class Counting:
    def __init__(self, raw):
        self.raw, self.n, self.t0, self.last = raw, 0, time.time(), 0

    def read(self, k=-1):
        b = self.raw.read(k)
        self.n += len(b)
        if self.n - self.last > 256 << 20:
            self.last = self.n
            el = time.time() - self.t0
            with open(os.path.join(out, "_progress.txt"), "w") as p:
                p.write(f"{self.n/1e9:.2f} GB read, {self.n/1e6/max(el,1):.1f} MB/s, {el/60:.1f} min\n")
        return b


req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
resp = urllib.request.urlopen(req, timeout=120)
src = Counting(resp)
with open(os.path.join(out, "_members.tsv"), "w", encoding="utf-8") as listing, \
        tarfile.open(fileobj=src, mode="r|gz") as tf:
    for m in tf:
        listing.write(f"{m.name}\t{m.size}\t{'file' if m.isfile() else 'other'}\n")
        listing.flush()
        if not (m.isfile() and m.size <= max_bytes):
            continue
        dest = os.path.normpath(os.path.join(files_root, m.name.lstrip("/\\")))
        if not dest.startswith(files_root + os.sep):
            continue  # refuse path traversal
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        f = tf.extractfile(m)
        with open(dest, "wb") as g:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                g.write(b)
with open(os.path.join(out, "_progress.txt"), "a") as p:
    p.write(f"DONE {src.n/1e9:.2f} GB\n")
