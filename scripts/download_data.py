"""Download OpenNeuro ds003517 (Cavanagh & Castellanos 2016, video-game EEG) from the public S3 bucket.

Standard library only (works on macOS / Windows / Linux).

Usage (from the repo root):
    python scripts/download_data.py                 # everything (~6.7 GB)
    python scripts/download_data.py --subjects 001 002
    python scripts/download_data.py --only-metadata # small files only (no EEG .fdt/.set)
Already-downloaded files with the right size are skipped, so you can re-run it after an interruption.
"""
import argparse, sys, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
DS = "ds003517"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

def list_objects(prefix):
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token: q["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(q)}") as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s3:Contents", NS):
            yield c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)
        if root.findtext("s3:IsTruncated", namespaces=NS) != "true": break
        token = root.findtext("s3:NextContinuationToken", namespaces=NS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=DS, help="output folder (default: ./ds003517)")
    ap.add_argument("--subjects", nargs="*", help="e.g. 001 002 (default: all)")
    ap.add_argument("--only-metadata", action="store_true", help="skip .set/.fdt EEG files")
    a = ap.parse_args()
    out = Path(a.target)
    keep = lambda k: True
    if a.subjects:
        subs = {f"sub-{s.zfill(3)}/" for s in a.subjects}
        keep = lambda k: not k.startswith("sub-") or any(k.startswith(s) for s in subs)
    files = [(k[len(DS) + 1:], n) for k, n in list_objects(DS + "/") if not k.endswith("/")]
    files = [(k, n) for k, n in files if keep(k) and not (a.only_metadata and k.endswith((".set", ".fdt")))]
    total = sum(n for _, n in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB -> {out.resolve()}")
    done = 0
    for i, (k, n) in enumerate(files, 1):
        dst = out / k
        if dst.exists() and not dst.is_symlink() and dst.stat().st_size == n:
            done += n; continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink(): dst.unlink()          # git-annex pointer from a git clone
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(f"{BUCKET}/{DS}/{urllib.parse.quote(k)}", tmp)
        tmp.replace(dst); done += n
        print(f"[{i}/{len(files)}] {done / 1e9:5.2f}/{total / 1e9:.2f} GB  {k}")
    print("done")

if __name__ == "__main__":
    sys.exit(main())
