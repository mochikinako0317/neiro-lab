"""Download the two external datasets (not redistributed in this repository).

  python3 py/fetch_data.py

1. Marjieh et al. 2024 consonance data, OSF project 83w2b (no licence set on OSF ->
   not redistributed here). Only the per-experiment CSVs are extracted.
2. DaMuSc (McBride, Passmore & Tlusty), data CC BY 4.0, pinned to commit 9a4589b.
"""
import hashlib, os, urllib.request, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OSF_URL = "https://osf.io/download/cd4w6/"
OSF_MD5 = "4c3ad2661d7ba63185acb2a428fb598b"
DAMUSC_SHA = "9a4589b99d229691fbefd99b4174e39814789a16"
DAMUSC_FILES = {"Data/measured_scales.csv": "59d7bfbf67043011f85ef3d0343d1bd1",
                "Metadata/column_key.csv": None, "LICENSE.md": None}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get(url, path):
    if not os.path.exists(path):
        print("download", url)
        urllib.request.urlretrieve(url, path)
    return path


def main():
    osf = os.path.join(ROOT, "data/raw/osf"); os.makedirs(osf, exist_ok=True)
    z = get(OSF_URL, os.path.join(osf, "consonance-and-timbre-data.zip"))
    assert md5(z) == OSF_MD5, "OSF zip checksum mismatch"
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if "/data-csv/" in m.filename and m.filename.endswith(".csv"):
                zf.extract(m, os.path.join(osf, "ext"))
    dm = os.path.join(ROOT, "data/raw/damusc"); os.makedirs(dm, exist_ok=True)
    for f, h in DAMUSC_FILES.items():
        p = get(f"https://raw.githubusercontent.com/jomimc/DaMuSc/{DAMUSC_SHA}/{f}", os.path.join(dm, os.path.basename(f)))
        if h:
            assert md5(p) == h, f"{f} checksum mismatch"
    print("ok")


if __name__ == "__main__":
    main()
