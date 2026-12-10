#!/usr/bin/env python3
"""USGS Watershed Boundary Dataset (WBD): HUC8 and HUC12 polygons for the HUC2 regions that touch Utah.

    python scripts/download_wbd.py --out $R/wbd                  # HU2 14 15 16 17 (Utah)
    python scripts/download_wbd.py --out $R/wbd --hu2 16

Source: one File Geodatabase per HU2 region on the National Map S3 bucket
    https://prd-tnm.s3.amazonaws.com/StagedProducts/Hydrography/WBD/HU2/GDB/WBD_<HU2>_HU2_GDB.zip
Output: <out>/<HU2>/WBDHU{8,12}.parquet (EPSG:4269, 2D, lower-case column names). Regions already
written are skipped. The zip and the unzipped GDB are deleted unless --keep.
"""
from __future__ import annotations

import argparse
import shutil
import time
import zipfile
from pathlib import Path

import requests

URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Hydrography/WBD/HU2/GDB/WBD_{hu2}_HU2_GDB.zip"


def log(msg: str) -> None:
    print(f"[wbd {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url: str, dest: Path, tries: int = 8) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True,
                              timeout=300) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            break
        except Exception as e:  # network errors: back off and resume
            wait = min(5 * 2 ** k, 300)
            log(f"retry {k + 1}/{tries} in {wait}s ({e})")
            time.sleep(wait)
    else:
        raise RuntimeError(f"failed to download {url}")
    part.rename(dest)
    log(f"saved {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
    return dest


def main() -> int:
    import pyogrio

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="e.g. $R/wbd")
    ap.add_argument("--hu2", nargs="+", default=["14", "15", "16", "17"])
    ap.add_argument("--levels", nargs="+", type=int, default=[8, 12])
    ap.add_argument("--keep", action="store_true", help="keep the zip and the GDB")
    args = ap.parse_args()
    for hu2 in [h.zfill(2) for h in args.hu2]:
        root = args.out / hu2
        if all((root / f"WBDHU{l}.parquet").exists() for l in args.levels):
            log(f"HU2 {hu2}: already done")
            continue
        log(f"HU2 {hu2}: download")
        zp = download(URL.format(hu2=hu2), args.out / "_zips" / f"WBD_{hu2}_HU2_GDB.zip")
        tmp = root / "_gdb"
        with zipfile.ZipFile(zp) as zf:
            for n in zf.namelist():
                if not str((tmp / n).resolve()).startswith(str(tmp.resolve())):
                    raise RuntimeError(f"unsafe path in zip: {n}")
            zf.extractall(tmp)
        gdb = sorted(tmp.rglob("*.gdb"))[0]
        for lvl in args.levels:
            g = pyogrio.read_dataframe(gdb, layer=f"WBDHU{lvl}")
            g.columns = [c if c == "geometry" else c.lower() for c in g.columns]
            g = g.set_geometry(g.geometry.force_2d())
            g.to_parquet(root / f"WBDHU{lvl}.parquet", index=False)
            log(f"HU2 {hu2}: WBDHU{lvl} {len(g):,} rows")
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
            zp.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
