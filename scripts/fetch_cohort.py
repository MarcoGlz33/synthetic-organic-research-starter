"""Download the eligible E0 cohort NWB files with size checks and hash records.

Reads the expected sizes from evidence/cohort_file_sizes.json and the eligible
cells from experiments/E0_cell_prior_transfer/eligibility_lock.json. Cells
ineligible for every budget are skipped. Each file streams to a .part file,
must match the expected byte count exactly, and is then renamed into
data/cohort/<specimen_id>.nwb. Existing files are never replaced. A re-run
skips any file whose size and recorded hash already match, so it can resume.

The SHA256 recorded here is the first-acquisition hash: Allen publishes sizes
but not hashes. Writes evidence/cohort_raw_downloads.json after every file.
Opens no recording; it only moves bytes.
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/cohort"
MANIFEST = ROOT / "evidence/cohort_raw_downloads.json"
CHUNK = 1 << 20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(entries):
    MANIFEST.write_text(json.dumps({
        "note": "First-acquisition SHA256 values; Allen publishes sizes, not hashes.",
        "files": entries,
        "total_bytes_downloaded": sum(e["bytes_transferred"] for e in entries.values()),
    }, indent=2) + "\n", encoding="utf-8")


def fetch(row, dest):
    tmp = dest.with_suffix(".part")
    n, h, start = 0, hashlib.sha256(), time.perf_counter()
    try:
        with urllib.request.urlopen(row["url"], timeout=60) as r, tmp.open("wb") as f:
            length = int(r.headers.get("Content-Length", "0"))
            if length != row["bytes"]:
                raise ValueError(f"remote size {length} != expected {row['bytes']}; reaudit first")
            while True:
                b = r.read(CHUNK)
                if not b:
                    break
                n += len(b)
                if n > row["bytes"]:
                    raise ValueError("more bytes than expected")
                f.write(b)
                h.update(b)
        if n != row["bytes"]:
            raise ValueError(f"truncated: {n} of {row['bytes']} bytes")
        tmp.replace(dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return n, h.hexdigest(), time.perf_counter() - start


def main():
    sizes = {r["specimen_id"]: r for r in json.loads(
        (ROOT / "evidence/cohort_file_sizes.json").read_text(encoding="utf-8"))}
    lock = json.loads((ROOT / "experiments/E0_cell_prior_transfer/eligibility_lock.json").read_text(encoding="utf-8"))
    wanted = [int(s) for s, c in lock["cells"].items()
              if any(b["status"] != "ineligible" for b in c["budgets"].values())]
    skipped = [int(s) for s in lock["cells"] if int(s) not in wanted]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"] if MANIFEST.exists() else {}
    print(f"{len(wanted)} files, {sum(sizes[s]['bytes'] for s in wanted):,} bytes; skipping ineligible {skipped}", flush=True)

    for i, sid in enumerate(wanted, 1):
        row, dest = sizes[sid], OUT_DIR / f"{sid}.nwb"
        known = entries.get(str(sid))
        if dest.exists():
            if known and dest.stat().st_size == row["bytes"] and sha256_file(dest) == known["sha256"]:
                print(f"[{i}/{len(wanted)}] {sid}: present and verified", flush=True)
                continue
            raise SystemExit(f"{dest} exists but is not a verified download; refusing to replace it")
        n, digest, elapsed = fetch(row, dest)
        entries[str(sid)] = {
            "specimen_id": sid, "file_id": row["file_id"], "url": row["url"], "bytes": n,
            "bytes_transferred": n, "sha256": digest, "path": f"data/cohort/{sid}.nwb",
            "downloaded": time.strftime("%Y-%m-%d"), "elapsed_seconds": round(elapsed, 1),
        }
        write_manifest(entries)
        print(f"[{i}/{len(wanted)}] {sid}: {n:,} bytes in {elapsed:.0f}s, sha256 {digest[:12]}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
