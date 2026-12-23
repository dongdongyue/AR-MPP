"""Fetch the pinned Task 3 file and verify it before publication."""

from pathlib import Path
import hashlib
import os
import tempfile
import urllib.request

BENCHMARK_URL = (
    "https://raw.githubusercontent.com/lbs-researcher/LBS-IntentBench/"
    "053d241f143ee7225b441452b3835883624edccf/"
    "data/task3_gmt/next_step_mobility_prediction.csv"
)


def download_if_missing(path, expected_sha256):
    if path.exists():
        print("Using local Task 3 CSV. Checking SHA-256.", flush=True)
        return
    print("Downloading LBS-IntentBench Task 3 (37.35 MB, CC BY-NC 4.0)...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        digest = hashlib.sha256()
        with (
            urllib.request.urlopen(BENCHMARK_URL, timeout=60) as src,
            tmp.open("wb") as dst,
        ):
            while chunk := src.read(1024 * 1024):
                if dst.tell() + len(chunk) > 37_345_650:
                    raise ValueError("Download exceeds the pinned CSV size.")
                digest.update(chunk)
                dst.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Downloaded CSV failed SHA-256 verification.")
        # Publish only verified bytes, without overwriting a concurrent download.
        os.link(tmp, path)
