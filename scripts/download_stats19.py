#!/usr/bin/env python3
"""Download and verify the archived STATS19 source inputs."""

import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "data" / "raw_stats19"
MANIFEST = ROOT / "data" / "raw_stats19_manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text())
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        output = OUTDIR / entry["filename"]
        if output.exists() and sha256(output) == entry["sha256"]:
            print(f"  [verified] {output.name}")
            continue
        temporary = output.with_suffix(output.suffix + ".part")
        print(f"  [download] {output.name}")
        urllib.request.urlretrieve(entry["url"], temporary)
        if temporary.stat().st_size != entry["bytes"] or sha256(temporary) != entry["sha256"]:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Source verification failed for {output.name}")
        temporary.replace(output)
    print("All source files downloaded and verified.")


if __name__ == "__main__":
    main()
