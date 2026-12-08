#!/usr/bin/env python3
"""Verify that the standalone B2 snapshot and its original sources are unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    manifest = json.loads((HERE / "SOURCE_MANIFEST.json").read_text())
    failures = []
    for item in manifest["files"]:
        expected = item["sha256"]
        for role, path in (
            ("copy", HERE / item["copy"]),
            ("source", REPO / item["source"]),
        ):
            if not path.is_file():
                failures.append(f"MISSING {role}: {path}")
            else:
                actual = sha256(path)
                if actual != expected:
                    failures.append(
                        f"HASH_MISMATCH {role}: {path} expected={expected} actual={actual}"
                    )
    if failures:
        print("FAILED")
        print("\n".join(failures))
        return 1
    print(f"PASS: {len(manifest['files'])} copied files and original sources match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
