#!/usr/bin/env python3
"""Build or verify SHA-256 manifest.json over all repository source, data, doc, and trace files."""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE = {".git", "__pycache__", "manifest.json", "crosscheck_bin"}


def collect_files() -> dict[str, str]:
    out = {}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE)
        for fn in sorted(filenames):
            if fn in EXCLUDE or fn.endswith(".pyc") or fn.endswith(".pyo"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, ROOT).replace(os.sep, "/")
            h = hashlib.sha256()
            with open(full, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            out[rel] = h.hexdigest()
    return out


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    mpath = os.path.join(ROOT, "manifest.json")
    cur = collect_files()
    if mode == "build":
        with open(mpath, "w") as f:
            json.dump({"schema": "pc-manifest/1", "files": cur}, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"manifest.json built: {len(cur)} files")
        return 0
    if mode == "verify":
        with open(mpath) as f:
            saved = json.load(f)["files"]
        if saved != cur:
            added = sorted(set(cur) - set(saved))
            removed = sorted(set(saved) - set(cur))
            changed = sorted(k for k in set(cur) & set(saved) if cur[k] != saved[k])
            print(f"MANIFEST MISMATCH: added={added} removed={removed} changed={changed}")
            return 1
        print(f"manifest.json verified: {len(cur)} files OK")
        return 0
    print("Usage: build_manifest.py [build|verify]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
