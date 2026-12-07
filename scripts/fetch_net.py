#!/usr/bin/env python3
# Tulpar — Verified NNUE Network Fetcher
# Copyright (C) 2026 Seref Gul
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_FILE = "tulpar_gen3_best.nnue"
DEFAULT_SHA256 = "9a2c914d0aaea967999fea2d9aedc8ba5a4af984cca069307dbeb20e985f324e"
DEFAULT_URL = "https://github.com/Resfiu/tulpar-engine/releases/download/net-tulp3/tulpar_gen3_best.nnue"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch and verify Tulpar NNUE network weights")
    ap.add_argument("--file", default=DEFAULT_FILE, help="Output network filename")
    ap.add_argument("--sha256", default=os.environ.get("NNUE_SHA256", DEFAULT_SHA256), help="Expected SHA-256 hex digest")
    ap.add_argument("--url", default=os.environ.get("NNUE_URL", DEFAULT_URL), help="Download URL if local file is missing")
    ap.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 verification (for custom local nets)")
    args = ap.parse_args()

    target = Path(args.file)
    expected = args.sha256.strip().lower()

    if target.exists():
        if args.skip_hash or not expected:
            print(f"[NET OK] Using local network: {target}")
            return 0
        got = sha256_file(target)
        if got == expected:
            print(f"[NET OK] Local {target} verified (SHA-256 match)")
            return 0
        print(f"[NET WARN] Local {target} SHA-256 mismatch (got {got}, expected {expected}); re-downloading...", file=sys.stderr)

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    print(f"[NET FETCH] Downloading {args.url} -> {target}")
    try:
        req = urllib.request.Request(args.url, headers={"User-Agent": "Tulpar-NNUE-Fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
    except Exception as exc:
        if part.exists():
            part.unlink()
        print(f"[NET ERROR] Failed to download {args.url}: {exc}", file=sys.stderr)
        print(f"[NET HINT] Place {target} manually or override NNUE_URL=<url>.", file=sys.stderr)
        return 1

    if not args.skip_hash and expected:
        got = sha256_file(part)
        if got != expected:
            part.unlink()
            print(f"[NET ERROR] SHA-256 mismatch! got={got} expected={expected}", file=sys.stderr)
            return 1

    os.replace(part, target)
    print(f"[NET OK] Downloaded and verified {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
