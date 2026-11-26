"""Download a local GGUF model for the agent (one-off; needs internet).

    python get_model.py                # balanced default (2.5 GB)
    python get_model.py --tier fast    # 1.9 GB
    python get_model.py --tier best    # 4.7 GB, strongest reasoning
    python get_model.py --list

Afterwards the agent runs fully offline.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

from pdfagent import config as C

BASE = "https://huggingface.co/{repo}/resolve/main/{filename}"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download(url: str, dest: Path) -> None:
    """Streaming download with resume support and a progress line."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0

    req = urllib.request.Request(url, headers={"User-Agent": "pdfagent/1.0"})
    if done:
        req.add_header("Range", f"bytes={done}-")
        print(f"  resuming at {human(done)}")

    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0)) + done
        mode = "ab" if done else "wb"
        start, last = time.time(), 0.0
        with open(part, mode) as fh:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                fh.write(buf)
                done += len(buf)
                now = time.time()
                if now - last > 0.5:
                    last = now
                    speed = done / max(now - start, 1e-6)
                    pct = (100 * done / total) if total else 0
                    sys.stdout.write(
                        f"\r  {pct:5.1f}%  {human(done)} / {human(total)}"
                        f"  at {human(speed)}/s   ")
                    sys.stdout.flush()
    sys.stdout.write("\n")
    os.replace(part, dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default=C.DEFAULT_TIER, choices=list(C.MODEL_TIERS))
    ap.add_argument("--embed", action="store_true",
                    help="download the semantic-search model (118 MB)")
    ap.add_argument("--list", action="store_true", help="show the tiers and exit")
    args = ap.parse_args()

    if args.list:
        print("\nChat models (pick one):\n")
        for name, spec in C.MODEL_TIERS.items():
            mark = " (default)" if name == C.DEFAULT_TIER else ""
            here = (C.MODELS_DIR / spec["filename"]).exists()
            print(f"  {name:9s}{mark:11s}{spec['gb']:5.2f} GB  "
                  f"{spec['speed']:18s} {'[installed]' if here else ''}")
            print(f"  {'':20s}{spec['note']}")
            print(f"  {'':20s}{spec['filename']}\n")
        spec = C.EMBED_MODEL
        here = (C.MODELS_DIR / spec["filename"]).exists()
        print("Semantic search model (recommended, used alongside any of the above):\n")
        print(f"  --embed             {spec['gb']:5.2f} GB  "
              f"{'':18s} {'[installed]' if here else ''}")
        print(f"  {'':20s}{spec['note']}\n")
        return 0

    spec = C.EMBED_MODEL if args.embed else C.MODEL_TIERS[args.tier]
    dest = C.MODELS_DIR / spec["filename"]
    if dest.exists():
        print(f"Already present: {dest}  ({dest.stat().st_size / 1e9:.2f} GB)")
        return 0

    url = BASE.format(repo=spec["repo"], filename=spec["filename"])
    label = "embedding model" if args.embed else f"tier '{args.tier}'"
    print(f"\n{label}: {spec['filename']}  (~{spec['gb']:.2f} GB)")
    print(f"  from {spec['repo']}")
    try:
        download(url, dest)
    except KeyboardInterrupt:
        print("\n  interrupted - rerun this command to resume.")
        return 130
    except Exception as exc:
        print(f"\n  download failed: {exc}")
        return 1

    print(f"\nSaved to {dest}")
    print("Now run:  python ask.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
