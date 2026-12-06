#!/usr/bin/env python3
"""Download the exact GGUF files declared in model_manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "tiny-chat-csci114/1.0"})
    with urllib.request.urlopen(request) as response, partial.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0"))
        copied = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
            copied += len(block)
            if total:
                print(f"\r{target.name}: {copied / total:6.1%}", end="", flush=True)
    print()
    shutil.move(partial, target)


def model_target(model: dict[str, object]) -> Path:
    model_id = str(model["id"])
    if model_id.startswith("qwen"):
        folder = "qwen3.5-0.8b"
    elif model_id.startswith("embeddinggemma"):
        folder = "embeddinggemma-300m"
    else:
        folder = "bge-small-en-v1.5"
    return ROOT / "models" / folder / str(model["filename"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    models = [manifest["models"]["chat"], *manifest["models"]["embedding"]]

    for model in models:
        target = model_target(model)
        if not target.exists():
            if args.verify_only:
                print(f"MISSING {target}", file=sys.stderr)
                return 1
            print(f"Downloading {model['repository']} / {model['filename']}")
            download(str(model["download_url"]), target)
        actual = sha256(target)
        expected = str(model["sha256"])
        if actual != expected:
            print(f"SHA-256 mismatch for {target}\nexpected {expected}\nactual   {actual}", file=sys.stderr)
            return 1
        print(f"OK {target.relative_to(ROOT)} {actual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

