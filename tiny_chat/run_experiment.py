#!/usr/bin/env python3
"""Ask five questions with one GGUF chat model and embed every response twice."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")
DEFAULT_SERVER = ROOT / "vendor" / "llama.cpp-bin" / "llama-b10549" / "llama-server"
DEFAULT_OUTPUT = ROOT / "results" / "experiment.json"

QUESTIONS = [
    {
        "id": "q1",
        "topic": "python_iteration",
        "text": "Explain how a Python list comprehension relates to a for-loop, and give one small example.",
    },
    {
        "id": "q2",
        "topic": "python_iteration",
        "text": "Explain when Python's map() function and a for-loop can produce equivalent results, with one small example.",
    },
    {
        "id": "q3",
        "topic": "photosynthesis",
        "text": "Explain how photosynthesis stores sunlight as chemical energy.",
    },
    {
        "id": "q4",
        "topic": "photosynthesis",
        "text": "Explain the role of chlorophyll in turning light into usable energy for a plant.",
    },
    {
        "id": "q5",
        "topic": "european_history",
        "text": "Explain why the Treaty of Versailles contributed to political instability in Europe.",
    },
]

SYSTEM_PROMPT = (
    "You are a concise teaching assistant. Answer accurately in exactly three complete sentences. "
    "Do not use headings or bullet points."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def post_json(url: str, payload: dict[str, object], timeout: float = 180.0) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_until_ready(base_url: str, process: subprocess.Popen[str], timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    last_error = "server did not answer"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as response:
                body = json.loads(response.read().decode("utf-8"))
                if body.get("status") == "ok":
                    return
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for llama-server: {last_error}")


@contextmanager
def llama_server(
    executable: Path,
    model_path: Path,
    port: int,
    log_path: Path,
    embedding: bool,
    context_tokens: int,
) -> Iterator[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(executable),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "-c",
        str(context_tokens),
        "-ngl",
        "99",
    ]
    if embedding:
        command.extend(["--embedding", "--embd-normalize", "2"])
    else:
        command.extend(["--reasoning", "off"])

    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=executable.parent,
            start_new_session=True,
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            wait_until_ready(base_url, process)
            yield base_url
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)


def model_path(model: dict[str, object]) -> Path:
    model_id = str(model["id"])
    if model_id.startswith("qwen"):
        folder = "qwen3.5-0.8b"
    elif model_id.startswith("embeddinggemma"):
        folder = "embeddinggemma-300m"
    else:
        folder = "bge-small-en-v1.5"
    return ROOT / "models" / folder / str(model["filename"])


def run_chat(base_url: str, model_id: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for question in QUESTIONS:
        result = post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question["text"]},
                ],
                "temperature": 0.2,
                "top_p": 0.9,
                "seed": 114,
                "max_tokens": 220,
                "stream": False,
            },
        )
        choice = result["choices"][0]
        response = str(choice["message"]["content"]).strip()
        records.append(
            {
                **question,
                "response": response,
                "finish_reason": choice.get("finish_reason"),
                "usage": result.get("usage", {}),
            }
        )
        print(f"Generated {question['id']}: {len(response.split())} words")
    return records


def run_embeddings(
    base_url: str,
    model: dict[str, object],
    records: list[dict[str, object]],
) -> dict[str, object]:
    prefix = str(model.get("input_prefix", ""))
    inputs = [prefix + str(record["response"]) for record in records]
    result = post_json(
        f"{base_url}/v1/embeddings",
        {"model": model["id"], "input": inputs, "encoding_format": "float"},
    )
    ordered = sorted(result["data"], key=lambda row: int(row["index"]))
    vectors = [row["embedding"] for row in ordered]
    if len(vectors) != len(records):
        raise RuntimeError(f"Expected {len(records)} embeddings, received {len(vectors)}")
    dimensions = len(vectors[0])
    expected_dimensions = int(model["dimensions"])
    if dimensions != expected_dimensions:
        raise RuntimeError(f"Expected {expected_dimensions} dimensions, received {dimensions}")
    print(f"Embedded {len(vectors)} responses with {model['label']} ({dimensions} dimensions)")
    return {
        "model": model,
        "input_format": f"{prefix}{{response}}" if prefix else "{response}",
        "vectors": {record["id"]: vector for record, vector in zip(records, vectors)},
        "usage": result.get("usage", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    chat_model = manifest["models"]["chat"]
    embedding_models = manifest["models"]["embedding"]
    all_models = [chat_model, *embedding_models]

    if not args.server.is_file():
        raise FileNotFoundError(f"llama-server not found: {args.server}")
    for model in all_models:
        path = model_path(model)
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}. Run tiny_chat/download_models.py first.")
        if not args.skip_hash_check:
            actual = sha256(path)
            if actual != model["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {path}: {actual}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.output.parent / "logs"
    started = time.perf_counter()

    with llama_server(
        args.server,
        model_path(chat_model),
        8090,
        log_dir / "chat_server.log",
        embedding=False,
        context_tokens=4096,
    ) as base_url:
        responses = run_chat(base_url, str(chat_model["id"]))

    embedding_results: dict[str, object] = {}
    for offset, model in enumerate(embedding_models, start=1):
        with llama_server(
            args.server,
            model_path(model),
            8090 + offset,
            log_dir / f"{model['id']}_server.log",
            embedding=True,
            context_tokens=int(model["context_tokens"]),
        ) as base_url:
            embedding_results[str(model["id"])] = run_embeddings(base_url, model, responses)

    output = {
        "experiment": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "chat_settings": {
                "system_prompt": SYSTEM_PROMPT,
                "temperature": 0.2,
                "top_p": 0.9,
                "seed": 114,
                "max_tokens": 220,
                "independent_conversations": True,
            },
            "distance_metric": "cosine distance = 1 - cosine similarity",
            "same_topic_pairs": [["q1", "q2"], ["q3", "q4"]],
        },
        "runtime": manifest["runtime"],
        "chat_model": chat_model,
        "responses": responses,
        "embeddings": embedding_results,
    }
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

