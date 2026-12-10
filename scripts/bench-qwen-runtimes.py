"""Compare cold and warm Qwen chat on one local GGUF in temporary GPU containers."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4


HTTP = build_opener(ProxyHandler({}))
PROMPT = "Describe an oak supply crate in one short sentence."
ALIAS = "qwen3.5:9b"
CONTEXT = 32768
TOOL = {
    "type": "function",
    "function": {"name": "name_asset", "description": "Record the asset name", "parameters": {
        "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
    }},
}
SCHEMA = {
    "type": "object", "properties": {"asset": {"type": "string", "enum": ["crate"]}},
    "required": ["asset"], "additionalProperties": False,
}


def docker(*args):
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, timeout=40).stdout.strip()


def request(base, path, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    return HTTP.open(Request(base + path, data=payload, headers={"Content-Type": "application/json"}), timeout=120)


def get_json(base, path):
    with request(base, path) as response:
        return json.load(response)


def wait_ready(container, base, backend):
    path = {"ollama": "/api/version", "llama": "/health", "mistral": "/v1/models"}[backend]
    until = time.monotonic() + 120
    while time.monotonic() < until:
        try:
            get_json(base, path)
            return ALIAS if backend == "ollama" else get_json(base, "/v1/models")["data"][0]["id"]
        except (URLError, KeyError, ValueError, IndexError, ConnectionError):
            if docker("inspect", "--format", "{{.State.Running}}", container) != "true":
                break
            time.sleep(0.25)
    raise RuntimeError(f"{backend} did not become ready")


def body_for(backend, model, prompt, stream):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": stream}
    if backend == "ollama":
        body.update(think=False, keep_alive="5m", options={"num_ctx": CONTEXT, "temperature": 0, "num_predict": 48})
    else:
        body.update(temperature=0, max_tokens=48, chat_template_kwargs={"enable_thinking": False})
    return body


def stream_text(base, backend, model, startup):
    path = "/api/chat" if backend == "ollama" else "/v1/chat/completions"
    started = time.monotonic()
    first, chars, report = None, 0, {}
    with request(base, path, body_for(backend, model, PROMPT, True)) as response:
        for line in response:
            line = line.strip()
            if backend != "ollama":
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                line = line[6:]
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            if backend == "ollama":
                text = chunk.get("message", {}).get("content") or ""
                if chunk.get("done"):
                    report["server_load_ms"] = (chunk.get("load_duration") or 0) / 1e6
                    report["completion_tokens"] = chunk.get("eval_count")
            else:
                choices = chunk.get("choices") or []
                text = (choices[0].get("delta", {}).get("content") or "") if choices else ""
                if chunk.get("timings"):
                    report["completion_tokens"] = chunk["timings"].get("predicted_n")
            if text:
                first = first if first is not None else time.monotonic()
                chars += len(text)
    if first is None:
        raise RuntimeError("The runtime returned no visible text")
    return {**report, "first_token_ms": round(1000 * (first - started)),
            "start_to_first_token_ms": round(1000 * (first - startup)),
            "request_total_ms": round(1000 * (time.monotonic() - started)), "visible_chars": chars}


def check_features(base, backend, model):
    path = "/api/chat" if backend == "ollama" else "/v1/chat/completions"
    tool_body = body_for(backend, model, "Call name_asset with the name Oak Crate. Use the tool.", False)
    tool_body["tools"] = [TOOL]
    json_body = body_for(backend, model, 'Return a JSON object with asset set to "crate".', False)
    if backend == "ollama":
        json_body["format"] = SCHEMA
    else:
        json_body["response_format"] = {"type": "json_schema", "json_schema": {"name": "asset", "schema": SCHEMA}}

    def message(body):
        with request(base, path, body) as response:
            value = json.load(response)
        return value["message"] if backend == "ollama" else value["choices"][0]["message"]

    features = {}
    try:
        calls = message(tool_body).get("tool_calls") or []
        function = calls[0]["function"] if calls else {}
        args = function.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        features["tool_call"] = function.get("name") == "name_asset" and args.get("name") == "Oak Crate"
    except (ValueError, KeyError, HTTPError) as error:
        features["tool_call_error"] = str(error)
    try:
        features["structured_json"] = json.loads(message(json_body)["content"]) == {"asset": "crate"}
    except (ValueError, KeyError, HTTPError) as error:
        features["structured_json_error"] = str(error)
    return features


def shorten_diagnostic_line(line, limit=1200):
    if len(line) <= limit:
        return line
    error_marker = re.search(r"(?i)\b(?:error|failed|failure|panic|weight|tensor)\b", line)
    if error_marker:
        start = max(0, error_marker.start() - 200)
        if start + limit > len(line):
            start = len(line) - limit
        return line[start:start + limit]
    marker = "...<truncated>..."
    retained = limit - len(marker)
    beginning = retained // 2
    ending = retained - beginning
    return f"{line[:beginning]}{marker}{line[-ending:]}"


def container_command(args, backend, blob, digest):
    if args.model_store_volume is not None:
        model_store_mount = [
            "--mount",
            f"type=volume,source={args.model_store_volume},target=/weights,readonly",
        ]
        model_path = f"/weights/store/blobs/sha256-{digest}"
    else:
        model_store_mount = []
        model_path = "/bench/Qwen3.5-9B-Q4_K_M.gguf"
        model_mount = [
            "--mount",
            f"type=bind,source={blob},target={model_path},readonly",
        ]

    if backend == "ollama":
        if args.model_store_volume is not None:
            weights_mount = model_store_mount
            ollama_models = "/weights/store"
        else:
            weights_mount = [
                "--mount",
                f"type=bind,source={args.models},target=/weights,readonly",
            ]
            ollama_models = "/weights"
        return [
            *weights_mount,
            "-e", f"OLLAMA_MODELS={ollama_models}",
            "-e", "OLLAMA_HOST=0.0.0.0:8080",
            "-e", "OLLAMA_NUM_PARALLEL=1",
            "-e", "OLLAMA_FLASH_ATTENTION=true",
            "-e", "OLLAMA_KV_CACHE_TYPE=f16",
            args.ollama_image,
            "serve",
        ]
    if backend == "llama":
        weights_mount = model_store_mount if args.model_store_volume is not None else model_mount
        return [
            *weights_mount,
            args.llama_image,
            "--model", model_path,
            "--host", "0.0.0.0",
            "--port", "8080",
            "--ctx-size", str(CONTEXT),
            "--parallel", "1",
            "--n-gpu-layers", "all",
            "--jinja",
            "--reasoning", "off",
            "--alias", ALIAS,
        ]

    weights_mount = model_store_mount if args.model_store_volume is not None else model_mount
    memory_options = []
    if args.mistral_bounded_cache:
        memory_options = ["--kv-cache", f"{CONTEXT}tokens", "--max-prefill-chunk-tokens", "128", "--prefix-cache-n", "0"]
    return [
        *weights_mount,
        "--mount", f"type=bind,source={args.mistral_dir},target=/qa,readonly",
        "-e", "LD_LIBRARY_PATH=/qa:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
        "-e", "HF_HUB_OFFLINE=1",
        "--entrypoint", "/qa/mistralrs",
        args.mistral_image,
        "serve",
        "-f", model_path,
        "--format", "gguf",
        "--host", "0.0.0.0",
        "--port", "8080",
        "--max-model-len", str(CONTEXT),
        "--max-seqs", "1",
        *memory_options,
    ]


def trial(args, backend, blob, digest):
    name = f"ludium-qwen-qa-{uuid4().hex[:12]}"
    base = f"http://127.0.0.1:{args.port}"
    started = time.monotonic()
    row = {"backend": backend}
    if backend == "mistral" and args.mistral_bounded_cache:
        row["kv_cache_tokens"] = CONTEXT
        row["prefill_chunk_tokens"] = 128
        row["prefix_cache"] = False
    # Keep a failed container long enough to read its diagnostic log, then remove it ourselves.
    container = docker("run", "--detach", "--name", name, "--gpus", "all", "--publish", f"127.0.0.1:{args.port}:8080",
                       *container_command(args, backend, blob, digest))
    if not re.fullmatch(r"[a-f0-9]{64}", container):
        raise RuntimeError("Docker did not return a container ID")
    try:
        model = wait_ready(container, base, backend)
        row["ready_ms"] = round(1000 * (time.monotonic() - started))
        row["cold"] = stream_text(base, backend, model, started)
        row["warm"] = stream_text(base, backend, model, time.monotonic())
        row.update(check_features(base, backend, model))
        if backend == "ollama":
            row["ollama_residency"] = [
                {key: entry.get(key) for key in ("size", "size_vram", "context_length")}
                for entry in get_json(base, "/api/ps")["models"]
            ]
    except Exception as error:
        row["error"] = str(error)
        logs = subprocess.run(["docker", "logs", "--tail", "20", container], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        row["diagnostic"] = [
            shorten_diagnostic_line(line)
            for line in (logs.stdout + logs.stderr).splitlines()[-12:]
        ]
    finally:
        stopping = time.monotonic()
        docker("rm", "--force", container)
        row["stop_ms"] = round(1000 * (time.monotonic() - stopping))
    return row


def digest_argument(value):
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise argparse.ArgumentTypeError("digest must be 64 lowercase hexadecimal characters")
    return value


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--models",
        type=lambda path: Path(path).resolve(),
        help="local Ollama models directory, mounted with the existing Windows bind mode",
    )
    source.add_argument(
        "--model-store-volume",
        help="existing Docker volume mounted read-only at /weights",
    )
    parser.add_argument(
        "--digest",
        type=digest_argument,
        help="64 lowercase hex SHA-256 for the model blob in --model-store-volume",
    )
    parser.add_argument("--mistral-dir", type=lambda path: Path(path).resolve(), required=True, help="extracted Linux CUDA mistral.rs release")
    parser.add_argument("--llama-image", required=True, help="local llama.cpp server-cuda Docker image ID")
    parser.add_argument("--ollama-image", default="ollama/ollama:latest")
    parser.add_argument("--mistral-image", default="docker-direct3d")
    parser.add_argument("--mistral-bounded-cache", action="store_true", help="size mistral.rs KV for one full-context request and leave workspace for prefill")
    parser.add_argument("--backend", action="append", choices=("ollama", "llama", "mistral"))
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.model_store_volume is not None and not args.model_store_volume.strip():
        parser.error("--model-store-volume must not be empty")
    if args.model_store_volume is not None and args.digest is None:
        parser.error("--digest is required with --model-store-volume")
    if args.models is not None and args.digest is not None:
        parser.error("--digest can only be used with --model-store-volume")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    return args


def main():
    args = parse_arguments()
    if args.model_store_volume is not None:
        digest = args.digest
        full_digest = f"sha256:{digest}"
        blob = None
    else:
        manifest = json.loads((args.models / "manifests/registry.ollama.ai/library/qwen3.5/9b").read_text(encoding="utf-8"))
        layer = next(layer for layer in manifest["layers"] if layer["mediaType"] == "application/vnd.ollama.image.model")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", layer["digest"]):
            raise RuntimeError("Invalid model digest in the local Ollama manifest")
        full_digest = layer["digest"]
        digest = full_digest.removeprefix("sha256:")
        blob = args.models / "blobs" / full_digest.replace(":", "-")
        if blob.stat().st_size != layer["size"]:
            raise RuntimeError("The model blob size differs from the Ollama manifest")

    rows = []
    backends = args.backend or ["ollama", "llama", "mistral"]
    for repeat in range(args.repeats):
        offset = repeat % len(backends)
        run_order = backends[offset:] + backends[:offset]
        for backend in run_order:
            rows.append(trial(args, backend, blob, digest))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
            report = {
                "model": ALIAS,
                "digest": full_digest,
                "context": CONTEXT,
                "runs": rows,
            }
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
