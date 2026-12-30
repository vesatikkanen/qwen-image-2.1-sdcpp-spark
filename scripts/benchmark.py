#!/usr/bin/env python3
"""Smoke test + warm benchmark for Qwen-Image-2.1 Turbo on stable-diffusion.cpp sd-server.

Stdlib only (no pip installs). Run on the Spark or anywhere that can reach sd-server:

    python3 scripts/benchmark.py --url http://127.0.0.1:8368 --api-key "$SDCPP_API_KEY"
    python3 scripts/benchmark.py --url http://192.168.2.103:8368 --api-key ... --runs 5
    python3 scripts/benchmark.py --url http://127.0.0.1:8368 --status      # only inspect the server
    python3 scripts/benchmark.py --url http://127.0.0.1:8368 --prompt "a red fox in snow" --width 1344 --height 768

It uses the same native async API the LLM gateway uses:
    POST /sdcpp/v1/img_gen  -> 202 {id}
    GET  /sdcpp/v1/jobs/{id} -> queued | generating | completed | failed | cancelled

The first run after a server start is reported separately (warm-up); the steady-state
numbers are the ones to compare with ComfyUI Turbo on qspark04 (~9.3 s for 1024x1024).
Generated PNGs are saved to ./qwen-test-output/ (override with --output-dir).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PROMPT = (
    "A photorealistic close-up portrait of an elderly fisherman with weathered skin and a grey beard, "
    "standing on a wooden pier at golden hour, shallow depth of field, 85mm lens, natural skin texture, "
    "soft warm rim light, highly detailed"
)

# Fixed 8-step Turbo schedule (same values as the built-in qwen-image-21-turbo recipe).
TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]


class SdServerError(Exception):
    pass


def _request(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None,
             method: str | None = None, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise SdServerError(f"{req.get_method()} {url} -> HTTP {exc.code}: {_format_error(body)}") from exc
    except urllib.error.URLError as exc:
        raise SdServerError(f"Cannot reach {url}: {exc.reason}") from exc


def _format_error(body: str) -> str:
    try:
        payload = json.loads(body)
    except ValueError:
        return body[:800]
    if isinstance(payload, dict):
        parts = []
        if payload.get("error"):
            parts.append(str(payload["error"]))
        if payload.get("code"):
            parts.append(f"code={payload['code']}")
        if payload.get("message"):
            parts.append(str(payload["message"]))
        if parts:
            return "; ".join(parts)
    return body[:800]


class SdServer:
    def __init__(self, base_url: str, api_key: str = "", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get_json(self, path: str) -> dict:
        raw = _request(self.base_url + path, headers=self._headers(), timeout=self.timeout)
        return json.loads(raw)

    def post_json(self, path: str, payload: dict | None = None) -> dict:
        headers = self._headers()
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        raw = _request(self.base_url + path, data=data, headers=headers, method="POST", timeout=self.timeout)
        return json.loads(raw) if raw else {}

    def submit(self, body: dict) -> str:
        job = self.post_json("/sdcpp/v1/img_gen", body)
        job_id = job.get("id")
        if not job_id:
            raise SdServerError(f"unexpected submit response: {job}")
        return str(job_id)

    def wait(self, job_id: str, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        last_stage = None
        while True:
            job = self.get_json(f"/sdcpp/v1/jobs/{job_id}")
            status = job.get("status")
            if status in ("completed", "failed", "cancelled"):
                return job
            progress = job.get("progress") or {}
            stage = progress.get("stage")
            if stage and stage != last_stage:
                last_stage = stage
            if time.monotonic() > deadline:
                raise SdServerError(f"job {job_id} still {status} after {timeout:.0f}s")
            time.sleep(0.25)


def build_body(args: argparse.Namespace, seed: int) -> dict:
    return {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "width": args.width,
        "height": args.height,
        "seed": seed,
        "batch_count": 1,
        "output_format": "png",
        "preview": "none",
        "sample_params": {
            "sample_method": args.sampler,
            "sample_steps": len(TURBO_SIGMAS) - 1,
            "custom_sigmas": TURBO_SIGMAS,
            "guidance": {"txt_cfg": args.cfg},
        },
    }


def show_status(server: SdServer) -> int:
    try:
        caps = server.get_json("/sdcpp/v1/capabilities")
        files = server.get_json("/sdcpp/v1/model-files")
        status = server.get_json("/sdcpp/v1/models/status")
    except SdServerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    model = caps.get("model") or {}
    runtime = caps.get("runtime") or {}
    print(f"model            : {model.get('name')} ({model.get('stem')})")
    print(f"runtime state    : {runtime.get('state')}  recipe={runtime.get('recipe')}  origin={runtime.get('origin')}")
    print(f"runtime models   : {json.dumps(runtime.get('models') or {}, sort_keys=True)}")
    print(f"models/status    : state={status.get('state')} recipe={status.get('recipe')} revision={status.get('revision')}")
    print(f"generation modes : {caps.get('supported_modes')}  current={caps.get('current_mode')}")
    print(f"limits           : {json.dumps(caps.get('limits') or {}, sort_keys=True)}")
    installed = [f for f in (files.get("files") or []) if isinstance(f, dict)]
    print("installed files  :")
    for item in sorted(installed, key=lambda f: str(f.get("id"))):
        print(f"  - {item.get('category'):<18} {item.get('id')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("SDCPP_URL", "http://127.0.0.1:8368"),
                        help="sd-server base URL (default: %(default)s)")
    parser.add_argument("--api-key", default=os.environ.get("SDCPP_API_KEY", ""),
                        help="sd-server API key (default: $SDCPP_API_KEY)")
    parser.add_argument("--status", action="store_true", help="only print server/model status and exit")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--seed", type=int, default=42, help="base seed; run i uses seed+i (default: %(default)s)")
    parser.add_argument("--runs", type=int, default=3, help="timed runs after the warm-up run (default: %(default)s)")
    parser.add_argument("--warmup", type=int, default=1, help="untimed warm-up runs (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-job timeout in seconds")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "qwen-test-output"))
    args = parser.parse_args(argv)

    server = SdServer(args.url, args.api_key)
    if args.status:
        return show_status(server)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"sd-server        : {args.url}")
    print(f"request          : {args.width}x{args.height}, {len(TURBO_SIGMAS) - 1} steps (turbo sigmas), cfg {args.cfg}, sampler {args.sampler}")
    print(f"runs             : {args.warmup} warm-up + {args.runs} timed")
    print()

    timings: list[float] = []
    total_runs = args.warmup + args.runs
    for index in range(total_runs):
        seed = args.seed + index
        body = build_body(args, seed)
        started = time.monotonic()
        try:
            job_id = server.submit(body)
            job = server.wait(job_id, args.timeout)
        except SdServerError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        elapsed = time.monotonic() - started
        label = "warm-up" if index < args.warmup else f"run {index - args.warmup + 1}"
        if job.get("status") != "completed":
            error = job.get("error") or {}
            print(f"{label:<8} FAILED status={job.get('status')} code={error.get('code')} message={error.get('message')}", file=sys.stderr)
            return 1
        images = ((job.get("result") or {}).get("images")) or []
        if not images:
            print(f"{label:<8} FAILED: completed job has no images", file=sys.stderr)
            return 1
        png = base64.b64decode(images[0]["b64_json"])
        path = out_dir / f"sdcpp-{job_id}-seed{seed}.png"
        path.write_bytes(png)
        print(f"{label:<8} {elapsed:6.2f} s  seed={seed}  {len(png) / 1024 / 1024:.2f} MB  job={job_id}  -> {path}")
        if index >= args.warmup:
            timings.append(elapsed)

    if timings:
        print()
        print(f"steady-state     : min {min(timings):.2f} s, avg {sum(timings) / len(timings):.2f} s, max {max(timings):.2f} s over {len(timings)} run(s)")
        print("compare          : ComfyUI Turbo on qspark04 measured ~9.3 s for 1024x1024 (same prompt class)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
