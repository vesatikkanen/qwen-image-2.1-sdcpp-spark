# Qwen-Image-2.1 Turbo on a DGX Spark with stable-diffusion.cpp (sd-server)

Self-hosted **Turbo** image generation and instruction-based image editing with
[Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) running in
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) `sd-server` inside a container on a
single NVIDIA DGX Spark (GB10, 128 GB unified memory, compute capability 12.1).

This is the **Turbo half** of the Qumio image stack:

| Variant | Host | Runtime | Model | Used when |
|---|---|---|---|---|
| **Turbo** (default) | **qspark03** (192.168.2.103):8368 | **this repo** — `sd-server` in Docker | `qwen_image_2.1_turbo_int8_convrot.safetensors`, fixed 8-step sigma schedule | default for every image request |
| Base | qspark04 (192.168.2.104):8188 | [qwen-image-2.1-spark](https://github.com/vesatikkanen/qwen-image-2.1-spark) — ComfyUI | `qwen_image_2.1_int8_convrot.safetensors`, 25 steps | only when the user explicitly asks for the slower/base model |

The Qumio **LLM gateway** (`provider: "sdcpp"`) talks to `sd-server` through its native async API
(`POST /sdcpp/v1/img_gen` → poll `GET /sdcpp/v1/jobs/{id}`), so nothing else changes for clients: VS Code
Copilot / the Copilot app keep calling the same gateway endpoint and the gateway routes Turbo requests here.

```
┌──────────────────────────────┐   OpenAI-style /v1/images + chat tool   ┌──────────────────────────────┐
│ VS Code / Copilot app / CLI  │ ──────────────────────────────────────▶ │  Qumio LLM gateway (:8201)   │
└──────────────────────────────┘                                         │  provider "sdcpp"            │
                                                                         └───────┬──────────────┬───────┘
                                                       Turbo (default)           │              │  base (explicit request)
                                                                                 ▼              ▼
                                              ┌──────────────────────────────────────┐  ┌──────────────────────────────┐
                                              │ qspark03 (192.168.2.103):8368        │  │ qspark04 (192.168.2.104):8188│
                                              │ container qwen-image-sdcpp           │  │ ComfyUI (qwen-image-2.1-spark)│
                                              │ sd-server + Qwen-Image-2.1 Turbo     │  │ Qwen-Image-2.1 base          │
                                              └──────────────────────────────────────┘  └──────────────────────────────┘
```

## Why a container, and is it slower?

No. The container runs the same CUDA kernels on the same GPU; Docker only adds a thin namespace
boundary. The model files are bind-mounted read-only from the host (`./data/models` → `/models`), so
nothing is copied into the image and the weights are read straight from disk. The only cost is a
one-time image build (compiling ggml + sd.cpp for `sm_121a`), which is cached in Docker layers.

## Repository layout

```
install.sh                     one-shot installer: .env + models + image build + start
docker-compose.yml             runs sd-server (port 8368, GPU, read-only models, health check)
Dockerfile                     multi-stage build: CUDA 13.0.3 devel -> sd-server -> CUDA runtime
docker/entrypoint.sh           turns SDCPP_* env vars into sd-server flags
scripts/lib.sh                 shared paths, pinned sd.cpp/ggml/CUTLASS commits, model list with SHA-256
scripts/benchmark.py           stdlib-only smoke test + warm benchmark against sd-server
deploy/install-service.sh      installs/starts/removes the systemd unit (docker compose up --wait)
deploy/qwen-image-sdcpp.service.example   reference systemd unit
.env.example                   copy to .env (install.sh does this and generates SDCPP_API_KEY)
```

## 1. Install on qspark03

Requirements: DGX Spark (aarch64 Linux, NVIDIA GB10, CUDA 13 capable driver), Docker Engine with the
Compose plugin, the NVIDIA Container Toolkit (`nvidia` runtime), `git`, `curl`, ~40 GB free disk
(models ~15.2 GB + Docker build cache/image ~15–20 GB).

```bash
ssh <you>@qspark03
git clone https://github.com/vesatikkanen/qwen-image-2.1-sdcpp-spark.git
cd qwen-image-2.1-sdcpp-spark
./install.sh
```

`install.sh` is idempotent and resumable:

1. Checks OS/arch, Docker + Compose, `nvidia-smi`, the `nvidia` Docker runtime, free disk.
2. Creates `.env` from `.env.example` with a random `SDCPP_API_KEY` (kept if `.env` already exists).
3. Downloads the three model files into `./data/models/...` with `curl -C -` (resume) and verifies
   size + SHA-256.
4. Builds the container image (`docker compose build`). The first build compiles ggml + sd.cpp for
   `sm_121a` and takes a while; later builds reuse the Docker layer cache.
5. Starts the container and waits until the model is loaded and the API answers.

### Model files (Turbo only, ~15.2 GB)

| Component | File | Size |
|---|---|---|
| Diffusion model (Turbo, int8 convrot) | `diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` | 7.26 GB |
| Text encoder (w4a8, includes vision for edits) | `text_encoders/qwen3vl_8b_w4a8.safetensors` | 6.31 GB |
| VAE (bf16) | `vae/qwen_image_2.1_vae_bf16.safetensors` | 0.68 GB |
| **Total** | | **~15.2 GB** |

All three come from [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) and are
the same files ComfyUI uses on qspark04. The non-distilled base checkpoint is **not** needed here
(qspark04 keeps serving it); `./install.sh --base` downloads it anyway if you ever want to run
`SDCPP_VARIANT=base` on this host.

### Memory note

The Turbo weights are ~15.2 GB. On the GB10 the GPU and CPU share one unified memory pool, so the
weights, the text-encoder activations and the VAE decode buffers all come from the same budget. If the
Spark has ~23 GB free, that fits, but it is tight: keep other GPU/RAM consumers off qspark03, and do
not pass `--offload-to-cpu` (it is not used here). If you hit out-of-memory errors, lower
`SDCPP_MAX_VRAM` (e.g. `SDCPP_MAX_VRAM=20`) or set `SDCPP_MODEL_ARGS=qwen_image_2_1_prefix_cache_type=q8_0`
to shrink the conditioning cache (see "Performance").

## 2. Run as a service

```bash
cd ~/qwen-image-2.1-sdcpp-spark
./deploy/install-service.sh
```

The script writes `/etc/systemd/system/qwen-image-sdcpp.service` (running as you, from this checkout,
via `docker compose up -d --wait`), enables it at boot, starts it, and waits until the health check
passes. Re-running is safe. Day-to-day commands:

```bash
docker compose ps                 # container state + health
docker compose logs -f            # follow sd-server logs
docker compose restart            # restart (reloads the model)
docker compose down               # stop
docker compose up -d --build      # rebuild after a git pull and start
```

Without systemd, `docker compose up -d` is enough: the container has `restart: unless-stopped`.

## 3. Verify and benchmark

```bash
# status only: loaded model, installed files, limits
python3 scripts/benchmark.py --url http://127.0.0.1:8368 --api-key "$(grep '^SDCPP_API_KEY=' .env | cut -d= -f2)" --status

# 1 warm-up + 3 timed 1024x1024 Turbo generations (PNGs saved to ./qwen-test-output/)
python3 scripts/benchmark.py --url http://127.0.0.1:8368 --api-key "$(grep '^SDCPP_API_KEY=' .env | cut -d= -f2)"
```

`benchmark.py` uses the same native async API as the gateway. Compare the steady-state average with
ComfyUI Turbo on qspark04 (~9.3 s for 1024×1024). If sd.cpp is slower on your Spark, tune with the
knobs below and re-run; the gateway does not care which backend is faster, it just routes Turbo to
qspark03.

## 4. Connect the LLM gateway

The gateway already has the `sdcpp` provider. Its `config/gateway.json` needs the Turbo backend and the
`turbo_backend` link on the ComfyUI backend (this is what `config/gateway.json.example` contains):

```json
{
  "models": {
    "qwen-image": {
      "provider": "comfyui",
      "endpoint_url": "http://192.168.2.104:8188",
      "deployment_name": "qwen-image-2.1",
      "api_key_ref": "",
      "defaults": { "width": 1024, "height": 1024, "steps": 25, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "turbo_backend": "qwen-image-turbo" }
    },
    "qwen-image-turbo": {
      "provider": "sdcpp",
      "endpoint_url": "http://192.168.2.103:8368",
      "deployment_name": "qwen-image-2.1-turbo",
      "api_key_ref": "QSPARK03_SDCPP_API_KEY",
      "defaults": {
        "width": 1024, "height": 1024, "cfg": 1.0, "sampler": "euler",
        "recipe": "qwen-image-21-turbo",
        "model_files": {
          "diffusion_model": "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
          "llm": "text_encoders/qwen3vl_8b_w4a8.safetensors",
          "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"
        }
      }
    }
  }
}
```

Then in the gateway `.env` set **the same key** as `SDCPP_API_KEY` in this repo's `.env`:

```bash
QSPARK03_SDCPP_API_KEY=<value of SDCPP_API_KEY from qspark03 .env>
```

The gateway fails fast at startup if a referenced key is missing. If you prefer to run sd-server without
authentication (trusted LAN only), set `SDCPP_API_KEY=` (empty) in `.env` and `"api_key_ref": ""` in the
gateway config. Redeploy the gateway (`./deploy.sh`, then `sudo docker compose up -d --build` on the
gateway host). To verify the link, call the gateway's MCP `get_status` tool (or `GET /mcp` with a
`tools/call` for `get_status`): `variant_backends.turbo` should report `reachable: true` with the model
loaded, and `turbo_backend` carries the full sd-server status.

`recipe` + `model_files` make the gateway send `model: {recipe, models}` with every request. The first
such request switches sd-server from its command-line startup model to the catalog recipe (same files,
so the loaded weights are reused from the component cache); every later request with the same selection
is a no-op. To skip even that one-time switch, set `"recipe": ""` in the gateway config: the gateway
then omits `model` and sd-server uses the startup model directly.

## Configuration

All settings live in `.env` (read by `docker compose`) and are turned into `sd-server` flags by
`docker/entrypoint.sh`.

| Variable | Default | Meaning |
|---|---|---|
| `SDCPP_PUBLISH_PORT` | `8368` | Host port published for the container's 8368 |
| `SDCPP_API_KEY` | generated | Bearer key clients must send (`Authorization: Bearer <key>` or `X-Api-Key`). Empty = no auth. Passed to sd-server via `--api-key-file`, so it does not appear in the process list |
| `SDCPP_MODELS_DIR` | `./data/models` | Host model directory, mounted read-only at `/models` |
| `SDCPP_VARIANT` | `turbo` | `turbo` (8-step distilled checkpoint + fixed sigma schedule) or `base` (needs `./install.sh --base`) |
| `SDCPP_EAGER_LOAD` | `1` | Load the startup model before opening the port (fail-fast; the health check only passes when the model is ready) |
| `SDCPP_ATTN_TYPE` | empty (auto) | `--attn-type`: `auto`, `flash`, `int8`, `sage`, `off`, … |
| `SDCPP_CONV_DIRECT` | empty (auto) | `--conv-direct`: `auto`, `on`, `off` |
| `SDCPP_MODEL_ARGS` | empty | `--model-args`, e.g. `qwen_image_2_1_prefix_cache_type=q8_0` |
| `SDCPP_MAX_VRAM` | empty | `--max-vram` budget in GiB (e.g. `20`, or `-1` to reserve ~1 GiB) |
| `SDCPP_MAX_RAM` | empty | `--max-ram` host memory budget in GiB for managed weights |
| `SDCPP_EXTRA_ARGS` | empty | Any extra sd-server flags, e.g. `--max-pending-jobs 8` |
| `SDCPP_LOG_LEVEL` | `info` | `debug`, `verbose`, `info`, `warn`, `error` |

Fixed flags the entrypoint always passes: `--listen-ip 0.0.0.0 --listen-port 8368 --model-dir /models
--output-dir /var/lib/sdcpp/output --dgl-dir /var/lib/sdcpp/dgl --no-media-view --weight-residency-ttl -1
--diffusion-model … --llm … --vae … --sampling-method euler --cfg-scale 1.0`, plus `--sigmas
qwen-image-2.1-turbo --steps 8` for Turbo. `--weight-residency-ttl -1` keeps the weights resident
between requests (no reload per image); `--offload-to-cpu` is deliberately not used.

## Performance

The GB10 is memory-bandwidth bound, so the goal is: keep the weights resident, avoid copies, and pick
the fastest attention/convolution kernels for this GPU. The defaults already do the first part
(`--eager-load`, `--weight-residency-ttl -1`, no CPU offload, prefix cache on). The kernel choices are
hardware/driver dependent, so measure them with `scripts/benchmark.py` (steady-state average, same
prompt/seed/resolution):

1. **Attention**: `SDCPP_ATTN_TYPE=int8` (INT8 attention kernels, SM75+) or `flash` are the candidates
   to compare against `auto`. If the build lacks a requested kernel, model loading fails — revert to
   `auto`/`flash`.
2. **Direct convolution**: `SDCPP_CONV_DIRECT=on` vs `off` vs `auto`.
3. **Prefix cache type**: `SDCPP_MODEL_ARGS=qwen_image_2_1_prefix_cache_type=q8_0` halves the
   conditioning cache memory (FP16 is the auto choice with Flash Attention); it is lossy and adds
   conversion work, so check both speed and quality.
4. **Memory budget**: if the allocator spills or OOMs, set `SDCPP_MAX_VRAM` (e.g. `20`) so auto-fit
   keeps what fits on the GPU and streams the rest.

Change `.env`, then `docker compose up -d` (recreates the container with the new flags) and re-run the
benchmark. Record the winning combination in `.env` so it survives restarts.

## API quick reference (what the gateway uses)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Liveness (no API key). Answers only after `--eager-load` finished |
| `GET` | `/sdcpp/v1/capabilities` | Model, defaults, limits, samplers, schedulers |
| `GET` | `/sdcpp/v1/model-files` | Installed files with ids like `diffusion_models/…` |
| `GET` | `/sdcpp/v1/models/status` | Current model configuration |
| `POST` | `/sdcpp/v1/img_gen` | Submit an async job → `202 {id}` |
| `GET` | `/sdcpp/v1/jobs/{id}` | `queued` / `generating` / `completed` / `failed` / `cancelled`, progress, `result.images[].b64_json` |
| `POST` | `/sdcpp/v1/jobs/{id}/cancel` | Cancel a queued job or interrupt a running one |

Image editing uses the same `img_gen` endpoint with `ref_images: ["data:image/png;base64,…"]`; the
w4a8 text encoder includes the vision tower, so no separate `--llm_vision` projector is needed.

## Updating

```bash
git pull
docker compose up -d --build
```

The sd.cpp, ggml and CUTLASS commits are pinned in `scripts/lib.sh` and the `Dockerfile`; bump them
together (the `Dockerfile` verifies the submodule commits match).

## Licenses

- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) — MIT (copied to `/sd.cpp/LICENSE` in the image)
- [ggml](https://github.com/leejet/ggml) — MIT
- [CUTLASS](https://github.com/NVIDIA/cutlass) — BSD-3-Clause
- Qwen-Image-2.1 weights — see the [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) and [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) model cards
