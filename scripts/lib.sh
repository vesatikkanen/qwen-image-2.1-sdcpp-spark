#!/usr/bin/env bash
# Shared settings for install.sh, start.sh and deploy/install-service.sh.
# Source this file; do not execute it.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Everything lives inside the repo checkout by default. Override with env vars to move
# the (large) model directory to another disk.
DATA_DIR="${SDCPP_DATA_DIR:-$REPO_DIR/data}"
MODELS_DIR="$DATA_DIR/models"

# Pinned stable-diffusion.cpp commit (master-1352-400a530, 2026-12-27): first version with
# the native async sd-server API (/sdcpp/v1/img_gen + /sdcpp/v1/jobs/{id}) and the
# Qwen-Image-2.1 Turbo recipe. MIT licensed.
SDCPP_REPO="https://github.com/leejet/stable-diffusion.cpp.git"
SDCPP_COMMIT="400a53052b71177602590abfb33f8a39829d7d0a"

# Submodules needed for the CUDA build. The patched ggml fork carries the INT8 convrot /
# w4a8 kernels the Comfy-Org weights need; CUTLASS supplies the INT8 GEMM + CuTe attention
# kernels. The web UI, WebP, WebM and Opus submodules are NOT needed (see Dockerfile).
GGML_REPO="https://github.com/leejet/ggml.git"
GGML_COMMIT="1b15aef807daf06dd5b1818970f53a1f1855fc73"
CUTLASS_REPO="https://github.com/NVIDIA/cutlass.git"
CUTLASS_COMMIT="ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"

# CUDA base images (multi-arch: amd64 + arm64, so the same Dockerfile builds on the GB10).
CUDA_VERSION="${CUDA_VERSION:-13.0.3}"
UBUNTU_VERSION="${UBUNTU_VERSION:-24.04}"
# DGX Spark GB10 is Blackwell compute capability 12.1 (compiled as sm_121a).
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-121}"

# Model source: https://huggingface.co/Comfy-Org/Qwen-Image-2.1
HF_BASE_URL="${HF_BASE_URL:-https://huggingface.co}"
MODEL_REPO="Comfy-Org/Qwen-Image-2.1"

# "<path inside models/>|<sha256>|<size in bytes>"
# Turbo-only deployment: the 8-step distilled diffusion model + the shared text encoder and VAE.
MODEL_FILES=(
  "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors|8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c|7256787829"
  "text_encoders/qwen3vl_8b_w4a8.safetensors|7754425e55e7bea2bfde4dde59a4cc236cb44e5ee9c215ea66ef8d47012824eb|6312105364"
  "vae/qwen_image_2.1_vae_bf16.safetensors|bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9|675509688"
)

# Optional base (non-distilled) diffusion model, only for a second sd-server started with
# SDCPP_VARIANT=base (not needed when qspark04 keeps serving the base model via ComfyUI).
BASE_MODEL_FILES=(
  "diffusion_models/qwen_image_2.1_int8_convrot.safetensors|cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d|7256783064"
)

# File ids as reported by GET /sdcpp/v1/model-files (relative to the --model-dir root).
TURBO_DIFFUSION="diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"
BASE_DIFFUSION="diffusion_models/qwen_image_2.1_int8_convrot.safetensors"
TEXT_ENCODER="text_encoders/qwen3vl_8b_w4a8.safetensors"
VAE="vae/qwen_image_2.1_vae_bf16.safetensors"
