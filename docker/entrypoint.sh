#!/bin/sh
# Container entrypoint: turns SDCPP_* environment variables into sd-server flags and
# execs the server. See README "Configuration" for the variables.
set -eu

MODELS_DIR="${SDCPP_MODELS_DIR:-/models}"
STATE_DIR="${SDCPP_STATE_DIR:-/var/lib/sdcpp}"
VARIANT="${SDCPP_VARIANT:-turbo}"
LISTEN_PORT="${SDCPP_LISTEN_PORT:-8368}"
LOG_LEVEL="${SDCPP_LOG_LEVEL:-info}"

TURBO_DIFFUSION="diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"
BASE_DIFFUSION="diffusion_models/qwen_image_2.1_int8_convrot.safetensors"
TEXT_ENCODER="text_encoders/qwen3vl_8b_w4a8.safetensors"
VAE="vae/qwen_image_2.1_vae_bf16.safetensors"

case "$VARIANT" in
  turbo) DIFFUSION="$TURBO_DIFFUSION" ;;
  base)  DIFFUSION="$BASE_DIFFUSION" ;;
  *)
    echo "sdcpp-entrypoint: SDCPP_VARIANT must be 'turbo' or 'base' (got '$VARIANT')" >&2
    exit 2
    ;;
esac

for rel in "$DIFFUSION" "$TEXT_ENCODER" "$VAE"; do
  if [ ! -f "$MODELS_DIR/$rel" ]; then
    echo "sdcpp-entrypoint: missing model file $MODELS_DIR/$rel (run ./install.sh)" >&2
    exit 1
  fi
done

mkdir -p "$STATE_DIR/output" "$STATE_DIR/dgl"

set -- \
  --listen-ip 0.0.0.0 \
  --listen-port "$LISTEN_PORT" \
  --model-dir "$MODELS_DIR" \
  --output-dir "$STATE_DIR/output" \
  --dgl-dir "$STATE_DIR/dgl" \
  --no-media-view \
  --log-level "$LOG_LEVEL" \
  --weight-residency-ttl -1 \
  --diffusion-model "$MODELS_DIR/$DIFFUSION" \
  --llm "$MODELS_DIR/$TEXT_ENCODER" \
  --vae "$MODELS_DIR/$VAE" \
  --sampling-method euler \
  --cfg-scale 1.0

# Load the startup model before opening the port (fail-fast, warm first request).
if [ "${SDCPP_EAGER_LOAD:-1}" = "1" ]; then
  set -- "$@" --eager-load
fi

if [ "$VARIANT" = "turbo" ]; then
  # Fixed 8-step distilled schedule (same values as the built-in qwen-image-21-turbo recipe).
  set -- "$@" --sigmas qwen-image-2.1-turbo --steps 8
else
  set -- "$@" --steps "${SDCPP_BASE_STEPS:-20}"
fi

if [ -n "${SDCPP_ATTN_TYPE:-}" ]; then
  set -- "$@" --attn-type "$SDCPP_ATTN_TYPE"
fi
if [ -n "${SDCPP_CONV_DIRECT:-}" ]; then
  set -- "$@" --conv-direct "$SDCPP_CONV_DIRECT"
fi
if [ -n "${SDCPP_MODEL_ARGS:-}" ]; then
  set -- "$@" --model-args "$SDCPP_MODEL_ARGS"
fi
if [ -n "${SDCPP_MAX_VRAM:-}" ]; then
  set -- "$@" --max-vram "$SDCPP_MAX_VRAM"
fi
if [ -n "${SDCPP_MAX_RAM:-}" ]; then
  set -- "$@" --max-ram "$SDCPP_MAX_RAM"
fi

# Keep the API key off the process list: write it to a container-local file and pass
# --api-key-file. Empty SDCPP_API_KEY = no authentication (trusted LAN only).
if [ -n "${SDCPP_API_KEY:-}" ]; then
  KEY_FILE="/run/sdcpp_api_key"
  (umask 077 && printf '%s\n' "$SDCPP_API_KEY" > "$KEY_FILE")
  set -- "$@" --api-key-file "$KEY_FILE"
fi

# Free-form extra sd-server flags, e.g. SDCPP_EXTRA_ARGS="--max-pending-jobs 8".
if [ -n "${SDCPP_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2086
  set -- "$@" $SDCPP_EXTRA_ARGS
fi

echo "sdcpp-entrypoint: starting sd-server (variant=$VARIANT, models=$MODELS_DIR, port=$LISTEN_PORT)"
exec /sd.cpp/bin/sd-server "$@"
