# syntax=docker/dockerfile:1
#
# Qwen-Image-2.1 Turbo on stable-diffusion.cpp sd-server (DGX Spark GB10, sm_121a).
#
#   docker build -t qwen-image-2.1-sdcpp .
#
# Build stage: CUDA 13.0.3 devel image. Compiles sd-server from the pinned commit with the
# patched ggml fork (INT8 convrot / w4a8 kernels the Comfy-Org weights need) and CUTLASS
# (INT8 GEMM + CuTe attention). The web UI, WebP, WebM, Opus and OpenSSL are disabled, so
# no Node/pnpm, libwebp, libwebm, opus or libssl are needed.
# Runtime stage: CUDA 13.0.3 runtime image with only the sd-server binary.

ARG CUDA_VERSION=13.0.3
ARG UBUNTU_VERSION=24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build

ARG SDCPP_REPO=https://github.com/leejet/stable-diffusion.cpp.git
ARG SDCPP_COMMIT=400a53052b71177602590abfb33f8a39829d7d0a
ARG GGML_COMMIT=1b15aef807daf06dd5b1818970f53a1f1855fc73
ARG CUTLASS_COMMIT=ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
# GB10 is Blackwell compute capability 12.1; ggml rewrites 121 -> 121a (architecture-specific).
ARG CUDA_ARCHITECTURES=121

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /sd.cpp

# Only the two submodules the CUDA build needs: the patched ggml fork and CUTLASS.
# (examples/server/frontend, libwebp, libwebm and opus are disabled below.)
RUN git clone -q "${SDCPP_REPO}" . \
    && git checkout -q "${SDCPP_COMMIT}" \
    && git submodule update --init --recursive ggml thirdparty/cutlass \
    && test "$(git -C ggml rev-parse HEAD)" = "${GGML_COMMIT}" \
    && test "$(git -C thirdparty/cutlass rev-parse HEAD)" = "${CUTLASS_COMMIT}"

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSD_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DSD_SERVER_BUILD_FRONTEND=OFF \
        -DSD_WEBP=OFF \
        -DSD_WEBM=OFF \
        -DSD_OPUS=OFF \
        -DSD_OPENSSL=OFF \
    && cmake --build build --target sd-server -j"$(nproc)"

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive

# libgomp1: OpenMP runtime for the ggml CPU backend. curl: container health check.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /sd.cpp/build/bin/sd-server /sd.cpp/bin/sd-server
COPY --from=build /sd.cpp/LICENSE /sd.cpp/LICENSE
COPY docker/entrypoint.sh /usr/local/bin/sdcpp-entrypoint.sh

RUN chmod +x /sd.cpp/bin/sd-server /usr/local/bin/sdcpp-entrypoint.sh \
    && mkdir -p /var/lib/sdcpp/output /var/lib/sdcpp/dgl /models

WORKDIR /sd.cpp

EXPOSE 8368

ENTRYPOINT ["/usr/local/bin/sdcpp-entrypoint.sh"]
