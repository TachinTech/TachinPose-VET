FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
       ca-certificates curl ffmpeg tini libegl1 libopengl0 libx11-6 libxext6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
FROM base AS dependencies
WORKDIR /app
COPY requirements.txt /tmp/core.txt
COPY docker/requirements.txt /tmp/local.txt
ENV UV_HTTP_TIMEOUT=600 UV_LINK_MODE=copy UV_SYSTEM_CERTS=true
RUN --mount=type=cache,target=/root/.cache/uv \
    python -m pip install --no-cache-dir uv==0.14.0 \
    && uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --default-index https://download.pytorch.org/whl/cu129 torch==2.12.1 torchvision==0.27.1 \
    && uv pip install --python /opt/venv/bin/python -r /tmp/core.txt -r /tmp/local.txt \
    && uv pip check --python /opt/venv/bin/python

FROM golang:1.25-bookworm@sha256:3b4a11519ad929d1e1d261a12cff056f0c85b735253d7d861346b9c6f8b36437 AS exporter
WORKDIR /src
COPY local/exporter/go.mod local/exporter/go.sum ./
RUN go mod download && go mod verify
COPY local/exporter/ ./
RUN CGO_ENABLED=0 go build -mod=readonly -buildvcs=false -trimpath -ldflags="-s -w" -o /out/tachin-lerobot-local .

FROM base AS basalt
RUN curl -fL --retry 4 --output /tmp/basalt.tgz \
    https://gitlab.com/VladyslavUsenko/basalt/-/releases/0.1.7/downloads/basalt-0.1.7-x86_64-unknown-linux-gnu.tar.gz \
    && echo '8ab56b2ab27315a9c64cb8ae9c99d0d4d894e2cc87bc9841d8defe30b86e6d24  /tmp/basalt.tgz' | sha256sum -c - \
    && tar xzf /tmp/basalt.tgz release/bin/basalt_vio release/lib/libbasalt.so release/data/euroc_config.json \
    && mkdir -p /release/etc/basalt && mv /release/data/euroc_config.json /release/etc/basalt/

FROM dependencies AS local
ENV PATH=/opt/venv/bin:/app/SLAM/.local/bin:$PATH \
    LD_LIBRARY_PATH=/app/SLAM/.local/lib PYTHONPATH=/app:/app/third_party/GEM-X \
    HOME=/tmp USER=local HF_HOME=/tmp/hf NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TORCH_THREADS=4 OMP_NUM_THREADS=4 SLAM_THREADS=2 TACHINPOSE_VERSION=1.5.1-local
LABEL org.opencontainers.image.title="TachinPose-VET Local" \
      org.opencontainers.image.source="https://github.com/TachinTech/TachinPose-VET" \
      org.opencontainers.image.version="1.5.1" com.tachintech.tachinpose.mode="local"
COPY --from=basalt /release/ /app/SLAM/.local/
COPY --from=exporter /out/tachin-lerobot-local /usr/local/bin/
COPY docker/licenses/ /licenses/
COPY LICENSE THIRD_PARTY_NOTICES.md infer.py download_weights.py ./
COPY third_party/ third_party/
COPY SLAM/scripts/ SLAM/scripts/
COPY tachinpose/ tachinpose/
COPY configs/ configs/
COPY assets/soma/asset_manifest.json /app/asset_manifest.json
COPY local/*.py local/index.html local/
COPY docker/entrypoint.sh /usr/local/bin/start-local
RUN chmod +x /usr/local/bin/start-local && mkdir -p /inputs /output /jobs /cache /app/assets \
    && ln -s /cache/weights /app/weights && ln -s /cache/soma /app/assets/soma \
    && python -c "import cv2, torch, torchvision, soma, local.server" \
    && ldd /app/SLAM/.local/bin/basalt_vio > /tmp/linked && ! grep -q "not found" /tmp/linked
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD curl -fsS http://127.0.0.1:5000/health || exit 1
ENTRYPOINT ["/usr/bin/tini","--","/usr/local/bin/start-local"]
CMD ["serve"]
