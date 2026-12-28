# Dockerfile for EVA
# Multi-stage build for smaller final image

# ============================================
# Stage 1: Deps — only rebuilds when uv.lock changes
# ============================================
FROM python:3.11-slim AS deps

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
# Stub src so uv can resolve project metadata without the real source
RUN mkdir -p src/eva && echo '__version__ = "0.0.0"' > src/eva/__init__.py
# /opt/venv must be writable by the runtime user to install the Krisp SDK into it at container start.
# Set that here: a chmod in the runtime stage copies the whole venv into a new layer on every source change.
RUN uv venv /opt/venv && \
    UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --frozen --no-install-project --no-cache && \
    chmod -R a+rwX /opt/venv

# ============================================
# Stage 2: Builder — reinstalls only the eva package on source changes
# ============================================
FROM python:3.11-slim AS builder

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Bring in the heavy deps venv from stage 1 (cached, only busts on uv.lock changes)
COPY --from=deps /opt/venv /opt/venv

# Copy real source and reinstall only the eva package (no deps, ~seconds)
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN uv pip install --python /opt/venv/bin/python --no-cache --no-deps . && \
    chmod -R a+rwX /opt/venv/lib/python3.11/site-packages/eva /opt/venv/lib/python3.11/site-packages/eva-*.dist-info /opt/venv/bin/eva

# ============================================
# Stage 3: Runtime
# ============================================
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install runtime dependencies (ffmpeg, libsndfile1 for audio; curl for debugging)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# cloudflared: the Krisp managed agent calls EVA's tool gateway (localhost:8290) through a Cloudflare tunnel,
# so the connector must run in the same container as EVA. It is only installed here, not started: the job
# command starts it 
# bash -c 'cloudflared tunnel run --protocol http2 --token "$KRISP_TUNNEL_TOKEN" > $EVA_OUTPUT_DIR/krisp_cloudflared_logs/$(date -u +%Y-%m-%d_%H-%M-%S.%6N)_${EVA_DOMAIN}_krisp_cloudflared.log 2>&1 & for i in $(seq 1 120); do curl -sf http://127.0.0.1:20241/ready >/dev/null && break; sleep 1; done; curl -sf http://127.0.0.1:20241/ready >/dev/null || { echo "cloudflared tunnel did not become ready"; exit 1; }; eva'
# TARGETARCH defaults to amd64 because scripts/docker_build.sh builds linux/amd64.
ARG TARGETARCH=amd64
ARG CLOUDFLARED_VERSION=2026.11.2
RUN curl -fsSL -o /usr/local/bin/cloudflared \
    "https://github.com/cloudflare/cloudflared/releases/download/${CLOUDFLARED_VERSION}/cloudflared-linux-${TARGETARCH}" \
    && chmod +x /usr/local/bin/cloudflared \
    && cloudflared --version

# Copy uv to allow for `uv pip install --python /opt/venv/bin/python` (bare `pip install` would miss the venv).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy deps venv separately so it stays cached when only source changes
COPY --from=deps /opt/venv /opt/venv

# Overlay only the eva package files that changed (tiny, ~seconds to copy)
COPY --from=builder /opt/venv/lib/python3.11/site-packages/eva /opt/venv/lib/python3.11/site-packages/eva
COPY --from=builder /opt/venv/lib/python3.11/site-packages/eva-*.dist-info /opt/venv/lib/python3.11/site-packages/
COPY --from=builder /opt/venv/bin/eva /opt/venv/bin/eva

# Copy `scripts/docker_eva_wrapper.sh` as `/usr/local/bin/eva`, which precedes the real `/opt/venv/bin/eva` in `PATH`.
# That wrapper tries to install Krisp on every invocation of `eva`.
COPY scripts/docker_eva_wrapper.sh /usr/local/bin/eva
RUN chmod +x /usr/local/bin/eva
ENV PATH="/usr/local/bin:/opt/venv/bin:$PATH"

# Copy application code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY data/ ./data/
COPY assets/ ./assets/

# Create non-root user for runtime security
RUN groupadd --gid 1000 eva && \
    useradd --uid 1000 --gid eva --create-home eva

# Python runtime settings
ENV PYTHONPATH="/app/src"
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import eva; print('ok')" || exit 1

# Git provenance baked in at build time
ARG GIT_COMMIT_SHA
ARG GIT_BRANCH
ARG GIT_DIRTY
ARG GIT_DIFF_HASH
ENV GIT_COMMIT_SHA=${GIT_COMMIT_SHA}
ENV GIT_BRANCH=${GIT_BRANCH}
ENV GIT_DIRTY=${GIT_DIRTY}
ENV GIT_DIFF_HASH=${GIT_DIFF_HASH}

# Switch to non-root user
USER eva

ENTRYPOINT ["eva"]
