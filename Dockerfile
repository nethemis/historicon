FROM python:3.12-slim

WORKDIR /app

# System deps: build tools for native extensions (chromadb, tokenizers, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast, reproducible package installs
RUN pip install --no-cache-dir uv

# Copy project definition files first for better layer caching
COPY pyproject.toml README.md ./

# Install CPU-only PyTorch *before* the main install.
# Without this, sentence-transformers pulls the CUDA wheel (~2 GB) transitively.
# The CPU wheel is ~200 MB and sufficient for inference on a VPS.
RUN pip install --no-cache-dir torch \
        --index-url https://download.pytorch.org/whl/cpu

# Copy source and static assets
COPY agents/ ./agents/
COPY config.json podcast_info.json ./

# Install the package (base deps only — no [pipeline], no [dev])
RUN uv pip install --system --no-cache -e "."

# Hugging Face model cache lives in a volume; point the env var here
# so models survive container restarts without re-downloading (~790 MB).
ENV HF_HOME=/cache/huggingface

# Ports used by the two services that share this image:
#   8001 — FastMCP server (mcp_server.py)
#   8002 — Guardrails server (guardrails_server.py)
EXPOSE 8001 8002
