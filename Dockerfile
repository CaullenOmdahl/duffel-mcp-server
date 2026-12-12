FROM python:3.13-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080 \
    MCP_PATH=/mcp

WORKDIR /app

# Install from the committed lockfile so the image is reproducible and
# auditable. `uv sync --frozen` refuses to update the lock.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY duffel_mcp ./duffel_mcp
RUN pip install --no-cache-dir "uv>=0.8,<1" \
    && uv sync --frozen --no-dev \
    && rm -rf /root/.cache

# Run as an unprivileged user.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin app \
    && chown -R app:app /app
USER app

ENV PATH="/app/.venv/bin:${PATH}"

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3).status == 200 else 1)"

CMD ["duffel-mcp", "--transport", "http", "--host", "0.0.0.0", "--port", "8080"]
