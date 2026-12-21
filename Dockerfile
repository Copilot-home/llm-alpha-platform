FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md requirements.lock ./
COPY src ./src
# Dependencies come only from the hash-pinned lock (regenerate it with
# `uv pip compile pyproject.toml --generate-hashes ...`, see README); a
# tampered or substituted package fails the hash check.
RUN python -m pip install --no-cache-dir --require-hashes -r requirements.lock \
    && python -m pip install --no-cache-dir --no-deps . \
    && python -m pip check \
    && useradd --system --uid 10001 --home-dir /app llmalpha \
    && mkdir -p /data && chown llmalpha /data
USER llmalpha
EXPOSE 8080
ENV LLM_ALPHA_DB=/data/llm_alpha.db
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "llm_alpha_platform.app:app", "--host", "0.0.0.0", "--port", "8080"]
