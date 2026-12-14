FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-cache-dir -e .
EXPOSE 8080
ENV LLM_ALPHA_DB=/data/llm_alpha.db
CMD ["uvicorn", "llm_alpha_platform.app:app", "--host", "0.0.0.0", "--port", "8080"]
