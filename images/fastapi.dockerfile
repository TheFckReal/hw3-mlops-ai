FROM ghcr.io/astral-sh/uv:0.13.9-python3.13-trixie-slim

WORKDIR /code

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app ./app
COPY info_api ./info_api
COPY config ./config
COPY data/knowledge.jsonl ./data/knowledge.jsonl
COPY schema.sql ./schema.sql

ENV FASTEMBED_CACHE_PATH=/opt/fastembed
RUN uv run python -c "from app.clients.embeddings import warmup; warmup()"

ARG APP_MODULE=app.main:app
ENV APP_MODULE=${APP_MODULE}

EXPOSE 80

CMD ["sh", "-c", "uv run uvicorn ${APP_MODULE} --host 0.0.0.0 --port 80"]
