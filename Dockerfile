FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY bench ./bench
COPY doc ./doc
COPY ui ./ui

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "qlora_bench.server:app", "--host", "0.0.0.0", "--port", "8000"]
