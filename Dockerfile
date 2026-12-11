FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY docs ./docs
COPY tests ./tests

EXPOSE 8080

CMD ["python3", "-m", "kaolin_bright_al", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/kaolin_ledger.sqlite3"]
