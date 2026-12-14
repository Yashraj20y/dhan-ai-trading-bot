FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src

RUN mkdir -p /app/data && chmod -R 777 /app/data

ENV PYTHONPATH=/app/src
ENV SERVER_HOST=0.0.0.0
ENV TRADING_MODE=paper
ENV ALLOW_LIVE_TRADING=false

EXPOSE 8080

CMD ["sh", "-c", "uvicorn dhan_bot.asgi:app --host 0.0.0.0 --port ${PORT:-8080}"]
