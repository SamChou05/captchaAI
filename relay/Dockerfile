FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RELAY_DATA_DIR=/data

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 cutroom \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /data cutroom \
    && install -d -m 0750 -o cutroom -g cutroom /data

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .

USER 10001:10001
EXPOSE 8080
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/healthz', timeout=3).close()" || exit 1

# Gunicorn access logs stay disabled. Both operator settings are mandatory even
# when an operator starts the image directly, outside Compose.
CMD ["sh", "-ec", ": \"${RELAY_PUBLIC_ORIGIN:?Set RELAY_PUBLIC_ORIGIN}\" \"${RELAY_ADMIN_TOKEN:?Set RELAY_ADMIN_TOKEN}\"; [ \"${#RELAY_ADMIN_TOKEN}\" -ge 24 ] || { echo \"Set an operator token of at least 24 characters\" >&2; exit 64; }; exec gunicorn --bind 0.0.0.0:8080 --worker-class gthread --threads 8 --timeout 180 --graceful-timeout 30 service:application"]
