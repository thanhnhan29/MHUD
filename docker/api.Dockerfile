FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[video]"
RUN useradd --create-home --uid 10001 mhud && mkdir -p /data/requests && chown -R mhud:mhud /data
USER mhud
EXPOSE 8080
CMD ["uvicorn", "mhud.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
