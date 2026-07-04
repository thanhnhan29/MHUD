FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 python3-pip ffmpeg libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY .third_party/src/videofact-wacv-2024 /opt/third_party/videofact-wacv-2024
COPY src ./src
COPY workers ./workers
RUN python3 -m pip install --no-cache-dir -r /opt/third_party/videofact-wacv-2024/requirements.txt \
    && python3 -m pip install --no-cache-dir fastapi uvicorn pydantic
ENV PYTHONPATH=/app/src:/app
RUN mkdir -p /data/requests && chmod 0777 /data/requests
EXPOSE 8103
CMD ["python3", "-m", "uvicorn", "workers.videofact.app:app", "--host", "0.0.0.0", "--port", "8103"]
