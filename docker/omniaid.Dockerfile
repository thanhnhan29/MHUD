FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 python3-pip libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY .third_party/src/OmniAID /opt/third_party/OmniAID
COPY src ./src
COPY workers ./workers
RUN python3 -m pip install --no-cache-dir -r /opt/third_party/OmniAID/requirements.txt \
    && python3 -m pip install --no-cache-dir fastapi uvicorn pydantic
ENV PYTHONPATH=/app/src:/app
RUN mkdir -p /data/requests && chmod 0777 /data/requests
EXPOSE 8101
CMD ["python3", "-m", "uvicorn", "workers.omniaid.app:app", "--host", "0.0.0.0", "--port", "8101"]
