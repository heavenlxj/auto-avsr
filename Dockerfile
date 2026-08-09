# RunPod Serverless worker for Silent Lip Reader (Auto-AVSR)
#
# Model weights are NOT baked into this image. They are provided via RunPod
# Model Caching (endpoint config -> Model: aaahmet/silent-lip-reader-model),
# which mounts the HF repo under /runpod-volume/huggingface-cache/hub/.
# handler.py resolves that path automatically (falls back to local /app/models
# or a one-time HF download at cold start if caching is not configured).
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# System deps (from the HF Space packages.txt: ffmpeg + opencv/mediapipe runtime libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ffmpeg -y -f lavfi -i testsrc=duration=1:size=128x72:rate=25 \
        -c:v libx264 -pix_fmt yuv420p /tmp/ffcheck.mp4 \
    && ls -la /tmp/ffcheck.mp4

# Python deps. torch/torchvision/torchaudio come from the base image.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Engine code + handler
COPY handler.py .
COPY engine/ ./engine/

# Empty model dir (fallback for local testing / non-cached deploys)
RUN mkdir -p /app/models

# Env
ENV LIPREAD_MODELS_DIR=/app/models \
    LIPREAD_DETECTOR=mediapipe \
    LIPREAD_DEVICE=cuda \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "/app/handler.py"]
