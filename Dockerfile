# RunPod Serverless worker for Silent Lip Reader (Auto-AVSR)
#
# Model weights are NOT baked into this image. They are provided via RunPod
# Model Caching (endpoint config -> Model: aaahmet/silent-lip-reader-model),
# which mounts the HF repo under /runpod-volume/huggingface-cache/hub/.
# The tiny tokenizer files are fetched at runtime by handler.py via direct
# HTTP if missing from the cache — keeping the image build independent of
# HuggingFace network access (RunPod GitHub builds failed on a build-time curl).
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# System deps (mediapipe/opencv runtime libs; ffmpeg kept for compat but the
# pipeline no longer shells out to it — load_video reads frames via cv2)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python deps. torch/torchvision/torchaudio come from the base image.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Engine code + handler
COPY handler.py .
COPY engine/ ./engine/

# Empty model dir (tokenizer is fetched at runtime only if missing; weights
# are provided by the RunPod model cache).
RUN mkdir -p /app/models

# Env
ENV LIPREAD_MODELS_DIR=/app/models \
    LIPREAD_DETECTOR=mediapipe \
    LIPREAD_DEVICE=cuda \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "/app/handler.py"]
