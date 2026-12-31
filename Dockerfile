# RunPod Serverless worker for Silent Lip Reader (Auto-AVSR)
#
# Model weights are NOT baked into this image. They are provided via RunPod
# Model Caching (endpoint config -> Model: aaahmet/silent-lip-reader-model),
# which mounts the HF repo under /runpod-volume/huggingface-cache/hub/.
# The tiny tokenizer files (~400KB) ARE baked in so every cold start is
# deterministic and never falls back to HuggingFace Hub downloads.
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# System deps (mediapipe/opencv runtime libs; ffmpeg kept for compat but the
# pipeline no longer shells out to it — load_video reads frames via cv2)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Python deps. torch/torchvision/torchaudio come from the base image.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Engine code + handler
COPY handler.py .
COPY engine/ ./engine/

# Tokenizer files are tiny (~400KB) and baked into the image; weights stay on
# the RunPod model cache. This avoids cold-start HF downloads / filelock noise.
RUN mkdir -p /app/models \
    && curl -fsSL --retry 3 --retry-delay 2 \
        https://huggingface.co/aaahmet/silent-lip-reader-model/resolve/main/unigram5000.model \
        -o /app/models/unigram5000.model \
    && curl -fsSL --retry 3 --retry-delay 2 \
        https://huggingface.co/aaahmet/silent-lip-reader-model/resolve/main/unigram5000_units.txt \
        -o /app/models/unigram5000_units.txt \
    && test -s /app/models/unigram5000.model \
    && test -s /app/models/unigram5000_units.txt

# Env
ENV LIPREAD_MODELS_DIR=/app/models \
    LIPREAD_DETECTOR=mediapipe \
    LIPREAD_DEVICE=cuda \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "/app/handler.py"]
