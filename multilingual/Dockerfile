FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    LIPREAD_MULTILINGUAL_MODEL_ROOT=/runpod-volume/models/lipread-multilingual

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 libsndfile1 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

# Runtime deps. Keep torch from the base image; pin the matching torchvision/
# torchaudio so S3FD and CMLR's torchaudio import see the same ABI.
RUN pip install --no-cache-dir \
        "torchvision==0.22.1" "torchaudio==2.7.1" \
        "numpy==2.2.6" \
        "opencv-contrib-python==4.12.0.88" \
        "mediapipe==0.10.9" \
        "decord==0.6.0" \
        "einops==0.8.2" \
        "linear_attention_transformer==0.19.1" \
        "configargparse==1.7.1" \
        "hydra-core==1.3.2" \
        "omegaconf==2.3.0" \
        "sentencepiece==0.2.0" \
        "tokenizers==0.21.2" \
        "transformers==4.53.1" \
        "scenedetect==0.6.6" \
        "python_speech_features==0.6" \
        "av==13.1.0" \
        "scipy==1.16.0" \
        "scikit-image==0.25.2" \
        "runpod==1.7.6"

# Model code only; weights are on the network volume. Pinning by commit would
# be better; these are the commits used during the cgpu evaluation.
RUN git clone --depth 1 https://github.com/Sindhu-Hegde/multivsr.git /app/multivsr \
    && git clone --depth 1 https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages.git /app/mpc001

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
