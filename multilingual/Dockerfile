FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    LIPREAD_MULTILINGUAL_MODEL_ROOT=/runpod-volume/models/lipread-multilingual

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 libsndfile1 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

# Keep torch from the base image; install matching torchvision/torchaudio first.
# mediapipe 0.10.15 needs numpy<2 and protobuf<5; opencv-contrib-python 4.12
# requires numpy>=2, so pin numpy 1.26.4 + opencv-contrib-python 4.11.
RUN pip install --no-cache-dir "torchvision==0.22.1" "torchaudio==2.7.1" "numpy==1.26.4"

# Scientific/vision stack, split from the LLM and serverless deps so pip's
# resolver does not backtrack across the whole graph at once.
RUN pip install --no-cache-dir \
        "opencv-contrib-python==4.11.0.86" \
        "mediapipe==0.10.15" \
        "decord==0.6.0" \
        "einops==0.8.2" \
        "configargparse==1.7.1" \
        "hydra-core==1.3.2" \
        "omegaconf==2.3.0" \
        "scenedetect==0.6.6" \
        "python_speech_features==0.6" \
        "av==13.1.0" \
        "scipy==1.16.0" \
        "scikit-image==0.25.2" \
        "pandas==2.2.3"

RUN pip install --no-cache-dir "tokenizers==0.21.2" "transformers==4.53.1" "sentencepiece==0.2.0"

# MultiVSR's linear-attention modules; --no-deps then pin their direct deps
# avoids the resolver trying every historical release of each helper.
RUN pip install --no-cache-dir --no-deps "linear_attention_transformer==0.19.1" \
    && pip install --no-cache-dir \
        "axial-positional-embedding==0.3.12" \
        "colt5-attention==0.11.2" \
        "linformer==0.2.3" \
        "local-attention==1.11.2" \
        "product-key-memory==0.3.0" \
        "torch-einops-utils==0.2.10"

RUN pip install --no-cache-dir "runpod==1.7.6" \
        "fastapi==0.115.0" "uvicorn==0.32.0" "pydantic==2.10.6"

# Model code only; weights are on the network volume. Pinning by commit would
# be better; these are the commits used during the cgpu evaluation.
RUN git clone --depth 1 https://github.com/Sindhu-Hegde/multivsr.git /app/multivsr \
    && git clone --depth 1 https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages.git /app/mpc001

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
