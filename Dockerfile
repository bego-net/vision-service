# Python 3.10 slim image for Vision Service (Cloud Run ready)
FROM python:3.10-slim

# Prevent Python from writing .pyc files & enable unbuffered stdout
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    CLIP_MODEL_NAME=openai/clip-vit-base-patch32 \
    CLIP_MODEL_VERSION=v1

WORKDIR /app

# Install minimal system dependencies needed for PIL & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image size small, then remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch \
    && pip install --no-cache-dir -r requirements.txt

# Pre-bake CLIP model into local cache so Cloud Run cold starts never download at runtime
RUN python -c "from transformers import CLIPProcessor, CLIPModel; CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32'); CLIPModel.from_pretrained('openai/clip-vit-base-patch32')"

# Copy application source code
COPY . .

# Expose default port (Cloud Run injects $PORT)
EXPOSE 8000

# Start FastAPI with 1 worker (PyTorch CLIP uses ~1 GB RAM per worker)
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
