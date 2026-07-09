# Leukemia Detection backend — FastAPI + PyTorch, containerized for any Docker host
# (built/run on an AWS EC2 free-tier instance).
FROM python:3.11-slim

# System deps for Pillow / torchvision image handling.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching). CPU-only torch keeps the image small.
COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r api/requirements.txt

# Copy the model weights, class names, and API code (structure preserved so
# main.py resolves ROOT = /app and finds leukemia_classifier.pth + class_names.txt).
COPY leukemia_classifier.pth ./leukemia_classifier.pth
COPY class_names.txt ./class_names.txt
COPY api ./api

# Listen on 8000 (override with -e PORT=... if needed).
ENV PORT=8000
# Keep the memory/CPU footprint small on a small instance (single inference worker).
ENV OMP_NUM_THREADS=1
EXPOSE 8000

WORKDIR /app/api
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
