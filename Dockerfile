# Leukemia Detection backend — FastAPI + PyTorch, packaged for Hugging Face Spaces (Docker SDK).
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

# HF Spaces routes traffic to port 7860. API_PUBLIC_URL is set at runtime (Space secret)
# so returned image URLs point at the public Space domain.
ENV PORT=7860
EXPOSE 7860

WORKDIR /app/api
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
