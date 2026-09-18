# FastAPI inference service for the fetal health CTG classifier.
#
# Build context is the REPOSITORY ROOT, not backend/, because the service needs
# src/ (pickled ensemble classes), models/, artifacts/ and data/processed/:
#   docker build -f backend/Dockerfile .
FROM python:3.12-slim

# libgomp1 is the OpenMP runtime XGBoost links against; without it the
# `import xgboost` in the engine fails at startup.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so edits to source do not invalidate the pip layer.
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Application code and the frozen artifacts it serves. src/ must be present:
# backend/main.py puts it on sys.path so joblib can resolve the ensemble's
# custom classes (BalancedXGBClassifier) when unpickling.
COPY backend/ ./backend/
COPY src/ ./src/
COPY models/ ./models/
COPY artifacts/ ./artifacts/
COPY data/processed/ ./data/processed/

WORKDIR /app/backend

EXPOSE 8000

# Single worker deliberately: each worker would build its own KernelExplainer
# and k-means background, multiplying startup time and memory.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
