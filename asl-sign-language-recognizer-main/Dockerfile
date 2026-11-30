FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS backend-base
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ffmpeg libgl1 libglib2.0-0 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0 torchvision==0.23.0 \
    && pip install --no-cache-dir -r requirements.lock

COPY backend/ ./backend/
COPY ml/ ./ml/
COPY artifacts/landmarks/best_landmark_model.pt artifacts/landmarks/report.json ./artifacts/landmarks/
COPY data/wlasl100/metadata/ ./data/wlasl100/metadata/
COPY data/wlasl100/web_reference_videos/ ./data/wlasl100/web_reference_videos/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

FROM backend-base AS test
COPY pyproject.toml ./
COPY tests/ ./tests/
CMD ["python", "-m", "pytest"]

FROM backend-base AS production
RUN useradd --system --uid 10001 --user-group --home-dir /app signscope \
    && mkdir -p /var/lib/signscope \
    && chown signscope:signscope /var/lib/signscope

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SIGNSCOPE_DATA_DIR=/var/lib/signscope \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2
USER signscope
EXPOSE 8010
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8010"]
