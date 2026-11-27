# =============================================================
# MultiModel-Guardrail Unified Full-Stack Dockerfile
# Stage 1: Build Modern React 19 Frontend
# Stage 2: Python 3.10 + FastAPI Backend + Serve Static SPA
# =============================================================

# Stage 1: Frontend Build
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ .
RUN npm run build

# Stage 2: Python Backend & Unified Runner
FROM python:3.10-slim
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application code
COPY . /app/

# Copy built frontend assets from Stage 1
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

# Expose port (Render provides $PORT at runtime, defaults to 8000 locally)
EXPOSE 8000

# Run Uvicorn listening on dynamic $PORT for Render compatibility
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
