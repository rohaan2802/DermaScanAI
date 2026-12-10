# Stage 1 (only does work if backend/weights/model.pt exists): convert to ONNX with CPU torch
FROM python:3.12-slim AS export
WORKDIR /w
COPY backend/weights/ weights/
COPY backend/tools/export_onnx.py .
RUN if [ -f weights/model.pt ]; then \
      pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir timm==1.0.* onnx==1.* onnxruntime==1.* "numpy<2.3" && \
      python export_onnx.py weights/model.pt && rm weights/model.pt; \
    fi

# Stage 2: slim runtime, no torch (~300 MB RAM with ConvNeXt-Tiny loaded, ~85 MB in demo mode)
FROM python:3.12-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app /srv/backend/app
COPY backend/tools/ensure_weights.py /srv/backend/tools/ensure_weights.py
COPY --from=export /w/weights/ /srv/backend/weights/
# Weights are gitignored. Fetch from GitHub Release at build time (verified sizes + retries).
ARG MODEL_URL=https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1
ENV MODEL_URL=${MODEL_URL}
ENV DERMA_WEIGHTS_DIR=/srv/backend/weights
RUN python /srv/backend/tools/ensure_weights.py --require \
    || (echo "BUILD WARNING: model download failed; runtime entrypoint will retry" && true)
COPY frontend /srv/frontend
WORKDIR /srv/backend
ENV DERMA_DB=/tmp/reports.db TORCH_THREADS=1 PORT=7860
EXPOSE 7860
# Retry weight download on boot (covers failed/cached build layers on Render free).
CMD ["sh", "-c", "python /srv/backend/tools/ensure_weights.py && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
