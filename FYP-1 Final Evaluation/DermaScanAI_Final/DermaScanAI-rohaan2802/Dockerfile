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
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app /srv/backend/app
COPY --from=export /w/weights/ /srv/backend/weights/
# Production weights come from a GitHub Release (model.onnx + head.npz). If the download fails the app runs in demo mode.
ARG MODEL_URL=https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1
RUN cd /srv/backend/weights && [ -f model.onnx ] || ( \
    python -c "import urllib.request as u,sys;[u.urlretrieve(sys.argv[1]+'/'+f,f) for f in ('model.onnx','head.npz')]" "$MODEL_URL" \
    && echo "downloaded model from $MODEL_URL" ) || (rm -f model.onnx head.npz; echo "no model release - demo mode")
COPY frontend /srv/frontend
WORKDIR /srv/backend
ENV DERMA_DB=/tmp/reports.db TORCH_THREADS=1 PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
