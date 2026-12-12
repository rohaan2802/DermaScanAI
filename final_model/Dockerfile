# Render-free Final: ONNX Runtime only (no PyTorch). ~512 MB RAM budget.
FROM python:3.12-slim
WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends \
      libglib2.0-0 libgl1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY src /srv/src
COPY models/scc_head.json /srv/models/scc_head.json
COPY scripts/ensure_weights.py /srv/scripts/ensure_weights.py

RUN pip install --no-cache-dir \
      "numpy>=1.24,<2.3" \
      "opencv-python-headless>=4.8,<5" \
      "pillow>=10.0" \
      "fastapi>=0.110" \
      "uvicorn>=0.29" \
      "onnxruntime==1.*"

ARG MODEL_URL=https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1
ENV MODEL_URL=${MODEL_URL}
ENV DERMASCAN_HOME=/srv
ENV DERMASCAN_MODELS_DIR=/srv/models
ENV PYTHONPATH=/srv/src
ENV DERMASCAN_ONNX_ONLY=1
ENV PORT=7860

RUN python /srv/scripts/ensure_weights.py --require \
    || (echo "BUILD WARNING: encoder.onnx download failed; runtime will retry" && true)

EXPOSE 7860
CMD ["sh", "-c", "python /srv/scripts/ensure_weights.py --require && exec uvicorn dermascan.web:create_app --factory --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
