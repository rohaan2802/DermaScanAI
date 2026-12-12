# Deploy Final (ONNX) on Render free

Same pattern as Mid (`web_app`): ship a slim Docker image with **onnxruntime only**
(no PyTorch). ViT encoder weights are fetched from a GitHub Release at build/boot.

## One-time (on a machine with torch)

```bash
cd final_model
python -m venv .export-venv
# Windows: .export-venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers huggingface_hub onnx onnxruntime opencv-python-headless pillow numpy
python scripts/export_encoder_onnx.py
```

Produces:
- `models/encoder.onnx` (~300 MB)
- `models/encoder_meta.json`

Upload both to a GitHub Release tag, e.g. `final-onnx-v1`, same repo as Mid weights.
(`scc_head.json` stays in the image / git.)

## Render

1. New Web Service → Docker
2. Root directory: `final_model` (or point Dockerfile path there)
3. Env (optional): `MODEL_URL=https://github.com/<you>/DermaScanAI/releases/download/final-onnx-v1`
4. Instance: Free (512 MB). Expect cold starts; keep `--workers 1`.

App entry: `dermascan web` / FastAPI `create_app` with quality gates (skin / face / lesion).
Grad-CAM is off on the ONNX path.
