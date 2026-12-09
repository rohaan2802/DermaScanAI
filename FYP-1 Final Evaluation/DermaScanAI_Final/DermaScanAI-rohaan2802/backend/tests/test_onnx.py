import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("onnx")


def test_onnx_matches_torch(tmp_path, lesion):
    net = timm.create_model("convnext_atto", pretrained=False, num_classes=6).eval()
    torch.save({"arch": "convnext_atto", "state_dict": net.state_dict(), "size": 64, "enhancement": "none"},
               tmp_path / "model.pt")
    tool = os.path.join(os.path.dirname(__file__), "..", "tools", "export_onnx.py")
    subprocess.run([sys.executable, tool, str(tmp_path / "model.pt")], check=True)
    from app.model import Classifier
    from app.onnx_model import OnnxClassifier
    a, b = Classifier(str(tmp_path / "model.pt")), OnnxClassifier(str(tmp_path / "model.onnx"))
    pa, pb = a.predict(lesion), b.predict(lesion)
    assert max(abs(pa[k] - pb[k]) for k in pa) < 1e-4
    assert np.abs(a.gradcam(lesion).astype(float) - b.gradcam(lesion).astype(float)).mean() < 2.0
