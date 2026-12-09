"""Convert weights/model.pt (timm ConvNeXt/any timm model with head.norm + head.fc) to
weights/model.onnx (feature extractor) + weights/head.npz (pooling/LayerNorm/fc in numpy).
Splitting the head out lets the app compute exact Grad-CAM without torch at runtime."""
import json
import os
import sys

import numpy as np
import timm
import torch

src = sys.argv[1] if len(sys.argv) > 1 else "weights/model.pt"
out = os.path.dirname(src) or "."
ck = torch.load(src, map_location="cpu", weights_only=False)
net = timm.create_model(ck["arch"], pretrained=False, num_classes=6)
net.load_state_dict(ck["state_dict"])
net.eval()
size = ck.get("size", 224)


class Feats(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return self.n.forward_features(x)


torch.onnx.export(Feats(net), torch.zeros(1, 3, size, size), f"{out}/model.onnx", input_names=["x"],
                  output_names=["feats"], opset_version=17, dynamo=False)
h = net.head
norm = getattr(h, "norm", None)
np.savez(f"{out}/head.npz",
         ln_w=norm.weight.detach().numpy() if norm is not None and hasattr(norm, "weight") else np.array([]),
         ln_b=norm.bias.detach().numpy() if norm is not None and hasattr(norm, "bias") else np.array([]),
         ln_eps=np.array(getattr(norm, "eps", 1e-6)),
         fc_w=h.fc.weight.detach().numpy(), fc_b=h.fc.bias.detach().numpy(),
         meta=np.array(json.dumps({"arch": ck["arch"], "size": size, "enhancement": ck.get("enhancement", "none"),
                                   "classes": ck.get("classes")})))
# check against torch
x = torch.randn(1, 3, size, size)
import onnxruntime as ort  # noqa: E402
f = ort.InferenceSession(f"{out}/model.onnx").run(None, {"x": x.numpy()})[0]
print("max feat diff vs torch:", float(np.abs(f - net.forward_features(x).detach().numpy()).max()))
