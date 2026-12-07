# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchvision", "onnx", "onnxruntime", "pillow", "numpy<2"]
# ///
"""Export ImageNet ResNet18 to model.onnx + labels.json, then print reference top-5
for an image using the SAME preprocessing as index.html (bilinear resize to 224x224,
ImageNet mean/std, NCHW float32).

Usage: uv run export_and_reference.py [image.png]
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).parent
MODEL = HERE / "model.onnx"
LABELS = HERE / "labels.json"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def export():
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).eval()
    torch.onnx.export(
        model, torch.zeros(1, 3, 224, 224), MODEL,
        input_names=["input"], output_names=["logits"], opset_version=17,
    )
    LABELS.write_text(json.dumps(weights.meta["categories"]))


def preprocess(path):
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]  # HWC -> NCHW


def main():
    if not MODEL.exists() or not LABELS.exists():
        export()
    image = sys.argv[1] if len(sys.argv) > 1 else "../images/tabletop-object-grid.png"
    labels = json.loads(LABELS.read_text())
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    logits = sess.run(None, {"input": preprocess(image)})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    for i in np.argsort(-probs)[:5]:
        print(f"{i:4d} {labels[i]:30s} {probs[i]:.4f}")


if __name__ == "__main__":
    main()
