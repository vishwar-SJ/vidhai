"""Export trained MobileNetV3-Large checkpoint to ONNX + NumPy classifier weights.

This lets the vidhai web server run on lightweight onnxruntime instead of PyTorch,
cutting the serverless bundle size from >1 GB down to <200 MB while preserving
identical predictions and mathematically exact Grad-CAM heatmaps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import load_checkpoint


def export_model(checkpoint_path: Path, output_dir: Path) -> None:
    model, class_names, img_size = load_checkpoint(checkpoint_path, device="cpu")
    model.eval()

    features_onnx_path = output_dir / "vidhai_features.onnx"
    classifier_npz_path = output_dir / "vidhai_classifier.npz"

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model.features,
            dummy,
            str(features_onnx_path),
            input_names=["input"],
            output_names=["features"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    w0 = model.classifier[0].weight.detach().cpu().numpy().astype(np.float32)
    b0 = model.classifier[0].bias.detach().cpu().numpy().astype(np.float32)
    w3 = model.classifier[3].weight.detach().cpu().numpy().astype(np.float32)
    b3 = model.classifier[3].bias.detach().cpu().numpy().astype(np.float32)

    np.savez(
        classifier_npz_path,
        class_names=np.array(class_names),
        img_size=np.array([img_size], dtype=np.int32),
        w0=w0,
        b0=b0,
        w3=w3,
        b3=b3,
    )

    print(f"Exported ONNX features:    {features_onnx_path} ({features_onnx_path.stat().st_size / 1024**2:.2f} MB)")
    print(f"Exported classifier head:  {classifier_npz_path} ({classifier_npz_path.stat().st_size / 1024**2:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export vidhai PyTorch checkpoint to ONNX")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "vidhai_mobilenetv3.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
    )
    args = parser.parse_args()
    export_model(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
