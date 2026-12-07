"""Evaluate the saved vidhai checkpoint on the PlantVillage official test split with resume support."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_model import PlantVillageSplitDataset, load_split_entries
from src.model import get_eval_transform, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate vidhai model on color_test.txt")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "vidhai_mobilenetv3.pth",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=PROJECT_ROOT / "models" / "training_metrics.json",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 4))

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model, class_names, img_size = load_checkpoint(args.checkpoint, device=device)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    test_entries_raw, _ = load_split_entries(args.data_dir, args.data_dir / "splits" / "color_test.txt")
    test_samples = [(p, class_to_idx[c]) for p, c in test_entries_raw if c in class_to_idx]

    cache_path = args.metrics_out.parent / ".eval_cache.json"
    all_preds: list[int] = []
    all_targets: list[int] = []
    start_idx = 0

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("total") == len(test_samples):
            all_preds = cached["preds"]
            all_targets = cached["targets"]
            start_idx = len(all_preds)
            print(f"Resuming test evaluation from sample {start_idx}/{len(test_samples)}", flush=True)

    remaining_samples = test_samples[start_idx:]
    if remaining_samples:
        test_ds = PlantVillageSplitDataset(remaining_samples, transform=get_eval_transform(img_size))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        model.eval()
        t0 = time.time()
        with torch.no_grad():
            for step, (images, labels) in enumerate(test_loader, start=1):
                logits = model(images.to(device))
                preds = logits.argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_targets.extend(labels.tolist())
                if step % 5 == 0 or step == len(test_loader):
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"total": len(test_samples), "preds": all_preds, "targets": all_targets}, f)
                    print(
                        f"  [Test Eval] {len(all_preds)}/{len(test_samples)} samples ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    weighted_f1 = f1_score(all_targets, all_preds, average="weighted")
    report = classification_report(
        all_targets,
        all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    summary = {
        "dataset": "mohanty/PlantVillage (Hugging Face mirror, raw/color split)",
        "architecture": "MobileNetV3-Large (ImageNet-1K V2 pretrained)",
        "num_classes": len(class_names),
        "class_names": class_names,
        "best_val_acc": ckpt.get("best_val_acc"),
        "test_samples": len(all_targets),
        "test_accuracy": round(float(acc), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "test_weighted_f1": round(float(weighted_f1), 4),
        "per_class_test_report": report,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if cache_path.exists():
        cache_path.unlink()

    print(
        json.dumps(
            {
                "best_val_acc": summary["best_val_acc"],
                "num_samples": summary["test_samples"],
                "accuracy": summary["test_accuracy"],
                "macro_f1": summary["test_macro_f1"],
                "weighted_f1": summary["test_weighted_f1"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
