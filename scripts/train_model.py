"""Train MobileNetV3-Large on the PlantVillage color dataset.

Uses balanced class sampling + cached stem spatial features (features[:stem_idx])
followed by multi-epoch fine-tuning of the upper convolutional blocks and classifier
head, then evaluates on the untouched official color_test.txt split.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import (
    DEFAULT_IMG_SIZE,
    build_mobilenet_v3,
    get_eval_transform,
    get_train_transform,
)


class PlantVillageSplitDataset(Dataset):
    """Dataset backed by PlantVillage image paths and integer class labels."""

    def __init__(self, samples: list[Tuple[Path, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label


def load_split_entries(data_dir: Path, split_file: Path) -> Tuple[list[Tuple[Path, str]], list[str]]:
    """Read image paths and class folder names from a PlantVillage split txt file."""
    entries: list[Tuple[Path, str]] = []
    classes_set: set[str] = set()
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if not rel:
                continue
            rel_path = Path(rel)
            class_name = rel_path.parent.name
            full_path = data_dir / rel_path
            if full_path.exists():
                entries.append((full_path, class_name))
                classes_set.add(class_name)
    return entries, sorted(classes_set)


def cap_samples_per_class(
    samples: list[Tuple[Path, int]], max_per_class: int, seed: int
) -> list[Tuple[Path, int]]:
    """Balance dataset by capping each class at max_per_class (0 keeps all)."""
    if max_per_class <= 0:
        return samples
    rng = random.Random(seed)
    by_class: dict[int, list[Tuple[Path, int]]] = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)
    balanced: list[Tuple[Path, int]] = []
    for cls_idx in sorted(by_class):
        items = by_class[cls_idx]
        if len(items) > max_per_class:
            items = rng.sample(items, max_per_class)
        balanced.extend(items)
    return balanced


def extract_spatial_features(
    stem: nn.Module,
    samples: list[Tuple[Path, int]],
    transform,
    batch_size: int,
    device: str,
    label: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run frozen stem once to cache (N, C, H, W) spatial feature maps."""
    ds = PlantVillageSplitDataset(samples, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    stem.eval()
    feats_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    t0 = time.time()
    with torch.no_grad():
        for step, (imgs, lbls) in enumerate(loader, start=1):
            imgs = imgs.to(device)
            feats = stem(imgs).cpu()
            feats_list.append(feats)
            labels_list.append(lbls.cpu())
            if step % 25 == 0 or step == len(loader):
                print(
                    f"  [Extract {label}] {step}/{len(loader)} batches ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def augment_spatial_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply zero-cost spatial flips and mild feature dropout on 7x7 feature maps."""
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    if random.random() < 0.25:
        x = torch.flip(x, dims=[2])
    return x


def evaluate_predictions(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: str,
) -> dict:
    """Compute test accuracy, macro F1, weighted F1, and per-class report."""
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    t0 = time.time()

    with torch.no_grad():
        for step, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.tolist())
            if step % 30 == 0 or step == len(loader):
                print(
                    f"  [Test Eval] {step}/{len(loader)} batches ({time.time() - t0:.1f}s)",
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
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "num_samples": len(all_targets),
        "per_class": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train vidhai PlantVillage classifier")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--max-per-class", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--stem-idx", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 4))
    print(f"Device={device} | threads={torch.get_num_threads()} | stem_idx={args.stem_idx}", flush=True)

    train_split_path = args.data_dir / "splits" / "color_train.txt"
    test_split_path = args.data_dir / "splits" / "color_test.txt"

    train_entries_raw, class_names = load_split_entries(args.data_dir, train_split_path)
    test_entries_raw, _ = load_split_entries(args.data_dir, test_split_path)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    all_train_samples = [(p, class_to_idx[c]) for p, c in train_entries_raw]
    balanced_train_pool = cap_samples_per_class(all_train_samples, args.max_per_class, args.seed)
    test_samples = [(p, class_to_idx[c]) for p, c in test_entries_raw]

    labels_only = [lbl for _, lbl in balanced_train_pool]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    tr_idx, val_idx = next(splitter.split(balanced_train_pool, labels_only))

    train_samples = [balanced_train_pool[i] for i in tr_idx]
    val_samples = [balanced_train_pool[i] for i in val_idx]

    print(
        f"Classes: {len(class_names)} | Balanced Train: {len(train_samples)} | "
        f"Val: {len(val_samples)} | Official Test: {len(test_samples)}",
        flush=True,
    )

    model = build_mobilenet_v3(num_classes=len(class_names), pretrained=True).to(device)
    stem = nn.Sequential(*list(model.features[: args.stem_idx])).to(device)
    head_features = nn.Sequential(*list(model.features[args.stem_idx :])).to(device)

    train_start = time.time()
    print("\nStep 1/3: Extracting spatial features from pretrained backbone stem...", flush=True)
    eval_tf = get_eval_transform(args.img_size)
    aug_tf = get_train_transform(args.img_size)

    # Extract 1 deterministic view + 1 augmented view for training robustness
    tr_f1, tr_y1 = extract_spatial_features(stem, train_samples, eval_tf, args.batch_size, device, "Train-Clean")
    tr_f2, tr_y2 = extract_spatial_features(stem, train_samples, aug_tf, args.batch_size, device, "Train-Aug")
    train_feats = torch.cat([tr_f1, tr_f2], dim=0)
    train_labels = torch.cat([tr_y1, tr_y2], dim=0)

    val_feats, val_labels = extract_spatial_features(stem, val_samples, eval_tf, args.batch_size, device, "Val")

    train_feat_loader = DataLoader(TensorDataset(train_feats, train_labels), batch_size=args.batch_size, shuffle=True)
    val_feat_loader = DataLoader(TensorDataset(val_feats, val_labels), batch_size=args.batch_size, shuffle=False)

    print(
        f"\nStep 2/3: Fine-tuning features[{args.stem_idx}:] + classifier for {args.epochs} epochs...",
        flush=True,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        [
            {"params": head_features.parameters(), "lr": 5e-4},
            {"params": model.classifier.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "vidhai_mobilenetv3.pth"
    metrics_path = args.output_dir / "training_metrics.json"

    best_val_acc = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        head_features.train()
        model.classifier.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0

        for bx, by in train_feat_loader:
            bx = augment_spatial_batch(bx.to(device))
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            h = head_features(bx)
            pooled = model.avgpool(h).flatten(1)
            logits = model.classifier(pooled)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            bs = by.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == by).sum().item())
            tr_total += bs

        scheduler.step()

        # Validation
        head_features.eval()
        model.classifier.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_feat_loader:
                bx, by = bx.to(device), by.to(device)
                h = head_features(bx)
                logits = model.classifier(model.avgpool(h).flatten(1))
                loss = criterion(logits, by)
                bs = by.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == by).sum().item())
                val_total += bs

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)
        ep_sec = time.time() - ep_t0

        print(
            f"  Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
            f"train_loss={tr_loss:.4f}, train_acc={tr_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc*100:.2f}%",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Sync fine-tuned head_features back into model.features[stem_idx:]
            for offset, layer in enumerate(head_features):
                model.features[args.stem_idx + offset].load_state_dict(layer.state_dict())
            torch.save(
                {
                    "architecture": "mobilenet_v3_large",
                    "class_names": class_names,
                    "img_size": args.img_size,
                    "model_state_dict": model.state_dict(),
                    "best_val_acc": round(best_val_acc, 4),
                },
                ckpt_path,
            )

    # Evaluate best checkpoint end-to-end on the full official test split
    print("\nStep 3/3: Evaluating saved model on official color_test.txt split...", flush=True)
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_ds = PlantVillageSplitDataset(test_samples, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_metrics = evaluate_predictions(model, test_loader, class_names, device)
    total_minutes = round((time.time() - train_start) / 60.0, 2)

    summary = {
        "dataset": "mohanty/PlantVillage (Hugging Face mirror, raw/color split)",
        "architecture": "MobileNetV3-Large (ImageNet-1K V2 pretrained)",
        "num_classes": len(class_names),
        "class_names": class_names,
        "max_per_class_cap": args.max_per_class,
        "train_images_used": len(train_samples),
        "train_feature_views": int(len(train_feats)),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "best_val_acc": round(best_val_acc, 4),
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "training_minutes": total_minutes,
        "history": history,
        "per_class_test_report": test_metrics["per_class"],
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nTraining complete in {total_minutes} min | "
        f"Best Val Acc={best_val_acc*100:.2f}% | "
        f"Official Test Acc={test_metrics['accuracy']*100:.2f}% | "
        f"Macro F1={test_metrics['macro_f1']*100:.2f}%",
        flush=True,
    )
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
