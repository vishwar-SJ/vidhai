"""Disease classification, Grad-CAM explainability, and visual lesion annotation."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.disease_info import get_disease_info
from src.model import get_eval_transform, get_target_conv_layer


def _encode_jpeg_data_url(bgr_img: np.ndarray, quality: int = 92) -> str:
    """Encode an OpenCV BGR image into a base64 JPEG data URL."""
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode annotated image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _resize_for_display(rgb_img: np.ndarray, max_dim: int = 768) -> np.ndarray:
    """Resize large images while preserving aspect ratio for crisp annotations."""
    h, w = rgb_img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(rgb_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb_img.copy()


def _compute_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_idx: int,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM heatmap for target_idx."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    target_layer = get_target_conv_layer(model)

    def fwd_hook(_module: torch.nn.Module, _inp: Any, output: torch.Tensor) -> None:
        activations.append(output.detach())

    def bwd_hook(_module: torch.nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        score = logits[0, target_idx]
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    act = activations[0][0]      # [C, H, W]
    grad = gradients[0][0]       # [C, H, W]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

    if cam.max() > 1e-8:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    cam_resized = cv2.resize(cam.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    return cam_resized


def _extract_lesion_boxes(
    cam: np.ndarray,
    bgr_img: np.ndarray,
    max_boxes: int = 5,
) -> list[dict[str, Any]]:
    """Extract tight bounding boxes around high-activation diseased regions."""
    h, w = cam.shape
    img_area = float(h * w)
    min_area = max(140.0, img_area * 0.004)

    # Try progressive thresholds so we get focused boxes without enveloping the whole leaf
    boxes: list[dict[str, Any]] = []
    for thresh in (0.58, 0.45, 0.35):
        mask = (cam >= thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidate_boxes: list[dict[str, Any]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = float(bw * bh)
            if area < min_area:
                continue
            # If a single Grad-CAM blob covers >65% of the frame, tighten it to the peak core
            if area > 0.65 * img_area:
                sub_cam = cam[y : y + bh, x : x + bw]
                tight_thresh = max(thresh + 0.18, float(np.percentile(sub_cam, 72)))
                sub_mask = (sub_cam >= tight_thresh).astype(np.uint8) * 255
                sub_cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for sc in sub_cnts:
                    sx, sy, sbw, sbh = cv2.boundingRect(sc)
                    if sbw * sbh >= min_area:
                        region_score = float(cam[y + sy : y + sy + sbh, x + sx : x + sx + sbw].mean())
                        candidate_boxes.append({
                            "x": int(x + sx),
                            "y": int(y + sy),
                            "width": int(sbw),
                            "height": int(sbh),
                            "score": round(region_score, 3),
                        })
            else:
                region_score = float(cam[y : y + bh, x : x + bw].mean())
                candidate_boxes.append({
                    "x": int(x),
                    "y": int(y),
                    "width": int(bw),
                    "height": int(bh),
                    "score": round(region_score, 3),
                })

        if candidate_boxes:
            boxes = candidate_boxes
            break

    # Fallback: center a box around peak Grad-CAM activation if thresholding yielded nothing
    if not boxes:
        py, px = np.unravel_index(np.argmax(cam), cam.shape)
        bw = max(48, int(w * 0.24))
        bh = max(48, int(h * 0.24))
        x0 = max(0, min(w - bw, int(px - bw // 2)))
        y0 = max(0, min(h - bh, int(py - bh // 2)))
        boxes = [{
            "x": x0,
            "y": y0,
            "width": bw,
            "height": bh,
            "score": round(float(cam[y0 : y0 + bh, x0 : x0 + bw].mean()), 3),
        }]

    boxes.sort(key=lambda b: b["score"], reverse=True)
    selected = boxes[:max_boxes]
    for idx, box in enumerate(selected, start=1):
        box["id"] = idx
        box["x_norm"] = round(box["x"] / w, 4)
        box["y_norm"] = round(box["y"] / h, 4)
        box["w_norm"] = round(box["width"] / w, 4)
        box["h_norm"] = round(box["height"] / h, 4)
    return selected


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw a high-contrast pill label that stays within image bounds."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.62, w / 900.0))
    thickness = 1 if scale < 0.55 else 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    pad_x, pad_y = 8, 5
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2 + baseline

    bx = max(4, min(w - box_w - 4, x))
    by = y - box_h - 4
    if by < 4:
        by = min(h - box_h - 4, y + 6)

    cv2.rectangle(img, (bx, by), (bx + box_w, by + box_h), bg_color, -1)
    cv2.putText(
        img,
        text,
        (bx + pad_x, by + pad_y + th),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _render_annotations(
    bgr_img: np.ndarray,
    cam: np.ndarray,
    disease_name: str,
    confidence: float,
    is_healthy: bool,
    boxes: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Render annotated disease boxes and Grad-CAM heatmap overlay images."""
    h, w = bgr_img.shape[:2]

    # Full Grad-CAM overlay image
    heatmap_uint8 = np.uint8(255 * cam)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)
    heatmap_overlay = cv2.addWeighted(bgr_img, 0.58, heatmap_color, 0.42, 0)

    # Annotated image
    annotated = bgr_img.copy()
    if is_healthy:
        border_color = (64, 175, 48)  # BGR emerald green
        cv2.rectangle(annotated, (6, 6), (w - 7, h - 7), border_color, 4)
        _draw_label_pill(
            annotated,
            f"Healthy Leaf ({confidence * 100:.1f}%)",
            12,
            40,
            bg_color=(42, 138, 34),
        )
        return annotated, heatmap_overlay

    # Subtle translucent highlight inside Grad-CAM focus area (> 0.40)
    focus_mask = np.clip((cam - 0.35) / 0.65, 0.0, 1.0)
    tint = np.zeros_like(annotated, dtype=np.uint8)
    tint[:, :] = (40, 65, 235)  # warm crimson/orange tint in BGR
    alpha = (focus_mask * 0.28)[..., None]
    annotated = np.uint8(annotated * (1.0 - alpha) + tint * alpha)

    # Draw bounding boxes & corner accents for each detected lesion cluster
    for box in boxes:
        x, y, bw, bh = box["x"], box["y"], box["width"], box["height"]
        x2, y2 = x + bw, y + bh
        color = (45, 58, 228) if box["id"] == 1 else (24, 146, 245)  # primary crimson, secondary amber

        cv2.rectangle(annotated, (x, y), (x2, y2), color, 2)
        corner_len = max(10, min(22, bw // 4, bh // 4))
        t = 4
        # Top-left, top-right, bottom-left, bottom-right bold corners
        cv2.line(annotated, (x, y), (x + corner_len, y), color, t)
        cv2.line(annotated, (x, y), (x, y + corner_len), color, t)
        cv2.line(annotated, (x2, y), (x2 - corner_len, y), color, t)
        cv2.line(annotated, (x2, y), (x2, y + corner_len), color, t)
        cv2.line(annotated, (x, y2), (x + corner_len, y2), color, t)
        cv2.line(annotated, (x, y2), (x, y2 - corner_len), color, t)
        cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, t)
        cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, t)

        tag = f"#{box['id']} {disease_name}" if box["id"] == 1 else f"Lesion #{box['id']}"
        _draw_label_pill(annotated, tag, x, y, bg_color=color)

    # Summary banner pill at bottom-left
    _draw_label_pill(
        annotated,
        f"Detected: {disease_name} ({confidence * 100:.1f}%)",
        10,
        h - 10,
        bg_color=(28, 36, 46),
    )

    return annotated, heatmap_overlay


def analyze_leaf_image(
    image_bytes: bytes,
    model: torch.nn.Module,
    class_names: list[str],
    img_size: int = 224,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run disease classification, Grad-CAM localization, and visual annotation."""
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb_display = _resize_for_display(np.array(pil_img), max_dim=768)
    bgr_display = cv2.cvtColor(rgb_display, cv2.COLOR_RGB2BGR)
    disp_h, disp_w = bgr_display.shape[:2]

    transform = get_eval_transform(img_size)
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

    top_probs, top_indices = torch.topk(probs, k=min(3, len(class_names)))
    pred_idx = int(top_indices[0].item())
    pred_class = class_names[pred_idx]
    confidence = float(top_probs[0].item())

    info = get_disease_info(pred_class)
    cam = _compute_gradcam(model, input_tensor, pred_idx, disp_w, disp_h)

    boxes = [] if info["is_healthy"] else _extract_lesion_boxes(cam, bgr_display)
    annotated_bgr, heatmap_bgr = _render_annotations(
        bgr_display,
        cam,
        info["disease_name"],
        confidence,
        info["is_healthy"],
        boxes,
    )

    top_predictions = []
    for p, idx in zip(top_probs.tolist(), top_indices.tolist()):
        cname = class_names[idx]
        cinfo = get_disease_info(cname)
        top_predictions.append({
            "class_key": cname,
            "crop": cinfo["crop"],
            "disease_name": cinfo["disease_name"],
            "is_healthy": cinfo["is_healthy"],
            "confidence": round(float(p), 4),
        })

    affected_area_pct = round(float((cam >= 0.45).mean() * 100.0), 1) if not info["is_healthy"] else 0.0

    return {
        "prediction": {
            "class_key": pred_class,
            "crop": info["crop"],
            "disease_name": info["disease_name"],
            "is_healthy": info["is_healthy"],
            "confidence": round(confidence, 4),
            "pathogen_type": info["pathogen_type"],
            "pathogen": info["pathogen"],
            "severity": info["severity"],
            "summary": info["summary"],
            "symptoms": info["symptoms"],
            "preventive_measures": info["preventive_measures"],
            "treatment": info["treatment"],
            "affected_area_pct": affected_area_pct,
        },
        "top_predictions": top_predictions,
        "regions": boxes,
        "images": {
            "original": _encode_jpeg_data_url(bgr_display),
            "annotated": _encode_jpeg_data_url(annotated_bgr),
            "heatmap": _encode_jpeg_data_url(heatmap_bgr),
        },
        "dimensions": {"width": disp_w, "height": disp_h},
    }
