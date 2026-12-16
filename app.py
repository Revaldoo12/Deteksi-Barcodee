"""Streamlit web app for medicine barcode authenticity detection (MobileNetV2 + Llama)."""

import html
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

import pandas as pd
import numpy as np
import requests
import streamlit as st
import torch
import torch.nn as nn
import zxingcpp
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
DB_CSV = BASE_DIR / "data" / "Medicine_Details_with_Barcode.csv"
QR_REGISTRY_JSON = BASE_DIR / "data" / "valid_qr_products.json"
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_barcode.pth"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
CM_PATH = BASE_DIR / "models" / "confusion_matrix.png"
HIST_PATH = BASE_DIR / "models" / "training_history.png"
TEST_DIR = BASE_DIR / "dataset" / "test"

IMAGE_SIZE = 224
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
LLAMA_COOLDOWN_SECONDS = 5
LLAMA_MAX_PER_SESSION = 15
GLOBAL_LLAMA_MAX_PER_MIN = 20
GLOBAL_INFER_MAX_PER_MIN = 60
Image.MAX_IMAGE_PIXELS = 25_000_000


@st.cache_resource
def get_global_limiters() -> dict:
    """Process-wide sliding-window rate limiters shared across all visitor sessions."""
    return {
        "lock": threading.Lock(),
        "llama_ts": deque(),
        "infer_ts": deque(),
    }


def allow_global_request(bucket: str, max_per_min: int) -> bool:
    """Return True if request is within global per-minute budget, else False."""
    limiters = get_global_limiters()
    now = time.time()
    cutoff = now - 60.0
    with limiters["lock"]:
        q = limiters[bucket]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= max_per_min:
            return False
        q.append(now)
        return True


def inject_custom_css() -> None:
    """Apply clinical precision typography, elevated cards, and refined widget styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0F172A;
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1160px;
        }
        .mono {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }

        /* Masthead / Header */
        .masthead {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 18px rgba(15, 23, 42, 0.03);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
            flex-wrap: wrap;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.95rem;
        }
        .brand-mark {
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 3px;
            flex-shrink: 0;
        }
        .bm-bar {
            display: inline-block;
            width: 2.5px;
            background: #0F766E;
            border-radius: 2px;
        }
        .verdict-badge {
            width: 26px;
            height: 26px;
            border-radius: 999px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            flex-shrink: 0;
            margin-top: 1px;
        }
        .verdict-badge.ok {
            background: #0F766E;
            color: #FFFFFF;
        }
        .verdict-badge.bad {
            background: #B91C1C;
            color: #FFFFFF;
        }
        .app-title {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #0F172A;
            margin: 0;
            line-height: 1.2;
        }
        .app-subtitle {
            font-size: 0.87rem;
            color: #475569;
            margin-top: 0.22rem;
        }
        .header-stats {
            display: flex;
            gap: 0.75rem;
            flex-wrap: wrap;
        }
        .stat-tile {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.45rem 0.85rem;
            text-align: right;
        }
        .stat-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            font-weight: 600;
        }
        .stat-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.95rem;
            font-weight: 600;
            color: #0F766E;
            font-variant-numeric: tabular-nums;
        }

        /* Elevated Streamlit Containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            padding: 0.35rem 0.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 16px rgba(15, 23, 42, 0.025);
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0;
            margin-bottom: 1.15rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.9rem;
            color: #64748B;
            padding: 0.65rem 1.05rem;
            border-radius: 8px 8px 0 0;
        }
        .stTabs [aria-selected="true"] {
            color: #0F766E !important;
            background: #FFFFFF;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #0F766E !important;
            height: 2.5px !important;
        }

        /* File Uploader & Inputs */
        [data-testid="stFileUploaderDropzone"] {
            background: #F8FAFC;
            border: 1.5px dashed #CBD5E1;
            border-radius: 10px;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #0F766E;
            background: #F0FDFA;
        }
        .stTextInput input {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.9rem;
            border-radius: 8px;
        }

        /* Buttons */
        .stButton > button[kind="primary"] {
            background: #0F766E;
            border: 1px solid #0D645D;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.6rem 1.2rem;
            box-shadow: 0 1px 2px rgba(15, 118, 110, 0.18);
            transition: background-color 0.15s ease, transform 0.1s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background: #0D645D;
            border-color: #0B554F;
        }
        .stButton > button[kind="secondary"],
        [data-testid="stPopover"] > button {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            color: #0F172A;
            border-radius: 8px;
            font-weight: 500;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stPopover"] > button:hover {
            border-color: #0F766E;
            color: #0F766E;
        }

        /* Section Eyebrow */
        .section-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #0F766E;
            margin-bottom: 0.2rem;
        }
        .section-heading {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.85rem 0;
            letter-spacing: -0.015em;
        }

        /* Empty State Pipeline Card */
        .empty-state-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.35rem 1.45rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 16px rgba(15, 23, 42, 0.025);
        }
        .pipeline-step {
            display: flex;
            gap: 0.9rem;
            padding: 0.85rem 0;
            border-bottom: 1px solid #F1F5F9;
        }
        .pipeline-step:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .step-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            color: #0F766E;
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            border-radius: 6px;
            width: 30px;
            height: 30px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .step-title {
            font-size: 0.93rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.15rem;
        }
        .step-desc {
            font-size: 0.84rem;
            color: #475569;
            line-height: 1.45;
        }

        /* Verdict Banners */
        .verdict-ok, .verdict-bad {
            border-radius: 10px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 0.95rem;
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .verdict-ok {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 4px solid #0F766E;
        }
        .verdict-bad {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 4px solid #B91C1C;
        }
        .verdict-icon {
            flex-shrink: 0;
            margin-top: 2px;
        }
        .verdict-heading {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.18rem;
            letter-spacing: -0.01em;
        }
        .verdict-sub {
            font-size: 0.87rem;
            color: #334155;
            font-variant-numeric: tabular-nums;
            line-height: 1.45;
        }

        /* Precision Telemetry Strip */
        .telemetry-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }
        @media (max-width: 640px) {
            .telemetry-grid {
                grid-template-columns: 1fr;
            }
        }
        .telemetry-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .telemetry-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .telemetry-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.28rem;
            font-weight: 600;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
        }
        .telemetry-value.ok { color: #0F766E; }
        .telemetry-value.bad { color: #B91C1C; }
        .conf-track {
            width: 100%;
            height: 6px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 1rem;
        }
        .conf-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Medicine Dossier Card */
        .med-dossier {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F766E;
            border-radius: 10px;
            padding: 1.2rem 1.35rem;
            margin-top: 0.5rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 16px rgba(15, 23, 42, 0.025);
        }
        .med-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.01em;
        }
        .med-mfg {
            font-size: 0.84rem;
            color: #0F766E;
            font-weight: 600;
            padding-bottom: 0.8rem;
            margin-bottom: 0.9rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .med-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.95rem 1.4rem;
            margin-bottom: 0.9rem;
        }
        @media (max-width: 640px) {
            .med-grid {
                grid-template-columns: 1fr;
            }
        }
        .field-label {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.2rem;
            font-weight: 700;
        }
        .field-value {
            font-size: 0.89rem;
            color: #1E293B;
            line-height: 1.55;
        }

        /* Llama Clinical Summary Card */
        .llama-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-top: 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            line-height: 1.65;
            font-size: 0.92rem;
            color: #1E293B;
        }
        .llama-card-head {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #0F766E;
            padding-bottom: 0.6rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #F1F5F9;
        }

        /* Image Forensic Strip */
        .forensic-strip {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.6rem;
            margin: 0.65rem 0 0.9rem 0;
        }
        @media (max-width: 640px) {
            .forensic-strip {
                grid-template-columns: 1fr;
            }
        }
        .forensic-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
        }
        .forensic-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            font-weight: 600;
        }
        .forensic-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.84rem;
            font-weight: 600;
            color: #0F172A;
            margin-top: 0.1rem;
        }
        .cv-box-label {
            font-size: 0.74rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }
        .app-footer {
            margin-top: 2.2rem;
            padding-top: 1rem;
            border-top: 1px solid #E2E8F0;
            font-size: 0.78rem;
            color: #64748B;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        [data-testid="stHeaderActionElements"] {
            display: none !important;
        }
        footer {
            visibility: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_database() -> pd.DataFrame:
    """Load the medicine reference CSV with EAN-13 barcodes and NIE."""
    return pd.read_csv(DB_CSV, dtype={"Barcode": str, "Registration_Number": str})


@st.cache_resource
def load_qr_registry() -> dict[str, str]:
    """Load valid pharmacy QR product IDs mapped to lowercase names."""
    if not QR_REGISTRY_JSON.exists():
        return {}
    return json.loads(QR_REGISTRY_JSON.read_text(encoding="utf-8"))


@st.cache_resource
def load_cnn_model():
    """Load the trained MobileNetV2 checkpoint and calibrated temperature."""
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    temperature = float(ckpt.get("temperature", 1.0))

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_features, len(class_to_idx)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, idx_to_class, temperature


def _build_inference_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def locate_and_decode_barcode(image: Image.Image) -> dict:
    """Detect barcode/QR with multi-pass zxing-cpp and extract padded ROI."""
    rgb = image.convert("RGB")
    passes = [
        rgb,
        ImageOps.autocontrast(rgb),
        rgb.filter(ImageFilter.SHARPEN),
        ImageOps.mirror(rgb),
    ]
    for candidate in passes:
        results = zxingcpp.read_barcodes(candidate)
        for res in results:
            if not res.text:
                continue
            pos = res.position
            xs = [pos.top_left.x, pos.top_right.x, pos.bottom_right.x, pos.bottom_left.x]
            ys = [pos.top_left.y, pos.top_right.y, pos.bottom_right.y, pos.bottom_left.y]
            w, h = rgb.size
            x1, x2 = max(0, min(xs)), min(w, max(xs))
            y1, y2 = max(0, min(ys)), min(h, max(ys))
            bbox = (x1, y1, x2, y2) if (x2 - x1 > 10 and y2 - y1 > 10) else None
            if bbox:
                pad_x = max(12, int((x2 - x1) * 0.18))
                pad_y = max(12, int((y2 - y1) * 0.18))
                roi = rgb.crop((max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y)))
            else:
                roi = rgb
            return {
                "text": res.text.strip(),
                "format": str(res.format),
                "bbox": bbox,
                "roi_image": roi,
            }
    return {"text": "", "format": "", "bbox": None, "roi_image": rgb}


def analyze_image_quality(image: Image.Image) -> dict:
    """Compute lightweight sharpness and contrast diagnostics on the inspected ROI."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return {"sharpness_label": "-", "sharpness_score": 0.0, "contrast_label": "-", "contrast_score": 0.0}
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness = float((np.mean(gx ** 2) + np.mean(gy ** 2)) * 0.5)
    p5, p95 = np.percentile(gray, [5, 95])
    contrast = float(p95 - p5)

    if sharpness >= 450:
        sharp_lbl = "Tajam"
    elif sharpness >= 120:
        sharp_lbl = "Sedang"
    else:
        sharp_lbl = "Buram"

    if contrast >= 140:
        cont_lbl = "Tinggi"
    elif contrast >= 70:
        cont_lbl = "Sedang"
    else:
        cont_lbl = "Rendah"

    return {
        "sharpness_label": sharp_lbl,
        "sharpness_score": sharpness,
        "contrast_label": cont_lbl,
        "contrast_score": contrast,
    }


def predict_barcode_image(
    image: Image.Image, model, idx_to_class: dict, temperature: float = 1.0
) -> tuple[str, float, dict, int]:
    """Run calibrated 3-view Test-Time Augmentation (TTA) MobileNetV2 inference on a PIL image."""
    rgb = image.convert("RGB")
    views = [
        rgb,
        ImageOps.autocontrast(rgb),
        rgb.filter(ImageFilter.SHARPEN),
    ]
    tf = _build_inference_transform()
    batch = torch.stack([tf(v) for v in views], dim=0)
    with torch.inference_mode():
        logits = model(batch)
        probs = torch.softmax(logits / max(temperature, 1e-3), dim=1).mean(dim=0).numpy()

    pred_idx = int(probs.argmax())
    pred_label = idx_to_class[pred_idx]
    confidence = float(probs[pred_idx])
    prob_map = {idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
    return pred_label, confidence, prob_map, pred_idx


def generate_gradcam_overlay(roi_image: Image.Image, model, target_class_idx: int) -> Image.Image:
    """Compute Grad-CAM saliency overlay on MobileNetV2's last convolutional block."""
    rgb = roi_image.convert("RGB")
    tf = _build_inference_transform()
    tensor = tf(rgb).unsqueeze(0).requires_grad_(True)

    activations = []
    gradients = []
    target_layer = model.features[-1]

    def fwd_hook(_module, _inp, out):
        activations.append(out)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        out = model(tensor)
        score = out[0, target_class_idx]
        score.backward()

        act = activations[0].detach()[0]
        grad = gradients[0].detach()[0]
        weights = grad.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)

    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(rgb.size, Image.Resampling.BILINEAR)
    heat = np.asarray(cam_img, dtype=np.float32) / 255.0

    # Clinical heatmap ramp: transparent cool -> amber -> crimson
    r = np.clip(heat * 2.2, 0.0, 1.0) * 235.0
    g = np.clip(1.4 - np.abs(heat - 0.55) * 2.6, 0.0, 1.0) * 185.0
    b = np.clip(1.0 - heat * 1.8, 0.0, 1.0) * 160.0
    heat_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

    base = np.asarray(rgb, dtype=np.float32)
    alpha = (0.18 + 0.45 * heat)[..., None]
    blended = np.clip(base * (1.0 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def draw_bbox_overlay(image: Image.Image, bbox: tuple | None, fmt: str, is_ok: bool) -> Image.Image:
    """Draw a clean bounding box around the detected barcode/QR region."""
    canvas = image.convert("RGB").copy()
    if bbox is None:
        return canvas
    draw = ImageDraw.Draw(canvas)
    color = (15, 118, 110) if is_ok else (185, 28, 28)
    x1, y1, x2, y2 = bbox
    width = max(2, min(canvas.size) // 90)
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return canvas


def is_valid_ean13(code: str) -> bool:
    """Verify 13-digit EAN-13 checksum."""
    code = code.strip()
    if len(code) != 13 or not code.isdigit():
        return False
    digits = [int(d) for d in code]
    checksum = (10 - ((sum(digits[0:12:2]) + 3 * sum(digits[1:12:2])) % 10)) % 10
    return checksum == digits[12]


def is_valid_bpom_nie(code: str) -> bool:
    """Check whether code matches standard Indonesian BPOM NIE registration format."""
    cleaned = re.sub(r"[\s\-]+", "", code.strip().upper())
    return bool(
        re.match(
            r"^(?:DKL|DBL|GKL|GBL|BTL|BKL|TR|TI|TL|SD|SI|SL|FF|HT)[0-9]{9,13}[A-Z0-9]{0,3}$",
            cleaned,
        )
    )


def render_bpom_cek_klik(raw_code: str) -> None:
    """Render interactive BPOM Cek KLIK physical checklist and official portal link."""
    with st.expander("Checklist Fisik Cek KLIK BPOM & Verifikasi Izin Edar", expanded=False):
        if raw_code and is_valid_bpom_nie(raw_code):
            st.info(
                f"Kode `{raw_code}` sesuai pola Nomor Izin Edar (NIE) BPOM. "
                "Lanjutkan verifikasi di portal resmi BPOM."
            )
        st.checkbox("K — Kemasan masih utuh, segel tidak rusak/sobek", key=f"klik_k_{raw_code[:24]}")
        st.checkbox("L — Label nama obat, komposisi, dan aturan pakai tercetak jelas", key=f"klik_l_{raw_code[:24]}")
        st.checkbox("I — Izin Edar (NIE) cocok saat dicek di kanal resmi BPOM", key=f"klik_i_{raw_code[:24]}")
        st.checkbox("K — Kedaluwarsa belum terlewati", key=f"klik_kd_{raw_code[:24]}")
        st.link_button("Buka Portal Resmi Cek BPOM", "https://cekbpom.pom.go.id/", width="stretch")


def lookup_medicine(df: pd.DataFrame, code_str: str) -> dict | None:
    """Look up an EAN-13 barcode or BPOM registration number (NIE) in the medicine database."""
    code_str = code_str.strip()
    if not code_str:
        return None
    matches = df[df["Barcode"] == code_str]
    if matches.empty and "Registration_Number" in df.columns:
        cleaned = re.sub(r"[\s\-]+", "", code_str.upper())
        matches = df[df["Registration_Number"].astype(str).str.upper() == cleaned]
    if matches.empty:
        return None
    return matches.iloc[0].to_dict()


def parse_qr_payload(raw_text: str) -> dict | None:
    """Parse structured product metadata from a decoded QR code string."""
    text = raw_text.strip()
    if not text or (text.isdigit() and len(text) == 13):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    info = {"raw": text, "id": "", "name": "", "packaging": "", "price": ""}
    id_match = re.search(r"(?:product\s*)?id\s*:\s*(\d+)", text, re.IGNORECASE)
    if id_match:
        info["id"] = str(int(id_match.group(1)))
    for line in lines:
        low = line.lower()
        if low.startswith("name:"):
            info["name"] = line.split(":", 1)[1].strip()
        elif low.startswith("pack:") or low.startswith("packaging:"):
            info["packaging"] = line.split(":", 1)[1].strip()
        elif low.startswith("price:"):
            info["price"] = line.split(":", 1)[1].strip()
    if not info["name"] and len(lines) >= 2 and (lines[0].lower().startswith("id:") or lines[0].lower().startswith("product id:")):
        info["name"] = lines[1]
    elif not info["name"]:
        info["name"] = lines[0]
    return info


def is_qr_registered(qr_info: dict | None, registry: dict[str, str]) -> bool:
    """Check whether decoded QR metadata matches a registered product in the database."""
    if not qr_info or not registry:
        return False
    prod_id = qr_info.get("id", "")
    if not prod_id or prod_id not in registry:
        return False
    expected_prefix = registry[prod_id][:18]
    actual_norm = re.sub(r"[^a-z0-9]+", " ", qr_info.get("name", "").lower()).strip()
    expected_norm = re.sub(r"[^a-z0-9]+", " ", expected_prefix.lower()).strip()
    return bool(expected_norm and expected_norm[:12] in actual_norm)


def build_llama_prompt(
    cnn_label: str,
    confidence: float,
    barcode_str: str,
    checksum_ok: bool | None,
    med_info: dict | None,
) -> str:
    """Construct a structured prompt for Llama to explain the verification result."""
    med_summary = "Tidak ditemukan di database obat terdaftar."
    if med_info:
        med_summary = (
            f"Nama Obat: {med_info.get('Medicine Name')}\n"
            f"Komposisi: {med_info.get('Composition')}\n"
            f"Kegunaan: {med_info.get('Uses')}\n"
            f"Efek Samping: {med_info.get('Side_effects')}\n"
            f"Produsen: {med_info.get('Manufacturer')}"
        )

    checksum_text = (
        "Tidak diisi"
        if checksum_ok is None
        else ("Valid (EAN-13)" if checksum_ok else "Tidak valid")
    )

    return f"""Kamu adalah asisten AI verifikasi keamanan obat. Berikan analisis singkat, jelas, dan mudah dipahami dalam Bahasa Indonesia berdasarkan hasil pemeriksaan berikut:

- Prediksi Visual Barcode (CNN MobileNetV2): {cnn_label.upper()} (keyakinan {confidence:.1%})
- Nomor Barcode: {barcode_str or 'Tidak diinput'}
- Status Checksum EAN-13: {checksum_text}
- Data Referensi Obat:
{med_summary}

Tugasmu (jawab seluruhnya dalam Bahasa Indonesia):
1. Jelaskan kesimpulan status keaslian obat (Asli / Mencurigakan / Palsu) berdasarkan kombinasi skor visual CNN dan kecocokan database.
2. Jika data obat ditemukan, terjemahkan dan rangkum kegunaan serta efek samping pentingnya ke Bahasa Indonesia secara singkat.
3. Berikan 2-3 saran langkah aman untuk pengguna (misal cek fisik kemasan/BPOM, beli di apotek resmi)."""


def ask_llama_ollama(prompt: str, model_name: str, base_url: str) -> str:
    """Call local Ollama server."""
    resp = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json={"model": model_name, "prompt": prompt, "stream": False},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


@st.cache_data(ttl=300)
def fetch_groq_llama_models(api_key: str) -> list[str]:
    """Fetch active chat-capable Llama models available for the given Groq API key."""
    if not api_key:
        return []
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if not resp.ok:
            return []
        excluded = ("guard", "whisper", "tts", "playai", "safeguard", "orpheus", "canopylabs", "allam")
        models_list = [
            m["id"]
            for m in resp.json().get("data", [])
            if m.get("active", True)
            and not any(bad in m.get("id", "").lower() for bad in excluded)
        ]
        llama_only = [m for m in models_list if "llama" in m.lower()]
        return llama_only if llama_only else models_list
    except Exception:
        return []


def ask_llama_groq(prompt: str, model_name: str, api_key: str) -> str:
    """Call Groq OpenAI-compatible API for Llama, trying available models on 404."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = "https://api.groq.com/openai/v1/chat/completions"

    candidates = [model_name]
    for m in fetch_groq_llama_models(api_key):
        if m not in candidates:
            candidates.append(m)

    last_resp = None
    for candidate in candidates:
        payload = {
            "model": candidate,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=45)
        last_resp = resp
        if resp.ok:
            return resp.json()["choices"][0]["message"]["content"].strip()
        if resp.status_code != 404:
            break

    raise RuntimeError(f"Layanan Groq mengembalikan status {last_resp.status_code}.")


def render_llama_menu() -> tuple[str, str, str, str]:
    """Render collapsible popover menu for Llama backend settings."""
    try:
        secret_groq_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_groq_key = ""
    secret_groq_key = secret_groq_key or os.getenv("GROQ_API_KEY", "")

    with st.popover("Pengaturan Llama", width="stretch"):
        if secret_groq_key:
            llama_backend = "Groq API"
            groq_key = secret_groq_key
            ollama_url = ""
            st.caption("Mode aman aktif: API Key Groq tersimpan di Secrets server.")
            available_models = fetch_groq_llama_models(groq_key)
            if available_models:
                llama_model = st.selectbox("Model Groq", available_models)
            else:
                llama_model = st.text_input("Model Groq", value="llama-3.3-70b-versatile")
        else:
            llama_backend = st.radio("Penyedia AI", ["Ollama (Lokal)", "Groq API"], index=0)
            if llama_backend == "Ollama (Lokal)":
                ollama_url = st.text_input("Alamat Server Ollama", value="http://localhost:11434")
                llama_model = st.text_input("Model Ollama", value="llama3.2")
                groq_key = ""
            else:
                groq_key = st.text_input("Kunci API Groq", type="password")
                available_models = fetch_groq_llama_models(groq_key)
                if available_models:
                    llama_model = st.selectbox("Model Groq", available_models)
                else:
                    llama_model = st.text_input("Model Groq", value="llama-3.3-70b-versatile")
                ollama_url = ""

    return llama_backend, llama_model, groq_key, ollama_url


def main():
    st.set_page_config(
        page_title="MedScan AI — Deteksi Barcode Obat",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    if not DB_CSV.exists() or not MODEL_PATH.exists():
        st.error(
            "Database atau model belum tersedia. Jalankan `scripts/prepare_data.py` "
            "dan `scripts/train_model.py` terlebih dahulu."
        )
        return

    df = load_database()
    qr_registry = load_qr_registry()
    model, idx_to_class, temperature = load_cnn_model()

    test_acc_text = "-"
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        test_acc_text = f"{metrics['test_accuracy']:.2%}"

    head_left, head_right = st.columns([3.4, 1], vertical_alignment="center")
    with head_left:
        st.markdown(
            f"""<div class="masthead">
<div class="brand-wrap">
<div class="brand-mark"><span class="bm-bar" style="height:16px;"></span><span class="bm-bar" style="height:22px;width:3.5px;"></span><span class="bm-bar" style="height:14px;"></span><span class="bm-bar" style="height:20px;"></span></div>
<div>
<div class="app-title">MedScan AI &mdash; Deteksi Keaslian Barcode Obat</div>
<div class="app-subtitle">Verifikasi visual MobileNetV2, validasi registry terdaftar, dan analisis klinis Llama.</div>
</div>
</div>
<div class="header-stats">
<div class="stat-tile"><div class="stat-label">Akurasi Model</div><div class="stat-val">{test_acc_text}</div></div>
<div class="stat-tile"><div class="stat-label">Database Obat</div><div class="stat-val">{len(df):,}</div></div>
</div>
</div>""",
            unsafe_allow_html=True,
        )
    with head_right:
        llama_backend, llama_model, groq_key, ollama_url = render_llama_menu()

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    if "scan_history" not in st.session_state:
        st.session_state.scan_history = []
    if "llama_calls" not in st.session_state:
        st.session_state.llama_calls = 0
    if "last_llama_ts" not in st.session_state:
        st.session_state.last_llama_ts = 0.0
    st.session_state.setdefault("preset_code", "")

    tab_scan, tab_catalog, tab_history, tab_perf = st.tabs(
        ["Pemeriksaan Barcode", "Katalog Database Obat", "Riwayat Pemeriksaan", "Evaluasi Model"]
    )

    with tab_scan:
        col_left, col_right = st.columns([1, 1.35], gap="large")

        with col_left:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-eyebrow">Langkah 1</div>'
                    '<div class="section-heading">Input Barcode atau QR</div>',
                    unsafe_allow_html=True,
                )
                input_mode = st.radio(
                    "Sumber gambar",
                    ["Unggah Gambar", "Kamera", "Pilih Sampel Uji"],
                    horizontal=True,
                )

                selected_image = None
                scan_meta = {"text": "", "format": "", "bbox": None, "roi_image": None}
                auto_barcode = ""
                input_source_id = "empty"

                if input_mode == "Unggah Gambar":
                    uploaded = st.file_uploader(
                        "Unggah foto atau gambar barcode (.png, .jpg)",
                        type=["png", "jpg", "jpeg"],
                    )
                    if uploaded:
                        if uploaded.size > MAX_UPLOAD_BYTES:
                            st.error("Ukuran file melebihi batas maksimal 5 MB.")
                        else:
                            selected_image = Image.open(uploaded)
                            input_source_id = f"upload_{uploaded.name}_{uploaded.size}"
                            scan_meta = locate_and_decode_barcode(selected_image)
                            auto_barcode = scan_meta["text"]
                elif input_mode == "Kamera":
                    flip_cam = st.checkbox("Balik tampilan kamera (Flip Horizontal)", value=True)
                    if flip_cam:
                        st.markdown(
                            "<style>[data-testid='stCameraInput'] video, [data-testid='stCameraInput'] img "
                            "{ transform: scaleX(-1) !important; -webkit-transform: scaleX(-1) !important; }</style>",
                            unsafe_allow_html=True,
                        )
                    cam_photo = st.camera_input("Arahkan kamera ke barcode kemasan obat")
                    if cam_photo:
                        selected_image = Image.open(cam_photo)
                        if flip_cam:
                            selected_image = ImageOps.mirror(selected_image)
                        input_source_id = f"cam_{cam_photo.size}_{flip_cam}"
                        scan_meta = locate_and_decode_barcode(selected_image)
                        auto_barcode = scan_meta["text"]
                else:
                    sample_cls = st.selectbox("Kategori sampel", ["asli", "palsu"])
                    sample_files = sorted((TEST_DIR / sample_cls).glob("*.png"))
                    if sample_files:
                        chosen = st.selectbox("File sampel", sample_files, format_func=lambda p: p.name)
                        selected_image = Image.open(chosen)
                        input_source_id = f"sample_{chosen.name}"
                        scan_meta = locate_and_decode_barcode(selected_image)
                        auto_barcode = scan_meta["text"]
                        if not auto_barcode:
                            parts = chosen.stem.split("_")
                            if len(parts) >= 4 and parts[3].isdigit():
                                auto_barcode = parts[3]

                def _set_preset_code(widget_key: str, code_val: str) -> None:
                    st.session_state.preset_code = code_val
                    st.session_state[widget_key] = code_val

                if auto_barcode:
                    st.session_state.preset_code = ""
                default_code = auto_barcode or st.session_state.get("preset_code", "")
                text_key = f"barcode_{input_source_id}"
                barcode_input = st.text_input(
                    "Nomor Barcode EAN-13 / Nomor Registrasi (NIE)",
                    value=default_code,
                    key=text_key,
                    placeholder="Ketik 13 digit EAN-13 atau NIE (mis. DKL2600100000A1)...",
                )

                if selected_image is None:
                    c_ok, c_bad = st.columns(2)
                    with c_ok:
                        st.button(
                            "Coba NIE Terdaftar",
                            on_click=_set_preset_code,
                            args=(text_key, "DKL2600100000A1"),
                            width="stretch",
                        )
                    with c_bad:
                        st.button(
                            "Coba NIE Palsu",
                            on_click=_set_preset_code,
                            args=(text_key, "DKL9999999999Z9"),
                            width="stretch",
                        )

                if selected_image is not None:
                    st.image(selected_image, caption="Pratinjau Gambar", width="stretch")

        with col_right:
            st.markdown(
                '<div class="section-eyebrow">Langkah 2</div>'
                '<div class="section-heading">Hasil Pemeriksaan &amp; Validasi</div>',
                unsafe_allow_html=True,
            )
            manual_code = barcode_input.strip()
            if selected_image is None and not manual_code:
                st.markdown(
                    """<div class="empty-state-card">
<div style="font-weight: 700; font-size: 0.98rem; color: #0F172A; margin-bottom: 0.25rem;">Alur Verifikasi Keaslian 3-Lapis</div>
<div style="font-size: 0.85rem; color: #64748B; margin-bottom: 0.65rem;">Unggah gambar barcode/QR, gunakan kamera, pilih sampel uji, atau ketik 13 digit EAN-13 di panel kiri.</div>
<div class="pipeline-step"><div class="step-num">01</div><div><div class="step-title">Inspeksi Visual MobileNetV2</div><div class="step-desc">Menganalisis kualitas cetakan, artefak fotokopi/salinan, dan ketajaman modul barcode maupun QR Code.</div></div></div>
<div class="pipeline-step"><div class="step-num">02</div><div><div class="step-title">Validasi Registry &amp; Checksum EAN-13</div><div class="step-desc">Membaca kode secara otomatis lalu mencocokkannya dengan 11.825+ data obat dan registry QR resmi.</div></div></div>
<div class="pipeline-step"><div class="step-num">03</div><div><div class="step-title">Ringkasan Farmakologi Llama</div><div class="step-desc">Menyusun penjelasan komposisi, indikasi medis, serta rekomendasi kehati-hatian bagi pasien.</div></div></div>
</div>""",
                    unsafe_allow_html=True,
                )
            elif selected_image is None and manual_code:
                is_ean = manual_code.isdigit() and len(manual_code) == 13
                is_nie = is_valid_bpom_nie(manual_code)
                checksum_ok = is_valid_ean13(manual_code) if is_ean else None
                med_info = lookup_medicine(df, manual_code) if (is_ean or is_nie) else None
                qr_info = None if (is_ean or is_nie) else parse_qr_payload(manual_code)
                qr_registered = is_qr_registered(qr_info, qr_registry) if qr_info else False
                is_registered = bool(med_info) or qr_registered

                manual_ok = is_registered and (checksum_ok is not False)
                manual_product = (
                    med_info["Medicine Name"]
                    if med_info
                    else (qr_info["name"] if qr_info and qr_info["name"] else "Tidak terdaftar")
                )
                manual_entry = {
                    "Sumber": "manual_input",
                    "Status": "ASLI" if manual_ok else "PALSU",
                    "Keyakinan": "Database",
                    "Barcode": manual_code[:32] + ("..." if len(manual_code) > 32 else ""),
                    "Nama Obat": manual_product,
                }
                if (
                    not st.session_state.scan_history
                    or st.session_state.scan_history[0]["Sumber"] != "manual_input"
                    or st.session_state.scan_history[0]["Barcode"] != manual_entry["Barcode"]
                ):
                    st.session_state.scan_history.insert(0, manual_entry)
                    st.session_state.scan_history = st.session_state.scan_history[:20]

                if is_registered and (checksum_ok is not False):
                    st.markdown(
                        f"""<div class="verdict-ok">
<div class="verdict-badge ok">OK</div>
<div>
<div class="verdict-heading">Status Database: TERDAFTAR RESMI</div>
<div class="verdict-sub">Nomor <span class="mono">{html.escape(manual_code)}</span> cocok di database obat. Unggah foto barcode jika ingin inspeksi visual CNN.</div>
</div>
</div>""",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""<div class="verdict-bad">
<div class="verdict-badge bad">!</div>
<div>
<div class="verdict-heading">Status Database: TIDAK TERDAFTAR / TIDAK VALID</div>
<div class="verdict-sub">Kode <span class="mono">{html.escape(manual_code)}</span> tidak ditemukan di database resmi atau format/checksum tidak valid.</div>
</div>
</div>""",
                        unsafe_allow_html=True,
                    )

                if is_nie:
                    mid_label = "Format NIE BPOM"
                    chk_txt = "Valid"
                    chk_cls = "ok"
                else:
                    mid_label = "Checksum EAN-13"
                    chk_txt = "Valid" if checksum_ok else ("Tidak valid" if checksum_ok is False else "Non-EAN13")
                    chk_cls = "ok" if checksum_ok else ("bad" if checksum_ok is False else "")
                st.markdown(
                    f"""<div class="telemetry-grid">
<div class="telemetry-card"><div class="telemetry-label">Status Database</div><div class="telemetry-value {'ok' if is_registered else 'bad'}" style="font-size:1.08rem;">{'Terdaftar' if is_registered else 'Tidak Ada'}</div></div>
<div class="telemetry-card"><div class="telemetry-label">{mid_label}</div><div class="telemetry-value {chk_cls}" style="font-size:1.08rem;">{chk_txt}</div></div>
<div class="telemetry-card"><div class="telemetry-label">Inspeksi Visual</div><div class="telemetry-value" style="font-size:1.02rem;color:#64748B;">Belum Ada Foto</div></div>
</div>""",
                    unsafe_allow_html=True,
                )

                if med_info:
                    nie_val = str(med_info.get("Registration_Number") or "").strip()
                    mfg_line = html.escape(str(med_info["Manufacturer"]))
                    if nie_val and nie_val != "nan":
                        mfg_line += f' &bull; <span class="mono">NIE: {html.escape(nie_val)}</span>'
                    st.markdown(
                        f"""<div class="med-dossier">
<div class="med-title">{html.escape(str(med_info['Medicine Name']))}</div>
<div class="med-mfg">{mfg_line}</div>
<div class="med-grid">
<div><div class="field-label">Komposisi</div><div class="field-value">{html.escape(str(med_info['Composition']))}</div></div>
<div><div class="field-label">Kegunaan</div><div class="field-value">{html.escape(str(med_info['Uses']))}</div></div>
</div>
<div><div class="field-label">Efek Samping</div><div class="field-value">{html.escape(str(med_info['Side_effects']))}</div></div>
</div>""",
                        unsafe_allow_html=True,
                    )
                elif qr_info:
                    st.markdown(
                        f"""<div class="med-dossier">
<div class="med-title">{html.escape(str(qr_info['name']))}</div>
<div class="med-mfg">Data Terbaca dari Teks QR</div>
<div class="med-grid">
<div><div class="field-label">Kemasan</div><div class="field-value">{html.escape(str(qr_info['packaging'] or '-'))}</div></div>
<div><div class="field-label">Harga Tercatat</div><div class="field-value">{html.escape(str(qr_info['price'] or '-'))}</div></div>
</div>
</div>""",
                        unsafe_allow_html=True,
                    )
                render_bpom_cek_klik(manual_code)
            elif not allow_global_request("infer_ts", GLOBAL_INFER_MAX_PER_MIN):
                st.error("Server sedang sibuk menerima banyak permintaan. Silakan tunggu 1 menit lalu coba lagi.")
            else:
                roi_img = scan_meta["roi_image"] if scan_meta["roi_image"] is not None else selected_image
                pred_label, confidence, prob_map, pred_idx = predict_barcode_image(
                    roi_img, model, idx_to_class, temperature=temperature
                )
                quality = analyze_image_quality(roi_img)
                raw_code = auto_barcode.strip() or barcode_input.strip()
                is_ean = raw_code.isdigit() and len(raw_code) == 13
                is_nie = is_valid_bpom_nie(raw_code)
                checksum_ok = is_valid_ean13(raw_code) if is_ean else None
                med_info = lookup_medicine(df, raw_code) if (is_ean or is_nie) else None
                qr_info = None if (is_ean or is_nie) else parse_qr_payload(raw_code)
                qr_registered = is_qr_registered(qr_info, qr_registry) if qr_info else False

                is_registered = bool(med_info) or qr_registered
                final_authentic = (pred_label == "asli") and (is_registered if raw_code else True)

                product_name = (
                    med_info["Medicine Name"]
                    if med_info
                    else (qr_info["name"] if qr_info and qr_info["name"] else "Tidak terdaftar")
                )

                history_entry = {
                    "Sumber": input_source_id,
                    "Status": "ASLI" if final_authentic else "PALSU",
                    "Keyakinan": f"{confidence:.2%}",
                    "Barcode": raw_code[:32] + ("..." if len(raw_code) > 32 else "") if raw_code else "-",
                    "Nama Obat": product_name,
                }
                if (
                    not st.session_state.scan_history
                    or st.session_state.scan_history[0]["Sumber"] != input_source_id
                    or st.session_state.scan_history[0]["Barcode"] != history_entry["Barcode"]
                ):
                    st.session_state.scan_history.insert(0, history_entry)
                    st.session_state.scan_history = st.session_state.scan_history[:20]

                ok_icon = '<div class="verdict-badge ok">OK</div>'
                bad_icon = '<div class="verdict-badge bad">!</div>'

                if final_authentic and pred_label == "asli":
                    st.markdown(
                        f"""
                        <div class="verdict-ok">
                            {ok_icon}
                            <div>
                                <div class="verdict-heading">Status Akhir: TERVERIFIKASI ASLI</div>
                                <div class="verdict-sub">Visual CNN: Asli (<span class="mono">{confidence:.2%}</span>) &bull; Data cocok di database terdaftar.</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif pred_label == "asli" and raw_code and not is_registered:
                    st.markdown(
                        f"""
                        <div class="verdict-bad">
                            {bad_icon}
                            <div>
                                <div class="verdict-heading">Status Akhir: PALSU / TIDAK TERDAFTAR</div>
                                <div class="verdict-sub">Cetakan visual terlihat mulus (<span class="mono">{confidence:.2%}</span>), tetapi produk atau ID tidak terdaftar di database resmi.</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="verdict-bad">
                            {bad_icon}
                            <div>
                                <div class="verdict-heading">Status Akhir: PALSU / MENCURIGAKAN</div>
                                <div class="verdict-sub">Keyakinan visual MobileNetV2: <strong class="mono">{confidence:.2%}</strong></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                p_asli = prob_map.get("asli", 0.0)
                p_palsu = prob_map.get("palsu", 0.0)
                if qr_info:
                    third_label = "Format Kode"
                    third_val = "QR Code"
                    third_cls = "ok" if qr_registered else "bad"
                else:
                    third_label = "Checksum EAN-13"
                    third_val = "Belum diisi" if checksum_ok is None else ("Valid" if checksum_ok else "Tidak valid")
                    third_cls = "ok" if checksum_ok else ("bad" if checksum_ok is False else "")

                bar_color = "#0F766E" if final_authentic and pred_label == "asli" else "#B91C1C"
                bar_pct = min(max(confidence, 0.0), 1.0) * 100.0
                st.markdown(
                    f"""
                    <div class="telemetry-grid">
                        <div class="telemetry-card">
                            <div class="telemetry-label">Probabilitas Asli</div>
                            <div class="telemetry-value ok">{p_asli:.2%}</div>
                        </div>
                        <div class="telemetry-card">
                            <div class="telemetry-label">Probabilitas Palsu</div>
                            <div class="telemetry-value {'bad' if p_palsu >= 0.5 else ''}">{p_palsu:.2%}</div>
                        </div>
                        <div class="telemetry-card">
                            <div class="telemetry-label">{third_label}</div>
                            <div class="telemetry-value {third_cls}" style="font-size: 1.08rem;">{third_val}</div>
                        </div>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width: {bar_pct:.1f}%; background: {bar_color};"></div>
                    </div>
                    <div class="forensic-strip">
                        <div class="forensic-item">
                            <div class="forensic-label">Ketajaman Citra</div>
                            <div class="forensic-val">{quality['sharpness_label']} ({quality['sharpness_score']:.0f})</div>
                        </div>
                        <div class="forensic-item">
                            <div class="forensic-label">Kontras Cetak</div>
                            <div class="forensic-val">{quality['contrast_label']} ({quality['contrast_score']:.0f})</div>
                        </div>
                        <div class="forensic-item">
                            <div class="forensic-label">Lokalisasi ROI</div>
                            <div class="forensic-val">{'Terkunci (' + html.escape(scan_meta['format']) + ')' if scan_meta['bbox'] else 'Frame Penuh (TTA)'}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("Visualisasi Computer Vision (ROI Bounding Box & Grad-CAM)", expanded=True):
                    cv_c1, cv_c2 = st.columns(2, gap="medium")
                    with cv_c1:
                        st.markdown('<div class="cv-box-label">Deteksi ROI &amp; Bounding Box</div>', unsafe_allow_html=True)
                        bbox_img = draw_bbox_overlay(
                            selected_image,
                            scan_meta["bbox"],
                            scan_meta["format"],
                            final_authentic and pred_label == "asli",
                        )
                        st.image(bbox_img, width="stretch")
                    with cv_c2:
                        st.markdown('<div class="cv-box-label">Peta Fokus AI (Grad-CAM)</div>', unsafe_allow_html=True)
                        cam_overlay = generate_gradcam_overlay(roi_img, model, pred_idx)
                        st.image(cam_overlay, width="stretch")

                if raw_code:
                    if med_info:
                        nie_val = str(med_info.get("Registration_Number") or "").strip()
                        mfg_line = html.escape(str(med_info["Manufacturer"]))
                        if nie_val and nie_val != "nan":
                            mfg_line += f' &bull; <span class="mono">NIE: {html.escape(nie_val)}</span>'
                        st.markdown(
                            f"""
                            <div class="med-dossier">
                                <div class="med-title">{html.escape(str(med_info['Medicine Name']))}</div>
                                <div class="med-mfg">{mfg_line}</div>
                                <div class="med-grid">
                                    <div>
                                        <div class="field-label">Komposisi</div>
                                        <div class="field-value">{html.escape(str(med_info['Composition']))}</div>
                                    </div>
                                    <div>
                                        <div class="field-label">Kegunaan</div>
                                        <div class="field-value">{html.escape(str(med_info['Uses']))}</div>
                                    </div>
                                </div>
                                <div>
                                    <div class="field-label">Efek Samping</div>
                                    <div class="field-value">{html.escape(str(med_info['Side_effects']))}</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    elif qr_info:
                        st.markdown(
                            f"""
                            <div class="med-dossier">
                                <div class="med-title">{html.escape(str(qr_info['name']))}</div>
                                <div class="med-mfg">Data Terbaca dari QR Code</div>
                                <div class="med-grid">
                                    <div>
                                        <div class="field-label">Kemasan</div>
                                        <div class="field-value">{html.escape(str(qr_info['packaging'] or '-'))}</div>
                                    </div>
                                    <div>
                                        <div class="field-label">Harga Tercatat</div>
                                        <div class="field-value">{html.escape(str(qr_info['price'] or '-'))}</div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.warning(
                            f"Nomor barcode `{raw_code}` tidak terdaftar di database obat."
                        )
                else:
                    st.caption(
                        "Angka barcode tidak terbaca otomatis. Anda dapat mengetik 13 digitnya secara manual di panel kiri."
                    )

                render_bpom_cek_klik(raw_code)
                st.divider()
                st.subheader("Analisis Llama")
                llama_context = med_info or (
                    {
                        "Medicine Name": qr_info["name"],
                        "Composition": "Tercantum di QR Code: " + qr_info["raw"].replace("\n", " | "),
                        "Uses": "-",
                        "Side_effects": "-",
                        "Manufacturer": f"Kemasan: {qr_info['packaging'] or '-'}",
                    }
                    if qr_info
                    else None
                )
                prompt = build_llama_prompt(pred_label, confidence, raw_code, checksum_ok, llama_context)

                if st.button("Minta Penjelasan Llama", type="primary", width="stretch"):
                    now = time.time()
                    if st.session_state.llama_calls >= LLAMA_MAX_PER_SESSION:
                        st.warning("Batas permintaan Llama per sesi tercapai. Muat ulang halaman untuk sesi baru.")
                    elif now - st.session_state.last_llama_ts < LLAMA_COOLDOWN_SECONDS:
                        st.warning(f"Tunggu {LLAMA_COOLDOWN_SECONDS} detik sebelum meminta analisis lagi.")
                    elif not allow_global_request("llama_ts", GLOBAL_LLAMA_MAX_PER_MIN):
                        st.warning("Batas permintaan AI global per menit tercapai. Tunggu sebentar lalu coba lagi.")
                    else:
                        with st.spinner("Menghubungi Llama..."):
                            try:
                                if llama_backend == "Ollama (Lokal)":
                                    reply = ask_llama_ollama(prompt, llama_model, ollama_url)
                                else:
                                    if not groq_key:
                                        st.warning("Kunci API Groq belum tersedia.")
                                        st.stop()
                                    reply = ask_llama_groq(prompt, llama_model, groq_key)
                                st.session_state.llama_calls += 1
                                st.session_state.last_llama_ts = time.time()
                                st.markdown(
                                    f"""
                                    <div class="llama-card">
                                        <div class="llama-card-head">Ringkasan Klinis Llama ({html.escape(llama_model)})</div>
                                        <div>{html.escape(reply).replace(chr(10), "<br>")}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            except Exception:
                                st.warning(
                                    f"Tidak dapat terhubung ke {llama_backend}. "
                                    "Silakan coba beberapa saat lagi."
                                )

    with tab_catalog:
        st.markdown(
            '<div class="section-eyebrow">Referensi Resmi</div>'
            '<div class="section-heading">Katalog Database Obat Terdaftar</div>',
            unsafe_allow_html=True,
        )
        q = st.text_input(
            "Cari nama obat, produsen, komposisi, nomor EAN-13, atau NIE",
            placeholder="Contoh: Paracetamol, DKL2600100000A1, 899000...",
        )
        if q.strip():
            mask = (
                df["Medicine Name"].astype(str).str.contains(q, case=False, na=False)
                | df["Manufacturer"].astype(str).str.contains(q, case=False, na=False)
                | df["Composition"].astype(str).str.contains(q, case=False, na=False)
                | df["Barcode"].astype(str).str.contains(q, case=False, na=False)
                | (
                    df["Registration_Number"].astype(str).str.contains(q, case=False, na=False)
                    if "Registration_Number" in df.columns
                    else False
                )
            )
            filtered = df[mask]
        else:
            filtered = df
        st.caption(f"Menampilkan {min(len(filtered), 50)} dari {len(filtered):,} obat yang cocok.")
        cols_to_show = [
            c
            for c in ["Barcode", "Registration_Number", "Medicine Name", "Manufacturer", "Composition", "Uses"]
            if c in filtered.columns
        ]
        st.dataframe(filtered[cols_to_show].head(50), width="stretch", hide_index=True)

    with tab_history:
        st.markdown(
            '<div class="section-eyebrow">Log Sesi</div>'
            '<div class="section-heading">Riwayat Pemeriksaan Sesi Ini</div>',
            unsafe_allow_html=True,
        )
        if st.session_state.scan_history:
            hist_df = pd.DataFrame(st.session_state.scan_history).drop(columns=["Sumber"])
            total_scans = len(hist_df)
            asli_cnt = int((hist_df["Status"] == "ASLI").sum())
            palsu_cnt = total_scans - asli_cnt
            h1, h2, h3 = st.columns(3)
            h1.metric("Total Pemeriksaan", total_scans)
            h2.metric("Terverifikasi Asli", asli_cnt)
            h3.metric("Palsu / Mencurigakan", palsu_cnt)
            st.dataframe(hist_df, width="stretch", hide_index=True)
            b1, b2 = st.columns([1, 1])
            with b1:
                csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Unduh Riwayat (.csv)",
                    data=csv_bytes,
                    file_name="riwayat_pemeriksaan_obat.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with b2:
                if st.button("Bersihkan Riwayat", width="stretch"):
                    st.session_state.scan_history = []
                    st.rerun()
        else:
            st.info("Belum ada pemeriksaan pada sesi ini.")

    with tab_perf:
        st.markdown(
            '<div class="section-eyebrow">Diagnostik Arsitektur</div>'
            '<div class="section-heading">Evaluasi Model MobileNetV2 (3-View TTA + Grad-CAM)</div>',
            unsafe_allow_html=True,
        )
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            ts_ready = (BASE_DIR / "models" / "mobilenetv2_barcode.pt").exists()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Akurasi Uji", f"{metrics['test_accuracy']:.2%}")
            c2.metric("Loss Uji", f"{metrics['test_loss']:.4f}")
            c3.metric("Kalibrasi (T)", f"{float(metrics.get('temperature', temperature)):.2f}")
            c4.metric("Ekspor TorchScript", "Siap (.pt)" if ts_ready else "PyTorch (.pth)")

        img_col1, img_col2 = st.columns(2)
        if CM_PATH.exists():
            img_col1.image(str(CM_PATH), caption="Matriks Kebingungan (Data Uji)", width="stretch")
        if HIST_PATH.exists():
            img_col2.image(str(HIST_PATH), caption="Kurva Pelatihan & Validasi", width="stretch")

    st.markdown(
        """
        <div class="app-footer">
            <div>MedScan AI &bull; MobileNetV2 (TTA + Grad-CAM) &amp; Llama</div>
            <div>Verifikasi resmi tetap mengacu pada nomor izin edar BPOM.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
