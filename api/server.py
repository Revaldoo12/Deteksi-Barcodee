"""FastAPI backend for mobile app: MobileNetV2 classification + EAN-13 lookup + Groq Llama."""

import os
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import torch
import torch.nn as nn
import zxingcpp
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
DB_CSV = BASE_DIR / "data" / "Medicine_Details_with_Barcode.csv"
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_barcode.pth"
IMAGE_SIZE = 224

app = FastAPI(title="Deteksi Barcode Obat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_df_cache: pd.DataFrame | None = None
_model_cache = None
_idx_to_class_cache: dict | None = None


def get_database() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(DB_CSV, dtype={"Barcode": str})
    return _df_cache


def get_model():
    global _model_cache, _idx_to_class_cache
    if _model_cache is None:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        class_to_idx = ckpt["class_to_idx"]
        _idx_to_class_cache = {v: k for k, v in class_to_idx.items()}
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_features, len(class_to_idx)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _model_cache = model
    return _model_cache, _idx_to_class_cache


def predict_image(image: Image.Image) -> tuple[str, float, dict]:
    model, idx_to_class = get_model()
    tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensor = tf(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    pred_idx = int(probs.argmax())
    return (
        idx_to_class[pred_idx],
        float(probs[pred_idx]),
        {idx_to_class[i]: float(probs[i]) for i in range(len(probs))},
    )


def decode_barcode(image: Image.Image) -> str:
    results = zxingcpp.read_barcodes(image.convert("RGB"))
    for res in results:
        if res.text:
            return res.text.strip()
    return ""


def is_valid_ean13(code: str) -> bool:
    code = code.strip()
    if len(code) != 13 or not code.isdigit():
        return False
    digits = [int(d) for d in code]
    checksum = (10 - ((sum(digits[0:12:2]) + 3 * sum(digits[1:12:2])) % 10)) % 10
    return checksum == digits[12]


def call_groq_llama(prompt: str, api_key: str) -> str:
    if not api_key:
        return ""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    models_resp = requests.get("https://api.groq.com/openai/v1/models", headers=headers, timeout=15)
    candidates = ["llama-3.3-70b-versatile"]
    if models_resp.ok:
        excluded = ("guard", "whisper", "tts", "playai", "safeguard", "orpheus", "canopylabs", "allam")
        llama_models = [
            m["id"]
            for m in models_resp.json().get("data", [])
            if m.get("active", True)
            and "llama" in m.get("id", "").lower()
            and not any(bad in m.get("id", "").lower() for bad in excluded)
        ]
        if llama_models:
            candidates = llama_models

    for model_id in candidates:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=45,
        )
        if resp.ok:
            return resp.json()["choices"][0]["message"]["content"].strip()
    return ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    barcode_override: str = Form(default=""),
    include_llama: bool = Form(default=False),
    groq_api_key: str = Form(default=""),
):
    raw = await file.read()
    try:
        image = Image.open(BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gambar tidak valid: {exc}")

    label, confidence, prob_map = predict_image(image)
    decoded_code = barcode_override.strip() or decode_barcode(image)
    checksum_ok = is_valid_ean13(decoded_code) if decoded_code else None

    med_info = None
    if decoded_code:
        df = get_database()
        matches = df[df["Barcode"] == decoded_code]
        if not matches.empty:
            row = matches.iloc[0]
            med_info = {
                "name": str(row.get("Medicine Name", "")),
                "manufacturer": str(row.get("Manufacturer", "")),
                "composition": str(row.get("Composition", "")),
                "uses": str(row.get("Uses", "")),
                "side_effects": str(row.get("Side_effects", "")),
            }

    llama_analysis = ""
    if include_llama:
        key = groq_api_key.strip() or os.getenv("GROQ_API_KEY", "")
        med_text = (
            f"Nama: {med_info['name']}, Produsen: {med_info['manufacturer']}, "
            f"Komposisi: {med_info['composition']}, Kegunaan: {med_info['uses']}, "
            f"Efek Samping: {med_info['side_effects']}"
            if med_info
            else "Tidak terdaftar di database."
        )
        prompt = (
            "Kamu adalah asisten AI verifikasi keamanan obat. Jawab singkat dalam Bahasa Indonesia.\n"
            f"- Status Visual CNN: {label.upper()} ({confidence:.1%})\n"
            f"- Barcode: {decoded_code or 'Tidak terbaca'}\n"
            f"- Checksum EAN-13: {'Valid' if checksum_ok else ('Tidak valid' if checksum_ok is False else 'Kosong')}\n"
            f"- Info Obat: {med_text}\n"
            "Berikan kesimpulan keaslian, terjemahan singkat kegunaan & efek samping, serta saran aman."
        )
        llama_analysis = call_groq_llama(prompt, key)

    return {
        "status": label,
        "confidence": confidence,
        "probabilities": prob_map,
        "barcode": decoded_code,
        "checksum_valid": checksum_ok,
        "medicine": med_info,
        "llama_analysis": llama_analysis,
    }
