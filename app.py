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
import requests
import streamlit as st
import torch
import torch.nn as nn
import zxingcpp
from PIL import Image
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
    """Apply restrained, clinical-grade dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1140px;
        }
        .app-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
            padding-bottom: 1rem;
            margin-bottom: 1.4rem;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .app-title {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F1F5F9;
            margin: 0;
        }
        .app-subtitle {
            font-size: 0.92rem;
            color: #94A3B8;
            margin-top: 0.25rem;
        }
        .header-stats {
            display: flex;
            gap: 1.25rem;
            font-size: 0.85rem;
            color: #94A3B8;
        }
        .header-stats strong {
            color: #2DD4BF;
            font-weight: 600;
        }
        .result-banner-ok {
            background: rgba(13, 148, 136, 0.14);
            border: 1px solid rgba(45, 212, 191, 0.35);
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.9rem;
        }
        .result-banner-bad {
            background: rgba(220, 38, 38, 0.12);
            border: 1px solid rgba(248, 113, 113, 0.35);
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.9rem;
        }
        .result-heading {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .result-sub {
            font-size: 0.88rem;
            color: #CBD5E1;
        }
        .med-card {
            background: #131C26;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin-top: 0.75rem;
        }
        .med-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .med-mfg {
            font-size: 0.85rem;
            color: #2DD4BF;
            margin-bottom: 0.85rem;
        }
        .med-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.85rem 1.25rem;
            margin-bottom: 0.8rem;
        }
        @media (max-width: 640px) {
            .med-grid {
                grid-template-columns: 1fr;
            }
        }
        .field-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.15rem;
        }
        .field-value {
            font-size: 0.9rem;
            color: #E2E8F0;
            line-height: 1.45;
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
    """Load the medicine reference CSV with EAN-13 barcodes."""
    return pd.read_csv(DB_CSV, dtype={"Barcode": str})


@st.cache_resource
def load_qr_registry() -> dict[str, str]:
    """Load valid pharmacy QR product IDs mapped to lowercase names."""
    if not QR_REGISTRY_JSON.exists():
        return {}
    return json.loads(QR_REGISTRY_JSON.read_text(encoding="utf-8"))


@st.cache_resource
def load_cnn_model():
    """Load the trained MobileNetV2 checkpoint."""
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_features, len(class_to_idx)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, idx_to_class


def predict_barcode_image(image: Image.Image, model, idx_to_class: dict) -> tuple[str, float, dict]:
    """Run MobileNetV2 inference on a PIL image."""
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
    pred_label = idx_to_class[pred_idx]
    confidence = float(probs[pred_idx])
    prob_map = {idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
    return pred_label, confidence, prob_map


def decode_barcode_from_image(image: Image.Image) -> str:
    """Automatically decode barcode digits from an image using zxing-cpp."""
    results = zxingcpp.read_barcodes(image.convert("RGB"))
    for res in results:
        if res.text:
            return res.text.strip()
    return ""


def is_valid_ean13(code: str) -> bool:
    """Verify 13-digit EAN-13 checksum."""
    code = code.strip()
    if len(code) != 13 or not code.isdigit():
        return False
    digits = [int(d) for d in code]
    checksum = (10 - ((sum(digits[0:12:2]) + 3 * sum(digits[1:12:2])) % 10)) % 10
    return checksum == digits[12]


def lookup_medicine(df: pd.DataFrame, barcode_str: str) -> dict | None:
    """Look up a barcode in the medicine reference database."""
    barcode_str = barcode_str.strip()
    if not barcode_str:
        return None
    matches = df[df["Barcode"] == barcode_str]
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

    with st.popover("Pengaturan Llama"):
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
        page_title="Deteksi Barcode Obat",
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
    model, idx_to_class = load_cnn_model()

    test_acc_text = "-"
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        test_acc_text = f"{metrics['test_accuracy']:.2%}"

    head_left, head_right = st.columns([3, 1], vertical_alignment="bottom")
    with head_left:
        st.markdown(
            f"""
            <div class="app-header" style="margin-bottom: 0; border-bottom: none; padding-bottom: 0.4rem;">
                <div>
                    <h1 class="app-title">Deteksi Keaslian Barcode Obat</h1>
                    <div class="app-subtitle">
                        Verifikasi visual barcode dengan MobileNetV2, validasi EAN-13, dan analisis Llama.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with head_right:
        st.markdown(
            f"""
            <div class="header-stats" style="justify-content: flex-end; margin-bottom: 0.45rem;">
                <div>Akurasi: <strong>{test_acc_text}</strong></div>
                <div>Obat: <strong>{len(df):,}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        llama_backend, llama_model, groq_key, ollama_url = render_llama_menu()

    st.markdown("<hr style='margin: 0.6rem 0 1.2rem 0; border-color: rgba(148,163,184,0.2);'>", unsafe_allow_html=True)

    if "scan_history" not in st.session_state:
        st.session_state.scan_history = []
    if "llama_calls" not in st.session_state:
        st.session_state.llama_calls = 0
    if "last_llama_ts" not in st.session_state:
        st.session_state.last_llama_ts = 0.0

    tab_scan, tab_history, tab_perf = st.tabs(
        ["Pemeriksaan Barcode", "Riwayat Pemeriksaan", "Evaluasi Model"]
    )

    with tab_scan:
        col_left, col_right = st.columns([1, 1.35], gap="large")

        with col_left:
            with st.container(border=True):
                st.subheader("Input Barcode")
                input_mode = st.radio(
                    "Sumber gambar",
                    ["Unggah Gambar", "Kamera", "Pilih Sampel Uji"],
                    horizontal=True,
                )

                selected_image = None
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
                            auto_barcode = decode_barcode_from_image(selected_image)
                elif input_mode == "Kamera":
                    cam_photo = st.camera_input("Arahkan kamera ke barcode kemasan obat")
                    if cam_photo:
                        selected_image = Image.open(cam_photo)
                        input_source_id = f"cam_{cam_photo.size}"
                        auto_barcode = decode_barcode_from_image(selected_image)
                else:
                    sample_cls = st.selectbox("Kategori sampel", ["asli", "palsu"])
                    sample_files = sorted((TEST_DIR / sample_cls).glob("*.png"))
                    if sample_files:
                        chosen = st.selectbox("File sampel", sample_files, format_func=lambda p: p.name)
                        selected_image = Image.open(chosen)
                        input_source_id = f"sample_{chosen.name}"
                        auto_barcode = decode_barcode_from_image(selected_image)
                        if not auto_barcode:
                            parts = chosen.stem.split("_")
                            if len(parts) >= 4 and parts[3].isdigit():
                                auto_barcode = parts[3]

                barcode_input = st.text_input(
                    "Nomor Barcode EAN-13",
                    value=auto_barcode,
                    key=f"barcode_{input_source_id}",
                    placeholder="Terbaca otomatis atau ketik 13 digit...",
                )

                if selected_image is not None:
                    st.image(selected_image, caption="Pratinjau Gambar", use_container_width=True)

        with col_right:
            st.subheader("Hasil Pemeriksaan")
            if selected_image is None:
                st.info("Unggah gambar barcode atau pilih sampel uji di panel kiri untuk memulai.")
            elif not allow_global_request("infer_ts", GLOBAL_INFER_MAX_PER_MIN):
                st.error("Server sedang sibuk menerima banyak permintaan. Silakan tunggu 1 menit lalu coba lagi.")
            else:
                pred_label, confidence, prob_map = predict_barcode_image(selected_image, model, idx_to_class)
                raw_code = auto_barcode.strip() or barcode_input.strip()
                is_ean = raw_code.isdigit() and len(raw_code) == 13
                checksum_ok = is_valid_ean13(raw_code) if is_ean else None
                med_info = lookup_medicine(df, raw_code) if is_ean else None
                qr_info = parse_qr_payload(raw_code)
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

                if final_authentic and pred_label == "asli":
                    st.markdown(
                        f"""
                        <div class="result-banner-ok">
                            <div class="result-heading">Status Akhir: TERVERIFIKASI ASLI</div>
                            <div class="result-sub">Visual CNN: Asli ({confidence:.2%}) • Data cocok di database terdaftar.</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif pred_label == "asli" and raw_code and not is_registered:
                    st.markdown(
                        f"""
                        <div class="result-banner-bad">
                            <div class="result-heading">Status Akhir: PALSU / TIDAK TERDAFTAR</div>
                            <div class="result-sub">Cetakan visual terlihat mulus ({confidence:.2%}), tetapi produk/ID tidak terdaftar di database resmi.</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="result-banner-bad">
                            <div class="result-heading">Status Akhir: PALSU / MENCURIGAKAN</div>
                            <div class="result-sub">Keyakinan visual MobileNetV2: <b>{confidence:.2%}</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                m1, m2, m3 = st.columns(3)
                m1.metric("Probabilitas Asli", f"{prob_map.get('asli', 0.0):.2%}")
                m2.metric("Probabilitas Palsu", f"{prob_map.get('palsu', 0.0):.2%}")
                if qr_info:
                    m3.metric("Format Kode", "QR Code")
                else:
                    checksum_badge = (
                        "Belum diisi" if checksum_ok is None else ("Valid" if checksum_ok else "Tidak valid")
                    )
                    m3.metric("Checksum EAN-13", checksum_badge)
                st.progress(min(max(confidence, 0.0), 1.0))

                if raw_code:
                    if med_info:
                        st.markdown(
                            f"""
                            <div class="med-card">
                                <div class="med-title">{html.escape(str(med_info['Medicine Name']))}</div>
                                <div class="med-mfg">{html.escape(str(med_info['Manufacturer']))}</div>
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
                            <div class="med-card">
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

                if st.button("Minta Penjelasan Llama", type="primary", use_container_width=True):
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
                                with st.container(border=True):
                                    st.markdown(reply)
                            except Exception:
                                st.warning(
                                    f"Tidak dapat terhubung ke {llama_backend}. "
                                    "Silakan coba beberapa saat lagi."
                                )

    with tab_history:
        st.subheader("Riwayat Pemeriksaan Sesi Ini")
        if st.session_state.scan_history:
            hist_df = pd.DataFrame(st.session_state.scan_history).drop(columns=["Sumber"])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            if st.button("Bersihkan Riwayat"):
                st.session_state.scan_history = []
                st.rerun()
        else:
            st.info("Belum ada pemeriksaan pada sesi ini.")

    with tab_perf:
        st.subheader("Evaluasi Model MobileNetV2")
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            c1, c2 = st.columns(2)
            c1.metric("Akurasi Uji", f"{metrics['test_accuracy']:.2%}")
            c2.metric("Loss Uji", f"{metrics['test_loss']:.4f}")

        img_col1, img_col2 = st.columns(2)
        if CM_PATH.exists():
            img_col1.image(str(CM_PATH), caption="Matriks Kebingungan (Data Uji)", use_container_width=True)
        if HIST_PATH.exists():
            img_col2.image(str(HIST_PATH), caption="Kurva Pelatihan & Validasi", use_container_width=True)


if __name__ == "__main__":
    main()
