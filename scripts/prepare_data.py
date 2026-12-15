"""Prepare medicine barcode database and generate combined 1D Barcode + 2D QR dataset (224x224)."""

import csv
import os
import random
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from barcode import EAN13
from barcode.writer import ImageWriter
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = BASE_DIR / "dataset"
QR_RAW_DIR = DATA_DIR / "qr_raw" / "pharmacy_product_qr_codes"

RAW_CSV = DATA_DIR / "Medicine_Details.csv"
DB_CSV = DATA_DIR / "Medicine_Details_with_Barcode.csv"

IMAGE_SIZE = 224
EAN_PER_CLASS = 600
QR_PER_CLASS = 600
SPLITS_EAN = {"train": 420, "val": 90, "test": 90}
SPLITS_QR = {"train": 420, "val": 90, "test": 90}
RANDOM_SEED = 42


def compute_ean13_check_digit(twelve_digits: str) -> str:
    """Compute the 13th EAN-13 check digit from the first 12 digits."""
    digits = [int(d) for d in twelve_digits]
    odd_sum = sum(digits[0::2])
    even_sum = sum(digits[1::2])
    total = odd_sum + 3 * even_sum
    return str((10 - (total % 10)) % 10)


def make_ean13_from_index(idx: int) -> str:
    """Create a deterministic 13-digit EAN-13 code with Indonesian prefix 899."""
    body = f"899{idx + 100000:09d}"[:12]
    return body + compute_ean13_check_digit(body)


def make_bpom_nie_from_index(idx: int) -> str:
    """Create a deterministic 15-character BPOM-style Registration Number (NIE)."""
    prefixes = ("DKL", "DBL", "GKL")
    prefix = prefixes[idx % len(prefixes)]
    return f"{prefix}26001{idx:05d}A1"


def build_medicine_database() -> pd.DataFrame:
    """Load Medicine_Details.csv, attach unique EAN-13 barcodes and NIE, and save."""
    df = pd.read_csv(RAW_CSV)
    df = df.dropna(subset=["Medicine Name"]).reset_index(drop=True)
    df["Barcode"] = [make_ean13_from_index(i) for i in range(len(df))]
    df["Registration_Number"] = [make_bpom_nie_from_index(i) for i in range(len(df))]
    df.to_csv(DB_CSV, index=False)
    print(f"[DB] Saved {len(df)} medicines with barcodes and NIE to {DB_CSV}")
    return df


def render_ean13_image(code12_or_13: str) -> Image.Image:
    """Render a crisp EAN-13 barcode onto a 224x224 white canvas."""
    buf = BytesIO()
    ean = EAN13(code12_or_13[:12], writer=ImageWriter())
    ean.write(
        buf,
        options={
            "module_width": 0.35,
            "module_height": 12.0,
            "quiet_zone": 4.0,
            "font_size": 9,
            "text_distance": 3.5,
            "write_text": True,
        },
    )
    buf.seek(0)
    barcode_img = Image.open(buf).convert("RGB")

    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))
    target_w = int(IMAGE_SIZE * 0.86)
    ratio = target_w / barcode_img.width
    target_h = min(int(barcode_img.height * ratio), int(IMAGE_SIZE * 0.72))
    resized = barcode_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    x_off = (IMAGE_SIZE - target_w) // 2
    y_off = (IMAGE_SIZE - target_h) // 2
    canvas.paste(resized, (x_off, y_off))
    return canvas


def load_qr_image(qr_path: Path, tight_fit: bool = False) -> Image.Image:
    """Load a QR image onto a crisp 224x224 white canvas (tight or standard quiet zone)."""
    qr = Image.open(qr_path).convert("RGB")
    if tight_fit:
        return qr.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))
    target = int(IMAGE_SIZE * 0.86)
    resized = qr.resize((target, target), Image.Resampling.NEAREST)
    offset = (IMAGE_SIZE - target) // 2
    canvas.paste(resized, (offset, offset))
    return canvas


def augment_authentic(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Mix clean digital codes (40%) and realistic phone-camera variations (60%)."""
    if rng.random() < 0.40:
        scale = rng.uniform(0.76, 1.0)
        if scale >= 0.96:
            return img.copy()
        new_size = int(IMAGE_SIZE * scale)
        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))
        resample = rng.choice([Image.Resampling.NEAREST, Image.Resampling.LANCZOS])
        resized = img.resize((new_size, new_size), resample)
        off = (IMAGE_SIZE - new_size) // 2
        canvas.paste(resized, (off, off))
        return canvas

    # Realistic phone-camera representation
    scale = rng.uniform(0.65, 0.92)
    new_size = int(IMAGE_SIZE * scale)
    bg_val = rng.randint(232, 255)
    bg_color = (bg_val, max(224, bg_val - rng.randint(0, 5)), max(224, bg_val - rng.randint(0, 7)))
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), bg_color)
    resized = img.resize((new_size, new_size), Image.Resampling.BILINEAR)
    max_off = IMAGE_SIZE - new_size
    x_off = rng.randint(0, max_off)
    y_off = rng.randint(0, max_off)
    canvas.paste(resized, (x_off, y_off))

    angle = rng.uniform(-8.0, 8.0)
    out = canvas.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=bg_color)

    if rng.random() < 0.40:
        shear_x = rng.uniform(-0.06, 0.06)
        shear_y = rng.uniform(-0.06, 0.06)
        out = out.transform(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Transform.AFFINE,
            (1.0, shear_x, -shear_x * IMAGE_SIZE * 0.5, shear_y, 1.0, -shear_y * IMAGE_SIZE * 0.5),
            resample=Image.Resampling.BICUBIC,
            fillcolor=bg_color,
        )

    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.84, 1.10))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.12))

    arr = np.array(out, dtype=np.float32)
    if rng.random() < 0.45:
        gx = np.linspace(-1.0, 1.0, IMAGE_SIZE, dtype=np.float32)[None, :]
        gy = np.linspace(-1.0, 1.0, IMAGE_SIZE, dtype=np.float32)[:, None]
        ang = rng.uniform(0.0, 2.0 * np.pi)
        ramp = (np.cos(ang) * gx + np.sin(ang) * gy) * rng.uniform(10.0, 18.0)
        arr = arr + ramp[..., None]

    noise = np_rng.normal(0, 3.5, size=arr.shape)
    out = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    return out


def apply_counterfeit_defect(
    img: Image.Image, defect_type: str, rng: random.Random, np_rng: np.random.Generator
) -> Image.Image:
    """Simulate true counterfeiting/tampering defects rather than normal camera lighting."""
    out = img.copy()

    if defect_type == "blur_low_dpi":
        low_res = out.resize((52, 52), Image.Resampling.BILINEAR)
        out = low_res.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 3.0)))

    elif defect_type == "broken_lines":
        draw = ImageDraw.Draw(out)
        for _ in range(rng.randint(6, 12)):
            y = rng.randint(35, 185)
            x1 = rng.randint(15, 95)
            x2 = rng.randint(x1 + 40, 210)
            width = rng.randint(3, 6)
            color = rng.choice([(255, 255, 255), (210, 210, 210)])
            draw.line([(x1, y), (x2, y + rng.randint(-10, 10))], fill=color, width=width)

    elif defect_type == "ink_noise":
        arr = np.array(out, dtype=np.int16)
        speckle = np_rng.normal(0, 48, size=arr.shape)
        arr = np.clip(arr + speckle, 0, 255).astype(np.uint8)
        salt_mask = np_rng.random(arr.shape[:2]) < 0.065
        arr[salt_mask] = rng.choice([0, 255])
        out = Image.fromarray(arr)

    elif defect_type == "distorted_aspect":
        squashed = out.resize((IMAGE_SIZE, rng.randint(85, 120)), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))
        y_off = (IMAGE_SIZE - squashed.height) // 2
        canvas.paste(squashed, (0, y_off))
        out = canvas.rotate(rng.uniform(-14, 14), fillcolor=(255, 255, 255))

    elif defect_type == "faded_tampered":
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.22, 0.38))
        draw = ImageDraw.Draw(out)
        rx1 = rng.randint(35, 110)
        ry1 = rng.randint(45, 120)
        draw.rectangle([rx1, ry1, rx1 + rng.randint(45, 75), ry1 + rng.randint(28, 45)], fill=(240, 240, 240))

    return out


def generate_dataset(df: pd.DataFrame) -> None:
    """Generate 2,000 combined (1,000 EAN-13 + 1,000 QR) train/val/test images."""
    rng = random.Random(RANDOM_SEED)
    np_rng = np.random.default_rng(RANDOM_SEED)

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in SPLITS_EAN:
        for label in ("asli", "palsu"):
            (DATASET_DIR / split / label).mkdir(parents=True, exist_ok=True)

    defect_types = [
        "blur_low_dpi",
        "broken_lines",
        "ink_noise",
        "distorted_aspect",
        "faded_tampered",
    ]

    sampled_indices = rng.sample(range(len(df)), EAN_PER_CLASS * 2)
    asli_indices = sampled_indices[:EAN_PER_CLASS]
    palsu_indices = sampled_indices[EAN_PER_CLASS:]

    qr_files = sorted(QR_RAW_DIR.glob("*.png"))
    if len(qr_files) < QR_PER_CLASS * 2:
        raise RuntimeError(f"Expected at least {QR_PER_CLASS * 2} QR files in {QR_RAW_DIR}, found {len(qr_files)}")
    sampled_qr = rng.sample(qr_files, QR_PER_CLASS * 2)
    qr_asli_files = sampled_qr[:QR_PER_CLASS]
    qr_palsu_files = sampled_qr[QR_PER_CLASS:]

    records = []
    asli_pos = 0
    palsu_pos = 0
    qr_asli_pos = 0
    qr_palsu_pos = 0

    for split in SPLITS_EAN:
        for i in range(SPLITS_EAN[split]):
            row = df.iloc[asli_indices[asli_pos]]
            asli_pos += 1
            code = str(row["Barcode"])
            img = augment_authentic(render_ean13_image(code), rng, np_rng)
            rel_path = f"{split}/asli/asli_{split}_{i:03d}_{code}.png"
            img.save(DATASET_DIR / rel_path)
            records.append(
                {
                    "filepath": rel_path,
                    "split": split,
                    "label": "asli",
                    "code_type": "ean13",
                    "barcode": code,
                    "medicine_name": row["Medicine Name"],
                    "defect_type": "none",
                }
            )

        for i in range(SPLITS_EAN[split]):
            row = df.iloc[palsu_indices[palsu_pos]]
            palsu_pos += 1
            if i % 2 == 0:
                fake_body = f"999{rng.randint(100000000, 999999999)}"[:12]
                code = fake_body + compute_ean13_check_digit(fake_body)
                med_name = "UNREGISTERED"
            else:
                code = str(row["Barcode"])
                med_name = row["Medicine Name"]

            defect = defect_types[i % len(defect_types)]
            img = apply_counterfeit_defect(render_ean13_image(code), defect, rng, np_rng)
            rel_path = f"{split}/palsu/palsu_{split}_{i:03d}_{defect}.png"
            img.save(DATASET_DIR / rel_path)
            records.append(
                {
                    "filepath": rel_path,
                    "split": split,
                    "label": "palsu",
                    "code_type": "ean13",
                    "barcode": code,
                    "medicine_name": med_name,
                    "defect_type": defect,
                }
            )

        for i in range(SPLITS_QR[split]):
            qr_path = qr_asli_files[qr_asli_pos]
            qr_asli_pos += 1
            img = augment_authentic(load_qr_image(qr_path, tight_fit=(i % 3 == 0)), rng, np_rng)
            rel_path = f"{split}/asli/qr_asli_{split}_{i:03d}.png"
            img.save(DATASET_DIR / rel_path)
            records.append(
                {
                    "filepath": rel_path,
                    "split": split,
                    "label": "asli",
                    "code_type": "qr",
                    "barcode": qr_path.stem,
                    "medicine_name": qr_path.stem,
                    "defect_type": "none",
                }
            )

        for i in range(SPLITS_QR[split]):
            qr_path = qr_palsu_files[qr_palsu_pos]
            qr_palsu_pos += 1
            defect = defect_types[i % len(defect_types)]
            img = apply_counterfeit_defect(load_qr_image(qr_path), defect, rng, np_rng)
            rel_path = f"{split}/palsu/qr_palsu_{split}_{i:03d}_{defect}.png"
            img.save(DATASET_DIR / rel_path)
            records.append(
                {
                    "filepath": rel_path,
                    "split": split,
                    "label": "palsu",
                    "code_type": "qr",
                    "barcode": qr_path.stem,
                    "medicine_name": qr_path.stem,
                    "defect_type": defect,
                }
            )

    meta_path = DATASET_DIR / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filepath", "split", "label", "code_type", "barcode", "medicine_name", "defect_type"],
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"[Dataset] Generated {len(records)} images (EAN-13 + QR) in {DATASET_DIR}")
    print(f"[Dataset] Metadata saved to {meta_path}")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    medicine_df = build_medicine_database()
    generate_dataset(medicine_df)
