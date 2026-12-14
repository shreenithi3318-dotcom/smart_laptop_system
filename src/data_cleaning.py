"""Data cleaning script for the Smart Laptop Price Prediction and Customer Segmentation System."""

from pathlib import Path
import re
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR.parent / "data.csv"
CLEANED_DATA_PATH = BASE_DIR / "data" / "cleaned_laptops.csv"


def parse_storage_gb(value: str) -> int:
    """Convert RAM/ROM strings like '8GB' or '1TB' into integer gigabytes."""
    text = str(value).strip().upper()
    match = re.search(r"(\d+)\s*(TB|GB)", text)
    if not match:
        return np.nan
    amount = int(match.group(1))
    unit = match.group(2)
    return amount * 1024 if unit == "TB" else amount


def parse_cpu_cores(value: str) -> float:
    """Extract numeric core count from CPU descriptions."""
    text = str(value).strip()
    word_map = {
        "Dual Core": 2,
        "Quad Core": 4,
        "Hexa Core": 6,
        "Octa Core": 8,
    }
    for prefix, cores in word_map.items():
        if text.startswith(prefix):
            return float(cores)

    match = re.search(r"(\d+)\s*Cores?", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return np.nan


def extract_cpu_brand(value: str) -> str:
    """Group processor strings into main CPU brands."""
    text = str(value).lower()
    if "intel" in text:
        return "Intel"
    if "amd" in text or "ryzen" in text or "athlon" in text:
        return "AMD"
    if "apple" in text or "m1" in text or "m2" in text or "m3" in text:
        return "Apple"
    return "Other"


def classify_gpu_type(value: str) -> str:
    """Classify GPU as Dedicated or Integrated."""
    text = str(value).lower()
    dedicated_markers = ["nvidia", "geforce", "rtx", "gtx", "quadro", "radeon rx", "radeon pro", "arc a"]
    if any(marker in text for marker in dedicated_markers) or re.search(r"\b\d+gb\b", text):
        return "Dedicated"
    return "Integrated"


def clean_dataset(raw_path: Path = RAW_DATA_PATH, output_path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load raw laptop data, clean columns, engineer basic features, and save."""
    df = pd.read_csv(raw_path)

    # Drop exported CSV index columns if present
    index_cols = [col for col in ["Unnamed: 0.1", "Unnamed: 0"] if col in df.columns]
    if index_cols:
        df = df.drop(columns=index_cols)

    # Convert RAM and ROM text values into numeric GB columns
    df["ram_gb"] = df["Ram"].apply(parse_storage_gb)
    df["rom_gb"] = df["ROM"].apply(parse_storage_gb)

    # Normalize inconsistent casing/spacing in categorical columns
    df["Ram_type"] = df["Ram_type"].astype(str).str.strip().str.upper()
    df["OS"] = df["OS"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df["brand"] = df["brand"].astype(str).str.strip()
    df["ROM_type"] = df["ROM_type"].astype(str).str.strip()

    # Engineer clean, model-friendly features
    df["cpu_brand"] = df["processor"].apply(extract_cpu_brand)
    df["cpu_cores"] = df["CPU"].apply(parse_cpu_cores)
    df["cpu_cores"] = df["cpu_cores"].fillna(df["cpu_cores"].median()).astype(int)
    df["gpu_type"] = df["GPU"].apply(classify_gpu_type)

    # Pixels Per Inch (PPI) combines screen resolution and physical size
    df["ppi"] = (
        np.sqrt(df["resolution_width"] ** 2 + df["resolution_height"] ** 2) / df["display_size"]
    ).round(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    cleaned_df = clean_dataset()
    print(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")
    print(f"Shape: {cleaned_df.shape}")
    print("Missing values after cleaning:", int(cleaned_df.isnull().sum().sum()))
    print("\nNew engineered columns preview:")
    print(
        cleaned_df[["brand", "price", "ram_gb", "rom_gb", "cpu_brand", "cpu_cores", "gpu_type", "ppi"]]
        .head(5)
        .to_string(index=False)
    )
