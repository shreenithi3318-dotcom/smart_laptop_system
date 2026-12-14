"""Exploratory Data Analysis (EDA) script generating Matplotlib charts."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = BASE_DIR / "data" / "cleaned_laptops.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def run_eda(data_path: Path = CLEANED_DATA_PATH, output_dir: Path = OUTPUT_DIR) -> None:
    """Generate and save key EDA charts and print summary insights."""
    df = pd.read_csv(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Price Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["price"], bins=30, color="#2563eb", edgecolor="white", alpha=0.85)
    ax.axvline(df["price"].median(), color="#dc2626", linestyle="--", linewidth=2, label=f"Median: {df['price'].median():,.0f}")
    ax.set_title("Distribution of Laptop Prices", fontsize=13, fontweight="bold")
    ax.set_xlabel("Price")
    ax.set_ylabel("Number of Laptops")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "price_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Average Price by Top 10 Brands
    top_brands = df["brand"].value_counts().head(10).index
    brand_avg = df[df["brand"].isin(top_brands)].groupby("brand")["price"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(brand_avg.index, brand_avg.values, color="#0d9488")
    ax.set_title("Average Price of Top 10 Laptop Brands", fontsize=13, fontweight="bold")
    ax.set_xlabel("Average Price")
    ax.set_ylabel("Brand")
    fig.tight_layout()
    fig.savefig(output_dir / "avg_price_by_brand.png", dpi=150)
    plt.close(fig)

    # 3. Average Price by RAM Size
    ram_avg = df.groupby("ram_gb")["price"].mean().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(ram_avg.index.astype(str) + " GB", ram_avg.values, color="#7c3aed")
    ax.set_title("Average Laptop Price by RAM Size", fontsize=13, fontweight="bold")
    ax.set_xlabel("RAM")
    ax.set_ylabel("Average Price")
    fig.tight_layout()
    fig.savefig(output_dir / "price_vs_ram.png", dpi=150)
    plt.close(fig)

    # 4. Correlation Heatmap for Numeric Features
    num_cols = ["price", "spec_rating", "ram_gb", "rom_gb", "cpu_cores", "display_size", "ppi", "warranty"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(num_cols)))
    ax.set_yticks(np.arange(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=45, ha="right")
    ax.set_yticklabels(num_cols)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation Matrix of Numeric Features", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Print key insights
    print("=== EDA SUMMARY INSIGHTS ===")
    print(f"Total laptops: {len(df)}")
    print(f"Price range: {df['price'].min():,} to {df['price'].max():,} (Median: {df['price'].median():,.0f})")
    print("GPU Type split:", df["gpu_type"].value_counts().to_dict())
    print("Avg price by GPU Type:", df.groupby("gpu_type")["price"].mean().round(0).to_dict())
    print("Top correlations with price:")
    print(corr["price"].sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    run_eda()
