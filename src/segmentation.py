"""Phase 4: Laptop Segmentation using K-Means and DBSCAN."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = BASE_DIR / "data" / "cleaned_laptops.csv"
SEGMENTED_DATA_PATH = BASE_DIR / "data" / "segmented_laptops.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

CLUSTER_FEATURES = ["price", "ram_gb", "rom_gb", "cpu_cores", "spec_rating"]


def plot_elbow_method(X_scaled: np.ndarray, output_path: Path, k_range=range(1, 9)) -> list:
    """Compute and plot K-Means inertia across k values to identify the elbow."""
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), inertias, marker="o", linewidth=2, color="#2563eb")
    ax.axvline(3, color="#dc2626", linestyle="--", linewidth=1.5, label="Selected k = 3")
    ax.set_title("Elbow Method for Optimal Number of Clusters (K-Means)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    ax.set_xticks(list(k_range))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return inertias


def plot_pca_clusters(
    X_pca: np.ndarray,
    labels: np.ndarray,
    title: str,
    output_path: Path,
    label_names: dict | None = None,
    highlight_noise: bool = False,
) -> None:
    """Plot 2D PCA projection colored by cluster labels."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6))

    unique_labels = sorted(set(labels))
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]

    color_idx = 0
    for lbl in unique_labels:
        mask = labels == lbl
        if highlight_noise and lbl == -1:
            ax.scatter(
                X_pca[mask, 0],
                X_pca[mask, 1],
                c="#dc2626",
                marker="x",
                s=55,
                alpha=0.85,
                label=f"Outliers (-1) [{mask.sum()}]",
            )
        else:
            name = label_names.get(lbl, f"Cluster {lbl}") if label_names else f"Cluster {lbl}"
            ax.scatter(
                X_pca[mask, 0],
                X_pca[mask, 1],
                c=palette[color_idx % len(palette)],
                s=40,
                alpha=0.7,
                edgecolors="white",
                linewidth=0.4,
                label=f"{name} [{mask.sum()}]",
            )
            color_idx += 1

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def assign_segment_names(df: pd.DataFrame) -> dict:
    """Name K-Means clusters in ascending order of average price."""
    cluster_means = df.groupby("kmeans_cluster")["price"].mean().sort_values()
    ordered_ids = list(cluster_means.index)
    default_names = ["Budget / Entry-Level", "Mid-Range / Everyday & Work", "Premium / High-Performance"]
    return {cid: default_names[i] for i, cid in enumerate(ordered_ids)}


def main() -> None:
    df = pd.read_csv(CLEANED_DATA_PATH)
    X_raw = df[CLUSTER_FEATURES]

    # Handle missing values (if any) and standardize features
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imputed = imputer.fit_transform(X_raw)
    X_scaled = scaler.fit_transform(X_imputed)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Elbow Method
    inertias = plot_elbow_method(X_scaled, OUTPUTS_DIR / "elbow_method.png")

    # 2. K-Means Clustering (k=3)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["kmeans_cluster"] = kmeans.fit_predict(X_scaled)
    kmeans_sil = silhouette_score(X_scaled, df["kmeans_cluster"])

    segment_map = assign_segment_names(df)
    df["customer_segment"] = df["kmeans_cluster"].map(segment_map)

    # 3. DBSCAN Clustering (eps=1.0, min_samples=5)
    dbscan = DBSCAN(eps=1.0, min_samples=5)
    df["dbscan_cluster"] = dbscan.fit_predict(X_scaled)

    non_noise_mask = df["dbscan_cluster"] != -1
    n_dbscan_clusters = len(set(df["dbscan_cluster"])) - (1 if -1 in set(df["dbscan_cluster"]) else 0)
    n_outliers = int((df["dbscan_cluster"] == -1).sum())
    dbscan_sil = (
        silhouette_score(X_scaled[non_noise_mask], df.loc[non_noise_mask, "dbscan_cluster"])
        if n_dbscan_clusters >= 2
        else np.nan
    )

    # 4. PCA for 2D Visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    plot_pca_clusters(
        X_pca,
        df["kmeans_cluster"].values,
        f"K-Means Customer Segments (k=3, PCA 2D) | Silhouette: {kmeans_sil:.3f}",
        OUTPUTS_DIR / "kmeans_clusters_pca.png",
        label_names=segment_map,
    )
    plot_pca_clusters(
        X_pca,
        df["dbscan_cluster"].values,
        f"DBSCAN Clusters & Outliers (eps=1.0, PCA 2D) | Outliers: {n_outliers}",
        OUTPUTS_DIR / "dbscan_clusters_pca.png",
        highlight_noise=True,
    )

    # 5. Save segmented dataset, comparison summary, and K-Means bundle
    df.to_csv(SEGMENTED_DATA_PATH, index=False)

    comparison_df = pd.DataFrame(
        [
            {
                "Algorithm": "K-Means (k=3)",
                "Clusters_Found": 3,
                "Outliers_Detected": 0,
                "Silhouette_Score": round(kmeans_sil, 4),
            },
            {
                "Algorithm": "DBSCAN (eps=1.0, min_samples=5)",
                "Clusters_Found": n_dbscan_clusters,
                "Outliers_Detected": n_outliers,
                "Silhouette_Score": round(dbscan_sil, 4) if not np.isnan(dbscan_sil) else None,
            },
        ]
    )
    comparison_df.to_csv(OUTPUTS_DIR / "segmentation_comparison.csv", index=False)

    joblib.dump(
        {
            "features": CLUSTER_FEATURES,
            "imputer": imputer,
            "scaler": scaler,
            "kmeans": kmeans,
            "pca": pca,
            "segment_map": segment_map,
        },
        MODELS_DIR / "kmeans_segmentation.joblib",
    )

    # Print detailed results
    print("PCA Explained Variance Ratio (2 components):", np.round(pca.explained_variance_ratio_, 4))
    print("Total PCA Variance Captured:", round(float(pca.explained_variance_ratio_.sum()), 4))
    print("\n=== K-MEANS CLUSTER SUMMARY ===")
    summary = (
        df.groupby(["kmeans_cluster", "customer_segment"])[CLUSTER_FEATURES]
        .agg(["count", "mean"])
    )
    # Cleaner compact summary table
    compact_summary = df.groupby("customer_segment")[CLUSTER_FEATURES].mean().round(1)
    compact_summary.insert(0, "count", df.groupby("customer_segment").size())
    print(compact_summary.sort_values("price").to_string())

    print("\n=== K-MEANS vs DBSCAN COMPARISON ===")
    print(comparison_df.to_string(index=False))

    print("\n=== SAMPLE DBSCAN OUTLIERS (-1) ===")
    outliers = df[df["dbscan_cluster"] == -1][["brand", "name", "price", "ram_gb", "rom_gb", "cpu_cores", "spec_rating"]]
    print(outliers.sort_values("price", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
