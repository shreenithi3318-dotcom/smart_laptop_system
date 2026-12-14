"""Phase 3: Train and compare regression models for laptop price prediction."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = BASE_DIR / "data" / "cleaned_laptops.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

NUMERIC_FEATURES = [
    "spec_rating",
    "ram_gb",
    "rom_gb",
    "cpu_cores",
    "display_size",
    "resolution_width",
    "resolution_height",
    "ppi",
    "warranty",
]

CATEGORICAL_FEATURES = [
    "brand",
    "Ram_type",
    "ROM_type",
    "OS",
    "cpu_brand",
    "gpu_type",
]

TARGET_COL = "price"


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer that scales numeric features and one-hot encodes categories."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Compute MAE, MSE, RMSE, and R2 score."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2_Score": round(r2, 4),
    }


def plot_actual_vs_predicted(y_test: pd.Series, predictions: dict, output_path: Path) -> None:
    """Plot Actual vs Predicted prices for all three models side by side."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    min_val = min(y_test.min(), min(pred.min() for pred in predictions.values()))
    max_val = max(y_test.max(), max(pred.max() for pred in predictions.values()))

    colors = ["#2563eb", "#d97706", "#059669"]
    for ax, (name, y_pred), color in zip(axes, predictions.items(), colors):
        ax.scatter(y_test, y_pred, alpha=0.55, color=color, edgecolors="white", linewidth=0.5)
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Perfect Prediction")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Actual Price")
        ax.legend(loc="upper left")

    axes[0].set_ylabel("Predicted Price")
    fig.suptitle("Actual vs Predicted Laptop Prices (Test Set)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot RMSE and R2 Score comparison across the three models."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = results_df["Model"]
    colors = ["#2563eb", "#d97706", "#059669"]

    # R2 Score (higher is better)
    bars1 = axes[0].bar(models, results_df["R2_Score"], color=colors)
    axes[0].set_title("R² Score Comparison (Higher is Better)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(0, 1.05)
    for bar in bars1:
        val = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", fontsize=10)

    # RMSE (lower is better)
    bars2 = axes[1].bar(models, results_df["RMSE"], color=colors)
    axes[1].set_title("RMSE Comparison (Lower is Better)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("RMSE (Price Error)")
    for bar in bars2:
        val = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 500, f"{val:,.0f}", ha="center", fontsize=10)

    for ax in axes:
        ax.tick_params(axis="x", rotation=12)

    fig.suptitle("Regression Model Performance Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(CLEANED_DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    # 80:20 train-test split before any preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": (
            LinearRegression(),
            "linear_regression.joblib",
        ),
        "Decision Tree Regressor": (
            DecisionTreeRegressor(random_state=42),
            "decision_tree.joblib",
        ),
        "Random Forest Regressor": (
            RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "random_forest.joblib",
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    predictions = {}

    for model_name, (estimator, filename) in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = evaluate_predictions(y_test, y_pred)
        results.append({"Model": model_name, **metrics})
        predictions[model_name] = y_pred

        joblib.dump(pipeline, MODELS_DIR / filename)

    results_df = pd.DataFrame(results).sort_values(by="R2_Score", ascending=False).reset_index(drop=True)
    results_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    plot_actual_vs_predicted(y_test, predictions, OUTPUTS_DIR / "actual_vs_predicted.png")
    plot_model_comparison(results_df, OUTPUTS_DIR / "model_performance_comparison.png")

    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print("\n=== MODEL COMPARISON TABLE (TEST SET) ===")
    print(results_df.to_string(index=False))
    best_model = results_df.iloc[0]["Model"]
    print(f"\nRecommended Best Model: {best_model}")


if __name__ == "__main__":
    main()
