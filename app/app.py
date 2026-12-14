"""Phase 5: Streamlit Web Application for Smart Laptop Price Prediction and Customer Segmentation."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

SEGMENTED_DATA_PATH = DATA_DIR / "segmented_laptops.csv"
PRICE_MODEL_PATH = MODELS_DIR / "linear_regression.joblib"
SEGMENT_MODEL_PATH = MODELS_DIR / "kmeans_segmentation.joblib"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
SEGMENT_COMPARISON_PATH = OUTPUTS_DIR / "segmentation_comparison.csv"


st.set_page_config(
    page_title="Smart Laptop Price & Segmentation System",
    page_icon="💻",
    layout="wide",
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(SEGMENTED_DATA_PATH)


@st.cache_resource
def load_price_model():
    return joblib.load(PRICE_MODEL_PATH)


@st.cache_resource
def load_segmentation_bundle() -> dict:
    return joblib.load(SEGMENT_MODEL_PATH)


def show_image_if_exists(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Chart not found: {path.name}")


def render_dashboard(df: pd.DataFrame) -> None:
    st.title("💻 Smart Laptop Price Prediction & Customer Segmentation")
    st.markdown(
        "Welcome to the interactive dashboard. Explore laptop market statistics, "
        "predict laptop prices, and identify customer segments using trained Machine Learning models."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Laptop Records", f"{len(df):,}")
    col2.metric("Average Laptop Price", f"₹{df['price'].mean():,.0f}")
    col3.metric("Number of Brands", f"{df['brand'].nunique()}")
    col4.metric("Average RAM", f"{df['ram_gb'].mean():.1f} GB")

    st.divider()
    st.subheader("Customer Segment Breakdown")
    seg_summary = (
        df.groupby("customer_segment")[["price", "ram_gb", "rom_gb", "cpu_cores", "spec_rating"]]
        .mean()
        .round(1)
    )
    seg_summary.insert(0, "Laptop Count", df.groupby("customer_segment").size())
    st.dataframe(seg_summary.sort_values("price"), width="stretch")

    st.subheader("Dataset Overview (First 20 Records)")
    display_cols = [
        "brand", "name", "price", "ram_gb", "rom_gb", "ROM_type",
        "cpu_brand", "cpu_cores", "gpu_type", "display_size", "OS", "customer_segment"
    ]
    st.dataframe(df[display_cols].head(20), width="stretch")


def render_price_prediction(df: pd.DataFrame, price_model) -> None:
    st.title("💰 Laptop Price Prediction")
    st.markdown(
        "Enter the laptop specifications below. The saved **Linear Regression** pipeline "
        "applies the exact same scaling and encoding used during training."
    )

    with st.form("price_prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            brand = st.selectbox("Brand", sorted(df["brand"].unique()))
            cpu_brand = st.selectbox("CPU Brand", sorted(df["cpu_brand"].unique()))
            cpu_cores = st.number_input("CPU Cores", min_value=2, max_value=32, value=8, step=2)
            gpu_type = st.selectbox("GPU Type", sorted(df["gpu_type"].unique()))
            os_choice = st.selectbox("Operating System", sorted(df["OS"].unique()))

        with c2:
            ram_gb = st.selectbox("RAM (GB)", sorted(df["ram_gb"].unique()), index=sorted(df["ram_gb"].unique()).index(16) if 16 in df["ram_gb"].unique() else 0)
            ram_type = st.selectbox("RAM Type", sorted(df["Ram_type"].unique()))
            rom_gb = st.selectbox("Storage / ROM (GB)", sorted(df["rom_gb"].unique()), index=sorted(df["rom_gb"].unique()).index(512) if 512 in df["rom_gb"].unique() else 0)
            rom_type = st.selectbox("Storage Type", sorted(df["ROM_type"].unique()))
            warranty = st.number_input("Warranty (Years)", min_value=0, max_value=5, value=1, step=1)

        with c3:
            display_size = st.number_input("Display Size (Inches)", min_value=10.0, max_value=20.0, value=15.6, step=0.1)
            resolution_width = st.number_input("Resolution Width (px)", min_value=800, max_value=4096, value=1920, step=10)
            resolution_height = st.number_input("Resolution Height (px)", min_value=600, max_value=3840, value=1080, step=10)
            spec_rating = st.slider("Spec Rating", min_value=50.0, max_value=95.0, value=70.0, step=0.5)

        submitted = st.form_submit_button("Predict Laptop Price", type="primary")

    if submitted:
        try:
            ppi = round(float(np.sqrt(resolution_width**2 + resolution_height**2) / display_size), 1)
            input_df = pd.DataFrame(
                [
                    {
                        "spec_rating": float(spec_rating),
                        "ram_gb": int(ram_gb),
                        "rom_gb": int(rom_gb),
                        "cpu_cores": int(cpu_cores),
                        "display_size": float(display_size),
                        "resolution_width": float(resolution_width),
                        "resolution_height": float(resolution_height),
                        "ppi": ppi,
                        "warranty": int(warranty),
                        "brand": brand,
                        "Ram_type": ram_type,
                        "ROM_type": rom_type,
                        "OS": os_choice,
                        "cpu_brand": cpu_brand,
                        "gpu_type": gpu_type,
                    }
                ]
            )
            predicted_price = float(price_model.predict(input_df)[0])
            st.session_state["last_predicted_price"] = predicted_price

            st.success(f"### Estimated Laptop Price: ₹{predicted_price:,.0f}")
            st.caption(f"Calculated Screen Sharpness (PPI): {ppi} | Model Used: Linear Regression (R² = 0.8427)")
            if predicted_price < 10000:
                st.warning("This spec combination is unusually low compared to the training dataset.")
        except Exception as exc:
            st.error(f"Could not generate prediction due to invalid input: {exc}")


def render_segmentation(df: pd.DataFrame, seg_bundle: dict) -> None:
    st.title("🧩 Laptop Customer Segmentation")
    st.markdown(
        "Enter laptop specifications and price to classify the laptop into its **K-Means Customer Segment** "
        "(**Budget**, **Mid-Range**, or **Premium**)."
    )

    default_price = int(max(10000, round(st.session_state.get("last_predicted_price", 65000))))

    with st.form("segmentation_form"):
        c1, c2 = st.columns(2)
        with c1:
            price = st.number_input("Laptop Price (₹)", min_value=5000, max_value=600000, value=default_price, step=1000)
            ram_gb = st.selectbox("RAM (GB)", sorted(df["ram_gb"].unique()), index=sorted(df["ram_gb"].unique()).index(16) if 16 in df["ram_gb"].unique() else 0)
            rom_gb = st.selectbox("Storage / ROM (GB)", sorted(df["rom_gb"].unique()), index=sorted(df["rom_gb"].unique()).index(512) if 512 in df["rom_gb"].unique() else 0)
        with c2:
            cpu_cores = st.number_input("CPU Cores", min_value=2, max_value=32, value=8, step=2)
            spec_rating = st.slider("Spec Rating", min_value=50.0, max_value=95.0, value=70.0, step=0.5)

        submitted = st.form_submit_button("Identify Customer Segment", type="primary")

    if submitted:
        try:
            features = seg_bundle["features"]
            input_df = pd.DataFrame(
                [
                    {
                        "price": float(price),
                        "ram_gb": int(ram_gb),
                        "rom_gb": int(rom_gb),
                        "cpu_cores": int(cpu_cores),
                        "spec_rating": float(spec_rating),
                    }
                ]
            )[features]

            X_imp = seg_bundle["imputer"].transform(input_df)
            X_scl = seg_bundle["scaler"].transform(X_imp)
            cluster_id = int(seg_bundle["kmeans"].predict(X_scl)[0])
            segment_label = seg_bundle["segment_map"][cluster_id]

            st.success(f"### Predicted Customer Segment: {segment_label}")
            st.info(f"Assigned K-Means Cluster ID: **{cluster_id}**")
        except Exception as exc:
            st.error(f"Could not classify laptop segment: {exc}")

    st.divider()
    st.subheader("Verified Segment Profiles (from K-Means)")
    profile = df.groupby("customer_segment")[["price", "ram_gb", "rom_gb", "cpu_cores", "spec_rating"]].mean().round(1)
    profile.insert(0, "Count", df.groupby("customer_segment").size())
    st.dataframe(profile.sort_values("price"), width="stretch")


def render_model_comparison() -> None:
    st.title("📊 Model Comparison (Price Prediction)")
    st.markdown("Comparison of **Linear Regression**, **Random Forest Regressor**, and **Decision Tree Regressor** on the 20% test set.")

    if MODEL_COMPARISON_PATH.exists():
        comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
        st.subheader("Evaluation Metrics Table")
        st.dataframe(comp_df[["Model", "MAE", "RMSE", "R2_Score", "MSE"]], width="stretch")
    else:
        st.warning("Model comparison CSV not found.")

    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(OUTPUTS_DIR / "model_performance_comparison.png", "Model Performance Comparison (R² & RMSE)")
    with col2:
        show_image_if_exists(OUTPUTS_DIR / "actual_vs_predicted.png", "Actual vs Predicted Laptop Prices")


def render_eda() -> None:
    st.title("📈 Exploratory Data Analysis & Clustering Visuals")
    st.markdown("Visualizations generated from the cleaned laptop dataset and clustering models.")

    st.subheader("1. Exploratory Data Analysis (EDA)")
    c1, c2 = st.columns(2)
    with c1:
        show_image_if_exists(OUTPUTS_DIR / "price_distribution.png", "Distribution of Laptop Prices")
        show_image_if_exists(OUTPUTS_DIR / "price_vs_ram.png", "Average Price by RAM Size")
    with c2:
        show_image_if_exists(OUTPUTS_DIR / "avg_price_by_brand.png", "Average Price by Top 10 Brands")
        show_image_if_exists(OUTPUTS_DIR / "correlation_heatmap.png", "Correlation Matrix of Numeric Features")

    st.divider()
    st.subheader("2. Segmentation & Outlier Detection (K-Means & DBSCAN)")
    if SEGMENT_COMPARISON_PATH.exists():
        st.dataframe(pd.read_csv(SEGMENT_COMPARISON_PATH), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        show_image_if_exists(OUTPUTS_DIR / "elbow_method.png", "Elbow Method for K-Means")
        show_image_if_exists(OUTPUTS_DIR / "kmeans_clusters_pca.png", "K-Means Customer Segments (PCA 2D)")
    with c4:
        show_image_if_exists(OUTPUTS_DIR / "dbscan_clusters_pca.png", "DBSCAN Clusters & Outliers (PCA 2D)")


def main() -> None:
    df = load_dataset()
    price_model = load_price_model()
    seg_bundle = load_segmentation_bundle()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Dashboard",
            "Price Prediction",
            "Laptop Segmentation",
            "Model Comparison",
            "EDA",
        ],
    )

    if page == "Dashboard":
        render_dashboard(df)
    elif page == "Price Prediction":
        render_price_prediction(df, price_model)
    elif page == "Laptop Segmentation":
        render_segmentation(df, seg_bundle)
    elif page == "Model Comparison":
        render_model_comparison()
    elif page == "EDA":
        render_eda()


if __name__ == "__main__":
    main()
