# Smart Laptop Price Prediction and Customer Segmentation System

## Problem Statement
With hundreds of laptop configurations across brands, processors, RAM, storage, and graphics cards, buyers and retailers struggle to estimate fair laptop prices and group products into clear market segments. This project solves both problems using Machine Learning and an interactive Streamlit web application.

## Project Objectives
- Clean and preprocess raw laptop specification data and engineer meaningful features (`ram_gb`, `rom_gb`, `cpu_brand`, `cpu_cores`, `gpu_type`, `ppi`).
- Explore pricing patterns and feature relationships using Matplotlib visualizations.
- Build and compare regression models (**Linear Regression**, **Decision Tree**, **Random Forest**) to predict laptop prices accurately.
- Segment laptops into **Budget**, **Mid-Range**, and **Premium** tiers using **K-Means Clustering**, and detect unusual/extreme configurations using **DBSCAN**.
- Deliver an interactive multi-page **Streamlit** web dashboard for price prediction, customer segmentation, model comparison, and EDA.

## Technologies Used
- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn, Joblib
- **Web Dashboard:** Streamlit

## Dataset Description
- **Records:** 893 laptops with 0 missing values after cleaning.
- **Key Features:** `brand`, `ram_gb`, `Ram_type`, `rom_gb`, `ROM_type`, `cpu_brand`, `cpu_cores`, `gpu_type`, `display_size`, `resolution_width`, `resolution_height`, `ppi`, `OS`, `warranty`, `spec_rating`.
- **Target Variable:** `price` (ranging from ₹9,999 to ₹450,039; median ₹61,990).

## Machine Learning Algorithms
### 1. Price Prediction (Regression)
- **Linear Regression** *(Recommended Best Model — Test $R^2$: 0.8427, RMSE: 23,218.87, MAE: 15,387.78)*
- **Random Forest Regressor** *(Test $R^2$: 0.8096, RMSE: 25,543.05, MAE: 13,688.51)*
- **Decision Tree Regressor** *(Test $R^2$: 0.6252, RMSE: 35,835.98, MAE: 17,614.79)*

### 2. Customer Segmentation & Outlier Detection (Clustering)
- **K-Means Clustering (`k=3`):** Groups laptops into **Budget / Entry-Level** (445 laptops, avg ₹45,973), **Mid-Range / Everyday & Work** (372 laptops, avg ₹90,044), and **Premium / High-Performance** (76 laptops, avg ₹228,986).
- **DBSCAN (`eps=1.0, min_samples=5`):** Identifies 6 dense clusters and flags **45 unusual/extreme laptops** (such as high-end gaming and workstation flagships) as outliers (`-1`).

## Project Folder Structure
```text
smart_laptop_system/
├── app/
│   └── app.py                          # Multi-page Streamlit web application
├── data/
│   ├── cleaned_laptops.csv             # Cleaned & feature-engineered dataset
│   └── segmented_laptops.csv           # Dataset with K-Means & DBSCAN labels
├── models/
│   ├── linear_regression.joblib        # Saved Linear Regression pipeline
│   ├── decision_tree.joblib            # Saved Decision Tree pipeline
│   ├── random_forest.joblib            # Saved Random Forest pipeline
│   └── kmeans_segmentation.joblib      # Saved K-Means + scaler + PCA bundle
├── outputs/
│   ├── model_comparison.csv            # Regression evaluation metrics
│   ├── segmentation_comparison.csv     # K-Means vs DBSCAN summary
│   └── *.png                           # EDA, model comparison & clustering charts
├── src/
│   ├── data_cleaning.py                # Data cleaning & feature engineering
│   ├── eda.py                          # Exploratory Data Analysis charts
│   ├── train_price_models.py           # Regression training & evaluation
│   └── segmentation.py                 # K-Means, DBSCAN & PCA clustering
├── .gitignore
├── README.md
└── requirements.txt
```

## Steps to Run Locally
1. Navigate to the project folder:
   ```bash
   cd smart_laptop_system
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app/app.py
   ```

## Streamlit Community Cloud Deployment Instructions
1. Create a new GitHub repository and upload the contents of `smart_laptop_system/` as the repository root.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** and select your repository and branch.
4. Set **Main file path** to `app/app.py`.
5. Click **Deploy!** — Streamlit Cloud will automatically install the pinned packages from `requirements.txt` and launch the app.
