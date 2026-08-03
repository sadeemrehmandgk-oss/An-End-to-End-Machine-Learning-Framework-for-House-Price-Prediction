"""
Task 2: Data Preprocessing
- Handles missing values
- Removes duplicates
- Encodes categorical variables
- Feature engineering
- Train/test split
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")


def load_and_preprocess(csv_path: str = "zameen_islamabad.csv"):
    print("=" * 60)
    print("TASK 2: DATA PREPROCESSING")
    print("=" * 60)

    # ── 1. Load ──────────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    print(f"\nRaw dataset shape: {df.shape}")
    print(f"\nMissing values per column:\n{df.isnull().sum()}")

    # ── 2. Handle missing values ─────────────────────────────────
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    print(f"\nMissing values after imputation: {df.isnull().sum().sum()}")

    # ── 3. Remove duplicates ─────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    print(f"\nDuplicates removed: {before - len(df)}. Rows remaining: {len(df)}")

    # ── 4. Drop non-feature columns ──────────────────────────────
    drop_cols = [c for c in ["detail_url", "city"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # ── 5. Encode categorical variables ──────────────────────────
    # area_unit: convert to marla equivalent (1 kanal = 20 marla, sq_ft / 225 ≈ marla)
    if "area_unit" in df.columns:
        conversions = {"kanal": 20, "marla": 1, "sq_ft": 1/225, "sq_feet": 1/225}
        df["area_marla"] = df.apply(
            lambda r: r["area_value"] * conversions.get(str(r["area_unit"]).lower(), 1),
            axis=1
        )
        df.drop(columns=["area_value", "area_unit"], inplace=True)
    elif "area_value" in df.columns:
        df.rename(columns={"area_value": "area_marla"}, inplace=True)

    # Label-encode location & property_type
    le_loc = LabelEncoder()
    le_pt  = LabelEncoder()
    if "location" in df.columns:
        df["location_enc"] = le_loc.fit_transform(df["location"].astype(str))
    if "property_type" in df.columns:
        df["property_type_enc"] = le_pt.fit_transform(df["property_type"].astype(str))

    # Keep original strings for display; drop for modelling
    df.drop(columns=[c for c in ["location", "property_type"] if c in df.columns], inplace=True)

    # ── 6. Feature engineering ───────────────────────────────────
    if "built_in_year" in df.columns:
        df["property_age"] = 2026 - df["built_in_year"]

    df["beds_baths_ratio"] = df["bedrooms"] / (df["bathrooms"] + 1e-5)
    df["total_rooms"]      = (df.get("bedrooms", 0) +
                               df.get("bathrooms", 0) +
                               df.get("drawing_rooms", 0) +
                               df.get("kitchens", 0))
    df["price_per_marla"]  = df["price_pkr"] / df["area_marla"]  # for EDA only

    print(f"\nFeatures after preprocessing:\n{list(df.columns)}")

    # ── 7. Train / test split ────────────────────────────────────
    TARGET = "price_pkr"
    EXCLUDE = ["price_per_marla"]
    feature_cols = [c for c in df.columns if c not in [TARGET] + EXCLUDE]

    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")
    print(f"Features used ({len(feature_cols)}): {feature_cols}")

    return X_train, X_test, y_train, y_test, feature_cols, le_loc, le_pt, df


if __name__ == "__main__":
    load_and_preprocess()
