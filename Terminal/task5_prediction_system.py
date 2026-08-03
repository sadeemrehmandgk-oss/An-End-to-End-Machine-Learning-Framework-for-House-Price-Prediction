"""
Task 5: Final Prediction System
A command-line interface where a user enters house features
and gets an estimated price.
"""

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings("ignore")

from task2_preprocessing import load_and_preprocess
from task3_4_models       import train_all_models


# ── Train & cache models on first run ────────────────────────────
def get_trained_system():
    X_train, X_test, y_train, y_test, feature_cols, le_loc, le_pt, df = \
        load_and_preprocess()
    trained_models, results_df = train_all_models(X_train, X_test, y_train, y_test)

    best_name  = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    return best_model, best_name, le_loc, le_pt, feature_cols, df


def build_input_vector(area_marla, bedrooms, bathrooms, location_enc,
                       property_type_enc, built_in_year,
                       parking_spaces, servant_quarters,
                       store_rooms, kitchens, drawing_rooms,
                       feature_cols: list) -> pd.DataFrame:
    """Create a single-row DataFrame matching the training feature columns."""
    property_age    = 2026 - built_in_year
    beds_baths_ratio = bedrooms / (bathrooms + 1e-5)
    total_rooms     = bedrooms + bathrooms + drawing_rooms + kitchens

    raw = {
        "area_marla":         area_marla,
        "bedrooms":           bedrooms,
        "bathrooms":          bathrooms,
        "built_in_year":      built_in_year,
        "parking_spaces":     parking_spaces,
        "servant_quarters":   servant_quarters,
        "store_rooms":        store_rooms,
        "kitchens":           kitchens,
        "drawing_rooms":      drawing_rooms,
        "location_enc":       location_enc,
        "property_type_enc":  property_type_enc,
        "property_age":       property_age,
        "beds_baths_ratio":   beds_baths_ratio,
        "total_rooms":        total_rooms,
    }
    row = {col: raw.get(col, 0) for col in feature_cols}
    return pd.DataFrame([row])


def format_price(pkr: float) -> str:
    if pkr >= 1e7:
        return f"PKR {pkr/1e7:.2f} Crore  (≈ {pkr:,.0f})"
    if pkr >= 1e5:
        return f"PKR {pkr/1e5:.2f} Lakh  (≈ {pkr:,.0f})"
    return f"PKR {pkr:,.0f}"


def predict_price(best_model, le_loc, le_pt, feature_cols, df):
    print("\n" + "=" * 60)
    print("  HOUSE PRICE PREDICTION SYSTEM  –  Islamabad")
    print("=" * 60)

    # Show available locations
    locations = sorted(le_loc.classes_)
    print("\nAvailable Locations:")
    for i, loc in enumerate(locations, 1):
        print(f"  {i:2}. {loc}")

    print()
    loc_idx = int(input("Enter location number: ")) - 1
    location_str = locations[loc_idx]
    location_enc = le_loc.transform([location_str])[0]

    # Property type
    ptypes = sorted(le_pt.classes_)
    print("\nProperty Types:")
    for i, pt in enumerate(ptypes, 1):
        print(f"  {i}. {pt}")
    pt_idx = int(input("Enter property type number: ")) - 1
    property_type_enc = le_pt.transform([ptypes[pt_idx]])[0]

    area_marla      = float(input("\nArea (in Marla): "))
    bedrooms        = int(input("Bedrooms        : "))
    bathrooms       = int(input("Bathrooms       : "))
    built_in_year   = int(input("Built-in Year   : "))
    parking_spaces  = int(input("Parking Spaces  : "))
    servant_q       = int(input("Servant Quarters: "))
    store_rooms     = int(input("Store Rooms     : "))
    kitchens        = int(input("Kitchens        : "))
    drawing_rooms   = int(input("Drawing Rooms   : "))

    X_input = build_input_vector(
        area_marla, bedrooms, bathrooms, location_enc,
        property_type_enc, built_in_year,
        parking_spaces, servant_q, store_rooms, kitchens, drawing_rooms,
        feature_cols
    )

    predicted_price = best_model.predict(X_input)[0]

    print("\n" + "=" * 60)
    print("  PREDICTION RESULT")
    print("=" * 60)
    print(f"  Location      : {location_str}")
    print(f"  Area          : {area_marla} Marla")
    print(f"  Bedrooms      : {bedrooms}   Bathrooms: {bathrooms}")
    print(f"\n  Estimated Price: {format_price(predicted_price)}")
    print("=" * 60)

    return predicted_price


if __name__ == "__main__":
    best_model, best_name, le_loc, le_pt, feature_cols, df = get_trained_system()
    print(f"\nUsing best model: {best_name}")
    while True:
        predict_price(best_model, le_loc, le_pt, feature_cols, df)
        again = input("\nPredict another? (y/n): ").strip().lower()
        if again != "y":
            break
    print("\nThank you for using the House Price Prediction System!")
