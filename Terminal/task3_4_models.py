"""
Task 3 & 4: Machine Learning Model Development & Evaluation
Models: Linear Regression, Decision Tree, Random Forest,
        Gradient Boosting, XGBoost, CatBoost
Metrics: MAE, MSE, RMSE, R²
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model  import LinearRegression
from sklearn.tree          import DecisionTreeRegressor
from sklearn.ensemble      import RandomForestRegressor, GradientBoostingRegressor
from xgboost               import XGBRegressor
from catboost              import CatBoostRegressor
from sklearn.metrics       import mean_absolute_error, mean_squared_error, r2_score

from task2_preprocessing import load_and_preprocess


def evaluate(name: str, model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    mse   = mean_squared_error(y_test, preds)
    rmse  = np.sqrt(mse)
    r2    = r2_score(y_test, preds)
    print(f"\n{'─'*45}")
    print(f"  {name}")
    print(f"{'─'*45}")
    print(f"  MAE  : PKR {mae:>15,.0f}")
    print(f"  MSE  : PKR² {mse:>14,.0f}")
    print(f"  RMSE : PKR {rmse:>15,.0f}")
    print(f"  R²   : {r2:.4f}")
    return {"Model": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2,
            "predictions": preds}


def train_all_models(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("TASK 3 & 4: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    models = {
        "Linear Regression":   LinearRegression(),
        "Decision Tree":       DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest":       RandomForestRegressor(n_estimators=200, max_depth=10,
                                                     random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                         max_depth=5, random_state=42),
        "XGBoost":             XGBRegressor(n_estimators=300, learning_rate=0.05,
                                            max_depth=6, random_state=42,
                                            verbosity=0, n_jobs=-1),
        "CatBoost":            CatBoostRegressor(iterations=300, learning_rate=0.05,
                                                 depth=6, random_seed=42, verbose=0),
    }

    results = []
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        res = evaluate(name, model, X_test, y_test)
        results.append({k: v for k, v in res.items() if k != "predictions"})
        trained[name] = model

    results_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
    results_df["Rank"] = results_df.index + 1

    print("\n" + "=" * 60)
    print("MODEL COMPARISON TABLE")
    print("=" * 60)
    print(results_df[["Rank", "Model", "MAE", "RMSE", "R2"]].to_string(index=False))

    best = results_df.iloc[0]["Model"]
    print(f"\n✅ Best Model: {best}  (R² = {results_df.iloc[0]['R2']:.4f})")

    results_df.to_csv("model_comparison.csv", index=False)
    return trained, results_df


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_cols, le_loc, le_pt, df = load_and_preprocess()
    trained_models, results_df = train_all_models(X_train, X_test, y_train, y_test)
