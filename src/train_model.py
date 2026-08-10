"""
train_model.py
---------------
Trains a simple, explainable model that maps budget + genre + release
timing + creative-team history to predicted revenue ("Budget-to-Revenue
Mapping" from the project deck). Uses a RandomForestRegressor - a good
default for tabular data with non-linear/interaction effects, and gives
us feature importances "for free" for the dashboard.

Run:
    python src/train_model.py
Reads:
    data/movies_clean.csv
Writes:
    data/model.pkl
    figures/07_feature_importance.png
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "movies_clean.csv"
MODEL_PATH = BASE_DIR / "data" / "model.pkl"
FIG_DIR = BASE_DIR / "figures"

NUMERIC_FEATURES = ["budget_usd", "release_month", "runtime_min", "imdb_rating"]
CATEGORICAL_FEATURES = ["genre", "director", "studio", "release_season"]
TARGET = "revenue_usd"


def build_pipeline():
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ], remainder="passthrough")

    model = RandomForestRegressor(
        n_estimators=300, max_depth=10, min_samples_leaf=3,
        random_state=42, n_jobs=-1
    )

    return Pipeline([("prep", preprocessor), ("model", model)])


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    print(f"Test R^2:  {r2:.3f}")
    print(f"Test MAE:  ${mae:,.0f}")

    joblib.dump({"pipeline": pipe, "numeric": NUMERIC_FEATURES,
                 "categorical": CATEGORICAL_FEATURES, "r2": r2, "mae": mae}, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")

    # feature importance plot (one-hot expanded names collapsed back to source column)
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES)
    all_names = list(cat_names) + NUMERIC_FEATURES
    importances = pipe.named_steps["model"].feature_importances_

    imp_df = pd.DataFrame({"feature": all_names, "importance": importances})
    imp_df["source"] = imp_df["feature"].apply(
        lambda f: next((c for c in CATEGORICAL_FEATURES if f.startswith(c + "_")), f)
    )
    grouped = imp_df.groupby("source")["importance"].sum().sort_values(ascending=False)

    FIG_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    grouped.plot(kind="barh", color="#4C72B0")
    plt.gca().invert_yaxis()
    plt.title("Feature Importance - Revenue Prediction Model")
    plt.xlabel("Relative Importance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_feature_importance.png", dpi=150)
    plt.close()
    print(f"Saved feature importance chart -> {FIG_DIR / '07_feature_importance.png'}")


if __name__ == "__main__":
    main()
