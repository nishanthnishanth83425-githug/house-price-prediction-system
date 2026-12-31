import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

DATA = Path("data/house_prices.csv")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "property_age_years",
            "location_score", "parking_spaces"]

def main():
    df = pd.read_csv(DATA).dropna(subset=["price_inr"])
    X, y = df[FEATURES], df["price_inr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", LinearRegression())
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae_inr": float(mean_absolute_error(y_test, pred)),
        "rmse_inr": float(mean_squared_error(y_test, pred) ** 0.5),
        "r2_score": float(r2_score(y_test, pred))
    }
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "house_price_model.joblib")
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, pred, alpha=0.75)
    low, high = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    plt.plot([low, high], [low, high], "--")
    plt.xlabel("Actual price (INR)")
    plt.ylabel("Predicted price (INR)")
    plt.title("Actual vs Predicted House Prices")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=160)
    print("House Price Prediction - Training Complete")
    print(f"Rows: {metrics['rows']} | Train: {metrics['train_rows']} | Test: {metrics['test_rows']}")
    print(f"MAE: ₹{metrics['mae_inr']:,.0f}")
    print(f"RMSE: ₹{metrics['rmse_inr']:,.0f}")
    print(f"R² Score: {metrics['r2_score']:.4f}")
    print("Saved model: models/house_price_model.joblib")
    print("Saved metrics and chart in results/")

if __name__ == "__main__":
    main()
