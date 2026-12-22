"""
Week 2 Assignment 1 / Mini Project 2: House Price Prediction
Dataset: Kaggle House Prices train.csv
Target: SalePrice
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "house_prices_train.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)
    if "SalePrice" not in data.columns:
        raise ValueError("The dataset must contain the SalePrice target column.")

    X = data.drop(columns=["SalePrice", "Id"], errors="ignore")
    y = data["SalePrice"]

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print("\\nHOUSE PRICE PREDICTION - LINEAR REGRESSION")
    print(f"Mean Squared Error (MSE): {mse:,.2f}")
    print(f"R-squared (R²): {r2:.4f}")
    print("\\nSample actual vs predicted prices:")
    print(pd.DataFrame({
        "Actual Price": y_test.iloc[:10].values,
        "Predicted Price": predictions[:10].round(2)
    }).to_string(index=False))

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.65)
    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual Sale Price")
    plt.ylabel("Predicted Sale Price")
    plt.title("House Prices: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "house_prices_actual_vs_predicted.png", dpi=150)
    print(f"\\nPlot saved to: {OUTPUT_DIR / 'house_prices_actual_vs_predicted.png'}")

if __name__ == "__main__":
    main()
