"""
Q2 (Part A). Linear Regression on the Boston Housing Dataset

Tasks covered:
1. Load the Boston Housing dataset.
2. Perform the necessary preprocessing.
3. Select suitable input features and the target variable.
4. Split the dataset into training and testing sets.
5. Train a Linear Regression model.
6. Predict housing prices using the trained model.
7. Evaluate the model using MAE, MSE, RMSE, and R^2 score.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_boston_dataset() -> pd.DataFrame:
    """Load Boston Housing dataset from OpenML and return as numeric DataFrame."""
    boston = fetch_openml(name="boston", version=1, as_frame=True)
    df = boston.frame.copy()
    # OpenML stores CHAS and RAD as categoricals; convert all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def preprocess_and_select_features(
    df: pd.DataFrame, target_col: str = "MEDV", corr_threshold: float = 0.25
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Handle missing values and select features strongly correlated with target."""
    missing_count = int(df.isna().sum().sum())
    if missing_count > 0:
        df = df.dropna().reset_index(drop=True)
    print(f"Missing values found: {missing_count} (cleaned shape: {df.shape})")

    correlations = df.corr(numeric_only=True)[target_col].drop(target_col)
    print("\nFeature correlations with MEDV:")
    print(correlations.sort_values(key=abs, ascending=False).round(4))

    selected_features = correlations[correlations.abs() >= corr_threshold].index.tolist()
    print(f"\nSelected features (|corr| >= {corr_threshold}): {selected_features}")

    X = df[selected_features]
    y = df[target_col]
    return X, y, correlations


def plot_regression_diagnostics(
    y_test: np.ndarray, y_pred: np.ndarray, coef_series: pd.Series, output_path: Path
) -> None:
    """Plot Actual vs Predicted prices, residuals, and standardized feature weights."""
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.7, color="steelblue", edgecolor="white")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.8, label="Ideal Fit (y = x)")
    axes[0].set_title("Actual vs Predicted Housing Prices")
    axes[0].set_xlabel("Actual MEDV ($1000s)")
    axes[0].set_ylabel("Predicted MEDV ($1000s)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Residual plot
    axes[1].scatter(y_pred, residuals, alpha=0.7, color="darkorange", edgecolor="white")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.4)
    axes[1].set_title("Residuals vs Predicted Values")
    axes[1].set_xlabel("Predicted MEDV ($1000s)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].grid(True, alpha=0.3)

    # Feature coefficients
    coef_sorted = coef_series.sort_values()
    colors = ["crimson" if v < 0 else "seagreen" for v in coef_sorted]
    axes[2].barh(coef_sorted.index, coef_sorted.values, color=colors)
    axes[2].axvline(0.0, color="black", linewidth=1.0)
    axes[2].set_title("Standardized Linear Regression Coefficients")
    axes[2].set_xlabel("Coefficient Magnitude")
    axes[2].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved plot to: {output_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q2 Part A. Linear Regression - Boston Housing Dataset")
    print("=" * 70)

    # 1. Load Boston Housing dataset
    df = load_boston_dataset()
    print(f"Raw dataset shape: {df.shape}")

    # 2 & 3. Preprocess and select features + target
    X, y, _ = preprocess_and_select_features(df, target_col="MEDV", corr_threshold=0.25)

    # 4. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Scale features using training statistics only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train Linear Regression model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # 6. Predict housing prices
    y_pred = model.predict(X_test_scaled)
    comparison = pd.DataFrame({
        "Actual_MEDV": y_test.to_numpy()[:10],
        "Predicted_MEDV": np.round(y_pred[:10], 2),
        "Abs_Error": np.round(np.abs(y_test.to_numpy()[:10] - y_pred[:10]), 2),
    })
    print("\nSample Test Predictions (first 10 houses):")
    print(comparison.to_string(index=False))

    # 7. Evaluate model
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)
    print("\nEvaluation Metrics on Test Set:")
    print(f"  MAE  : {mae:.4f}")
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R^2  : {r2:.4f}")

    coef_series = pd.Series(model.coef_, index=X.columns)
    plot_regression_diagnostics(
        y_test.to_numpy(),
        y_pred,
        coef_series,
        OUTPUT_DIR / "q2a_boston_linear_regression.png",
    )


if __name__ == "__main__":
    main()
