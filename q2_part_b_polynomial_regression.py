"""
Q2 (Part B). Polynomial Regression on the Auto MPG Dataset

Tasks covered:
1. Load and preprocess the Auto MPG dataset.
2. Handle missing values and select appropriate features.
3. Transform input features into polynomial features.
4. Train a Polynomial Regression model.
5. Predict vehicle fuel efficiency (MPG).
6. Evaluate model performance across polynomial degrees.
7. Visualize and compare the regression results.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_and_preprocess_autompg() -> pd.DataFrame:
    """Load Auto MPG dataset and impute missing numeric values cleanly."""
    df = sns.load_dataset("mpg")
    print(f"Raw dataset shape: {df.shape}")
    print("Missing values per column before preprocessing:")
    print(df.isna().sum()[df.isna().sum() > 0])

    # Horsepower has 6 missing values; impute with median so all rows are preserved
    df = df.copy()
    df["horsepower"] = df["horsepower"].fillna(df["horsepower"].median())
    return df


def build_poly_pipeline(degree: int) -> Pipeline:
    """Create a scaled polynomial regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("reg", LinearRegression()),
    ])


def evaluate_models(
    df: pd.DataFrame, degrees: list[int]
) -> tuple[pd.DataFrame, dict[int, Pipeline], tuple]:
    """Compare single-feature (horsepower) and multi-feature polynomial regression."""
    # Single-feature split for clear 2D curve plotting
    X_hp = df[["horsepower"]]
    y = df["mpg"]
    X_hp_train, X_hp_test, y_train, y_test = train_test_split(
        X_hp, y, test_size=0.2, random_state=42
    )

    records = []
    hp_models: dict[int, Pipeline] = {}
    for deg in degrees:
        pipe = build_poly_pipeline(deg)
        pipe.fit(X_hp_train, y_train)
        y_pred = pipe.predict(X_hp_test)
        hp_models[deg] = pipe
        records.append({
            "Model": f"Horsepower Poly (deg={deg})",
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mean_squared_error(y_test, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": r2_score(y_test, y_pred),
        })

    # Multi-feature polynomial regression (degree=2) for richer prediction
    multi_features = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    X_multi = df[multi_features]
    X_m_train, X_m_test, y_m_train, y_m_test = train_test_split(
        X_multi, y, test_size=0.2, random_state=42
    )
    multi_pipe = build_poly_pipeline(degree=2)
    multi_pipe.fit(X_m_train, y_m_train)
    y_m_pred = multi_pipe.predict(X_m_test)

    records.append({
        "Model": "Multi-Feature Poly (deg=2)",
        "MAE": mean_absolute_error(y_m_test, y_m_pred),
        "MSE": mean_squared_error(y_m_test, y_m_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_m_test, y_m_pred))),
        "R2": r2_score(y_m_test, y_m_pred),
    })

    results_df = pd.DataFrame(records)
    return results_df, hp_models, (X_hp_test, y_test, y_m_test, y_m_pred)


def plot_polynomial_comparison(
    df: pd.DataFrame,
    hp_models: dict[int, Pipeline],
    results_df: pd.DataFrame,
    y_m_test: pd.Series,
    y_m_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Plot fitted polynomial curves, R^2 comparison, and multi-feature predictions."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1. Horsepower vs MPG curves across degrees
    hp_grid = pd.DataFrame(
        {"horsepower": np.linspace(df["horsepower"].min(), df["horsepower"].max(), 250)}
    )
    axes[0].scatter(df["horsepower"], df["mpg"], color="gray", alpha=0.45, s=22, label="Actual Data")
    colors = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e"]
    for (deg, model), color in zip(hp_models.items(), colors):
        axes[0].plot(hp_grid["horsepower"], model.predict(hp_grid), color=color, linewidth=2.2, label=f"Degree {deg}")
    axes[0].set_title("Auto MPG vs Horsepower: Polynomial Fits")
    axes[0].set_xlabel("Horsepower")
    axes[0].set_ylabel("Fuel Efficiency (MPG)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. R^2 comparison bar chart
    axes[1].barh(results_df["Model"], results_df["R2"], color="teal", alpha=0.85)
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_title("Model R^2 Score Comparison")
    axes[1].set_xlabel("R^2 Score")
    axes[1].grid(True, axis="x", alpha=0.3)

    # 3. Multi-feature degree-2 Actual vs Predicted
    axes[2].scatter(y_m_test, y_m_pred, color="darkorange", alpha=0.75, edgecolor="white")
    lims = [min(y_m_test.min(), y_m_pred.min()), max(y_m_test.max(), y_m_pred.max())]
    axes[2].plot(lims, lims, "k--", linewidth=1.6, label="Ideal Fit")
    axes[2].set_title("Multi-Feature Poly (deg=2): Actual vs Predicted")
    axes[2].set_xlabel("Actual MPG")
    axes[2].set_ylabel("Predicted MPG")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved plot to: {output_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q2 Part B. Polynomial Regression - Auto MPG Dataset")
    print("=" * 70)

    # 1 & 2. Load and preprocess Auto MPG dataset
    df = load_and_preprocess_autompg()
    print(f"Preprocessed dataset shape: {df.shape}")

    # 3, 4, 5, 6. Transform features, train, predict, and evaluate
    degrees = [1, 2, 3, 4]
    results_df, hp_models, (_, _, y_m_test, y_m_pred) = evaluate_models(df, degrees)
    print("\nPolynomial Regression Evaluation Results:")
    print(results_df.round(4).to_string(index=False))

    # Show sample predictions from the best model (Multi-Feature Poly deg=2)
    sample_preds = pd.DataFrame({
        "Actual_MPG": y_m_test.to_numpy()[:10],
        "Predicted_MPG": np.round(y_m_pred[:10], 2),
        "Abs_Error": np.round(np.abs(y_m_test.to_numpy()[:10] - y_m_pred[:10]), 2),
    })
    print("\nSample Fuel Efficiency Predictions (Multi-Feature Poly deg=2):")
    print(sample_preds.to_string(index=False))

    # 7. Visualize and compare results
    plot_polynomial_comparison(
        df,
        hp_models,
        results_df,
        y_m_test,
        y_m_pred,
        OUTPUT_DIR / "q2b_autompg_polynomial_regression.png",
    )


if __name__ == "__main__":
    main()
