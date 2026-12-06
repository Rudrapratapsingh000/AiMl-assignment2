"""
Q1. Implementation of Locally Weighted Regression (LWR)

Implements non-parametric Locally Weighted Regression (LOWESS / LOESS) using a
Gaussian kernel weight matrix and weighted normal equations:
    theta(x) = (X^T W(x) X + reg * I)^(-1) X^T W(x) y

Tasks covered:
1. Select an appropriate numerical dataset for the experiment.
2. Load and preprocess the dataset.
3. Implement the Locally Weighted Regression algorithm.
4. Apply locally weighted fitting to predict values for different input points.
5. Experiment with different bandwidth parameters (tau).
6. Plot the original data points and the regression curve.
7. Analyze how changing the bandwidth parameter affects the fitted curve.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_numerical_dataset(n_samples: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a non-linear 1D numerical dataset with realistic noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, n_samples)
    # Smooth non-linear ground truth: oscillatory + gradual upward trend
    y_true = np.sin(1.2 * x) + 0.25 * x + 0.05 * (x - 5.0) ** 2
    noise = rng.normal(loc=0.0, scale=0.28, size=n_samples)
    y = y_true + noise
    return pd.DataFrame({"x": x, "y": y})


def load_and_preprocess(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Sort, remove missing/duplicate entries, and extract numpy arrays."""
    cleaned = df.dropna().drop_duplicates(subset=["x"]).sort_values("x").reset_index(drop=True)
    x = cleaned["x"].to_numpy(dtype=float)
    y = cleaned["y"].to_numpy(dtype=float)
    return x, y, cleaned


def gaussian_weights(x_train: np.ndarray, query_x: float, tau: float) -> np.ndarray:
    """Compute Gaussian kernel weights centered at query_x with bandwidth tau."""
    diff = x_train - query_x
    return np.exp(-(diff ** 2) / (2.0 * (tau ** 2)))


def lwr_predict_point(
    x_train: np.ndarray,
    y_train: np.ndarray,
    query_x: float,
    tau: float,
    reg: float = 1e-6,
) -> float:
    """Predict target value at a single query point using Locally Weighted Regression."""
    # Design matrix with bias term: [1, x]
    X = np.column_stack([np.ones_like(x_train), x_train])
    weights = gaussian_weights(x_train, query_x, tau)

    # Compute X^T W X and X^T W y without allocating an O(N^2) diagonal matrix
    XtW = X.T * weights
    A = XtW @ X + reg * np.eye(2)
    b = XtW @ y_train
    theta = np.linalg.solve(A, b)
    return float(np.array([1.0, query_x]) @ theta)


def lwr_predict(x_train: np.ndarray, y_train: np.ndarray, x_queries: np.ndarray, tau: float) -> np.ndarray:
    """Predict target values for an array of query points."""
    return np.array([lwr_predict_point(x_train, y_train, qx, tau) for qx in x_queries])


def analyze_bandwidths(
    x_train: np.ndarray,
    y_train: np.ndarray,
    taus: list[float],
) -> tuple[pd.DataFrame, dict[float, np.ndarray]]:
    """Evaluate LWR across multiple tau values and summarize fit quality."""
    records = []
    predictions_map: dict[float, np.ndarray] = {}

    for tau in taus:
        y_pred = lwr_predict(x_train, y_train, x_train, tau=tau)
        predictions_map[tau] = y_pred
        mse = mean_squared_error(y_train, y_pred)
        r2 = r2_score(y_train, y_pred)
        if tau <= 0.15:
            regime = "Small tau (high variance / overfitting noise)"
        elif tau <= 0.8:
            regime = "Balanced tau (captures non-linear trend smoothly)"
        else:
            regime = "Large tau (high bias / underfitting toward global line)"
        records.append({"tau": tau, "MSE": mse, "R2": r2, "Behavior": regime})

    return pd.DataFrame(records), predictions_map


def plot_results(
    x_train: np.ndarray,
    y_train: np.ndarray,
    taus: list[float],
    query_points: np.ndarray,
    best_tau: float,
    output_path: Path,
) -> None:
    """Plot original data, multi-bandwidth comparison, and query point predictions."""
    x_grid = np.linspace(x_train.min(), x_train.max(), 300)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: comparison across bandwidths
    axes[0].scatter(x_train, y_train, color="gray", alpha=0.55, s=28, label="Original Data")
    colors = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]
    for tau, color in zip(taus, colors):
        y_grid = lwr_predict(x_train, y_train, x_grid, tau=tau)
        axes[0].plot(x_grid, y_grid, color=color, linewidth=2.0, label=f"tau = {tau}")
    axes[0].set_title("Locally Weighted Regression: Bandwidth (tau) Comparison")
    axes[0].set_xlabel("Input Feature (x)")
    axes[0].set_ylabel("Target Value (y)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right panel: best tau curve + sample query point predictions
    y_best_grid = lwr_predict(x_train, y_train, x_grid, tau=best_tau)
    y_query_pred = lwr_predict(x_train, y_train, query_points, tau=best_tau)
    axes[1].scatter(x_train, y_train, color="steelblue", alpha=0.5, s=28, label="Training Data")
    axes[1].plot(x_grid, y_best_grid, color="crimson", linewidth=2.4, label=f"LWR Fit (tau = {best_tau})")
    axes[1].scatter(
        query_points,
        y_query_pred,
        color="gold",
        edgecolor="black",
        s=95,
        zorder=5,
        label="Predicted Query Points",
    )
    axes[1].set_title(f"LWR Best Fit (tau = {best_tau}) and Query Predictions")
    axes[1].set_xlabel("Input Feature (x)")
    axes[1].set_ylabel("Target Value (y)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to: {output_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q1. Locally Weighted Regression (LWR)")
    print("=" * 70)

    # 1 & 2. Select, load, and preprocess numerical dataset
    raw_df = create_numerical_dataset(n_samples=120, seed=42)
    x_train, y_train, clean_df = load_and_preprocess(raw_df)
    print(f"Dataset shape after preprocessing: {clean_df.shape}")
    print(clean_df.head(), "\n")

    # 3 & 5. Experiment with different bandwidth parameters (tau)
    taus = [0.1, 0.3, 0.6, 1.5, 4.0]
    summary_df, _ = analyze_bandwidths(x_train, y_train, taus)
    print("Bandwidth (tau) Experiment Results:")
    print(summary_df.to_string(index=False), "\n")

    # 4. Predict values for specific new query points using balanced tau = 0.6
    best_tau = 0.6
    query_points = np.array([1.25, 3.50, 5.75, 7.80, 9.20])
    query_preds = lwr_predict(x_train, y_train, query_points, tau=best_tau)
    print(f"Predictions for query points (tau = {best_tau}):")
    for qx, qy in zip(query_points, query_preds):
        print(f"  x = {qx:5.2f} -> predicted y = {qy:7.4f}")

    # 6. Plot original data and regression curves
    plot_path = OUTPUT_DIR / "q1_lwr_results.png"
    plot_results(x_train, y_train, taus, query_points, best_tau, plot_path)

    # 7. Bandwidth effect analysis
    print("\nAnalysis of Bandwidth Parameter (tau):")
    print(
        "- Very small tau (e.g., 0.1): Weights decay rapidly; only immediate neighbors\n"
        "  influence the local fit, producing a wiggly curve that overfits noise.\n"
        "- Moderate tau (e.g., 0.3 - 0.6): Captures the underlying non-linear structure\n"
        "  while smoothing out random noise (best bias-variance tradeoff).\n"
        "- Large tau (e.g., 1.5 - 4.0): Nearly all points receive significant weight,\n"
        "  flattening the fit toward global linear regression (underfitting)."
    )


if __name__ == "__main__":
    main()
