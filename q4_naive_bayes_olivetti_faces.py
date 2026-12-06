"""
Q4. Classification Using Naive Bayes Algorithm (Olivetti Faces Dataset)

Tasks covered:
1. Load the Olivetti Faces dataset.
2. Preprocess the face images and prepare the corresponding labels.
3. Divide the dataset into training and testing sets.
4. Implement a Naive Bayes classifier.
5. Train the classifier using the training dataset.
6. Predict the classes of test samples.
7. Calculate the classification accuracy.
8. Display a few test face images along with their actual and predicted labels.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_and_preprocess_faces() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Olivetti Faces and ensure normalized float32 flattened vectors."""
    faces = fetch_olivetti_faces(shuffle=True, random_state=42)
    images = faces.images
    X = faces.data.astype(np.float32)
    y = faces.target.astype(int)

    # Ensure pixel intensities are standardized per image (zero-mean, unit-std)
    # to reduce lighting variations across face photos while preserving structure
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, images


def plot_sample_predictions(
    images_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    n_display: int = 12,
) -> None:
    """Display sample test face images with actual and predicted subject IDs."""
    n_display = min(n_display, len(images_test))
    cols = 4
    rows = int(np.ceil(n_display / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.0 * rows))
    axes = np.asarray(axes).ravel()

    for idx in range(n_display):
        ax = axes[idx]
        ax.imshow(images_test[idx], cmap="gray")
        actual = y_test[idx]
        pred = y_pred[idx]
        correct = actual == pred
        color = "green" if correct else "crimson"
        ax.set_title(f"Actual: {actual} | Pred: {pred}", color=color, fontsize=10, fontweight="bold")
        ax.axis("off")

    for idx in range(n_display, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Gaussian Naive Bayes Predictions on Olivetti Test Faces", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Saved sample face predictions plot to: {output_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q4. Naive Bayes Classification - Olivetti Faces Dataset")
    print("=" * 70)

    # 1 & 2. Load and preprocess face images
    faces = fetch_olivetti_faces(shuffle=True, random_state=42)
    X_raw = faces.data
    images = faces.images
    y = faces.target
    print(f"Dataset shape: {X_raw.shape} (400 images of 64x64 pixels, {len(np.unique(y))} subjects)")
    print(f"Pixel intensity range: [{X_raw.min():.3f}, {X_raw.max():.3f}]")

    # 3. Stratified split so all 40 subjects are represented in train and test sets
    X_train, X_test, y_train, y_test, _, img_test = train_test_split(
        X_raw, y, images, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_proc = scaler.fit_transform(X_train)
    X_test_proc = scaler.transform(X_test)
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # 4 & 5. Implement and train Gaussian Naive Bayes classifier
    # var_smoothing stabilizes variance estimates across 4096 pixel features
    nb_clf = GaussianNB(var_smoothing=1e-2)
    nb_clf.fit(X_train_proc, y_train)

    # 6 & 7. Predict test samples and compute classification accuracy
    y_pred = nb_clf.predict(X_test_proc)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Classification Accuracy: {acc:.4f} ({acc * 100:.2f}%)")

    print("\nFirst 15 Test Samples (Actual vs Predicted Subject ID):")
    for i in range(15):
        status = "OK" if y_test[i] == y_pred[i] else "MISS"
        print(f"  Sample {i:2d}: Actual = {y_test[i]:2d}, Predicted = {y_pred[i]:2d} [{status}]")

    print("\nClassification Report Summary:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 8. Display test face images with actual and predicted labels
    plot_sample_predictions(
        img_test, y_test, y_pred, OUTPUT_DIR / "q4_olivetti_naive_bayes.png", n_display=12
    )


if __name__ == "__main__":
    main()
