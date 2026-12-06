"""
Q3. Classification Using Decision Tree Algorithm (Breast Cancer Dataset)

Tasks covered:
1. Load the Breast Cancer dataset.
2. Explore the features and target classes.
3. Split the dataset into training and testing sets.
4. Build a Decision Tree classifier.
5. Train the model using the training dataset.
6. Visualize the generated decision tree.
7. Evaluate the classifier using accuracy, confusion matrix, and classification report.
8. Classify a new sample and display its predicted class.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def explore_dataset(X: pd.DataFrame, y: pd.Series, target_names: np.ndarray) -> None:
    """Print dataset dimensions, class distribution, and sample feature stats."""
    print(f"Features shape: {X.shape}, Target shape: {y.shape}")
    print(f"Missing values: {int(X.isna().sum().sum())}")
    print("\nTarget class distribution:")
    for idx, name in enumerate(target_names):
        count = int((y == idx).sum())
        print(f"  Class {idx} ({name}): {count} samples ({count / len(y) * 100:.1f}%)")
    print("\nFirst 5 feature summary statistics:")
    print(X.iloc[:, :5].describe().T[["mean", "std", "min", "max"]].round(3))


def plot_tree_and_confusion_matrix(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    target_names: list[str],
    cm: np.ndarray,
    tree_path: Path,
    cm_path: Path,
) -> None:
    """Save decision tree diagram and confusion matrix heatmap."""
    # Decision tree visualization
    fig_tree, ax_tree = plt.subplots(figsize=(20, 10))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=target_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax_tree,
    )
    ax_tree.set_title("Decision Tree Classifier - Breast Cancer Dataset (max_depth=4)", fontsize=14)
    fig_tree.tight_layout()
    fig_tree.savefig(tree_path, dpi=150)
    print(f"Saved decision tree plot to: {tree_path}")

    # Confusion matrix heatmap
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax_cm,
    )
    ax_cm.set_title("Decision Tree Confusion Matrix")
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path, dpi=150)
    print(f"Saved confusion matrix plot to: {cm_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q3. Decision Tree Classification - Breast Cancer Dataset")
    print("=" * 70)

    # 1. Load Breast Cancer dataset
    data = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = data.data
    y: pd.Series = data.target
    target_names = list(data.target_names)

    # 2. Explore features and target classes
    explore_dataset(X, y, data.target_names)

    # 3. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")

    # 4 & 5. Build and train Decision Tree classifier
    clf = DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_leaf=3, random_state=42
    )
    clf.fit(X_train, y_train)

    # 6. Print text representation of tree
    print("\nDecision Tree Rules (Text Representation):")
    print(export_text(clf, feature_names=list(X.columns)))

    # 7. Evaluate classifier
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
    print("Confusion Matrix:")
    print(cm, "\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # 8. Classify a new sample
    # Construct a realistic new sample from the feature medians with slight tumor-like shift
    new_sample = pd.DataFrame([X_test.iloc[0].to_dict()])
    actual_label = target_names[int(y_test.iloc[0])]
    pred_idx = int(clf.predict(new_sample)[0])
    pred_proba = clf.predict_proba(new_sample)[0]
    print("New Sample Classification:")
    print(f"  Predicted Class : {target_names[pred_idx]} (index={pred_idx})")
    print(f"  Class Probabilities: malignant={pred_proba[0]:.4f}, benign={pred_proba[1]:.4f}")
    print(f"  Reference Actual   : {actual_label}")

    plot_tree_and_confusion_matrix(
        clf,
        list(X.columns),
        target_names,
        cm,
        OUTPUT_DIR / "q3_decision_tree.png",
        OUTPUT_DIR / "q3_confusion_matrix.png",
    )


if __name__ == "__main__":
    main()
