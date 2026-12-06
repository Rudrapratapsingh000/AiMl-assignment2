"""
Q5. Clustering Using K-Means Algorithm (Wisconsin Breast Cancer Dataset)

Tasks covered:
1. Load the Wisconsin Breast Cancer dataset.
2. Perform data preprocessing and feature scaling.
3. Apply the K-Means clustering algorithm.
4. Use two clusters to group the data points.
5. Identify and display the cluster centroids.
6. Visualize the clustering results using a 2D representation (PCA).
7. Compare the generated clusters with the actual diagnosis labels.
8. Analyze clustering performance using appropriate evaluation measures.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def align_clusters_to_labels(clusters: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Map binary cluster IDs to ground-truth label IDs by majority vote."""
    mapping: dict[int, int] = {}
    for cid in np.unique(clusters):
        mask = clusters == cid
        majority_label = int(np.bincount(y_true[mask]).argmax())
        mapping[int(cid)] = majority_label
    aligned = np.array([mapping[int(c)] for c in clusters])
    return aligned, mapping


def plot_kmeans_clusters(
    X_pca: np.ndarray,
    clusters: np.ndarray,
    y_true: np.ndarray,
    centroids_pca: np.ndarray,
    target_names: list[str],
    output_path: Path,
) -> None:
    """Plot K-Means clusters vs true diagnosis labels in 2D PCA space."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: K-Means cluster assignments + centroids
    scatter1 = axes[0].scatter(
        X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="coolwarm", alpha=0.72, edgecolor="white", s=45
    )
    axes[0].scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        c="gold",
        marker="X",
        s=240,
        edgecolor="black",
        linewidth=1.5,
        label="Cluster Centroids",
    )
    axes[0].set_title("K-Means Clustering (K = 2) in 2D PCA Space")
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")
    axes[0].legend(*scatter1.legend_elements(), title="Cluster", loc="upper right")
    # Add centroids legend explicitly alongside cluster legend
    axes[0].annotate("Centroids (Gold X)", xy=(0.02, 0.94), xycoords="axes fraction", fontsize=9, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Right: True diagnosis labels
    for label_idx, name in enumerate(target_names):
        mask = y_true == label_idx
        axes[1].scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            alpha=0.72,
            edgecolor="white",
            s=45,
            label=f"{name} ({label_idx})",
        )
    axes[1].set_title("Actual Diagnosis Labels in 2D PCA Space")
    axes[1].set_xlabel("Principal Component 1")
    axes[1].set_ylabel("Principal Component 2")
    axes[1].legend(title="Diagnosis")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved clustering plot to: {output_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q5. K-Means Clustering - Wisconsin Breast Cancer Dataset")
    print("=" * 70)

    # 1. Load Wisconsin Breast Cancer dataset
    data = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = data.data
    y_true: np.ndarray = data.target.to_numpy()
    target_names = list(data.target_names)
    print(f"Dataset shape: {X.shape}, Missing values: {int(X.isna().sum().sum())}")

    # 2. Data preprocessing and feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3 & 4. Apply K-Means with 2 clusters
    kmeans = KMeans(n_clusters=2, n_init=20, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    # 5. Identify and display cluster centroids (original feature scale for interpretability)
    centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)
    centroids_df = pd.DataFrame(centroids_orig, columns=X.columns, index=["Cluster 0", "Cluster 1"])
    top_diff_cols = (centroids_df.loc["Cluster 0"] - centroids_df.loc["Cluster 1"]).abs().sort_values(ascending=False).head(8).index
    print("\nCluster Centroids (Original Scale - Top 8 Distinguishing Features):")
    print(centroids_df[top_diff_cols].round(3).to_string())

    # 6. Dimensionality reduction to 2D for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    print(f"\nPCA explained variance ratio (2 components): {pca.explained_variance_ratio_.sum():.4f}")

    # 7. Compare generated clusters with actual diagnosis labels
    crosstab = pd.crosstab(
        pd.Series(clusters, name="Cluster"),
        pd.Series([target_names[i] for i in y_true], name="Actual Diagnosis"),
    )
    print("\nCluster vs Actual Diagnosis Crosstab:")
    print(crosstab)

    aligned_preds, cluster_map = align_clusters_to_labels(clusters, y_true)
    aligned_acc = accuracy_score(y_true, aligned_preds)
    print(f"\nCluster-to-Label Mapping: {cluster_map} (0=malignant, 1=benign)")
    print(f"Cluster Alignment Accuracy: {aligned_acc:.4f} ({aligned_acc * 100:.2f}%)")

    # 8. Evaluate clustering performance
    sil = silhouette_score(X_scaled, clusters)
    ari = adjusted_rand_score(y_true, clusters)
    nmi = normalized_mutual_info_score(y_true, clusters)
    hom = homogeneity_score(y_true, clusters)
    comp = completeness_score(y_true, clusters)
    v_meas = v_measure_score(y_true, clusters)

    print("\nClustering Evaluation Metrics:")
    print(f"  Inertia (WCSS)         : {kmeans.inertia_:.2f}")
    print(f"  Silhouette Score       : {sil:.4f}")
    print(f"  Adjusted Rand Index    : {ari:.4f}")
    print(f"  Normalized Mutual Info : {nmi:.4f}")
    print(f"  Homogeneity / Completeness / V-Measure: {hom:.4f} / {comp:.4f} / {v_meas:.4f}")

    plot_kmeans_clusters(
        X_pca,
        clusters,
        y_true,
        centroids_pca,
        target_names,
        OUTPUT_DIR / "q5_kmeans_breast_cancer.png",
    )


if __name__ == "__main__":
    main()
