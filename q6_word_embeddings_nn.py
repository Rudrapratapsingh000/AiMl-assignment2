"""
Q6. Word Embedding Generation Using Neural Networks (Skip-Gram Word2Vec)

Implements a 2-layer neural network Skip-Gram Word2Vec model from scratch
using NumPy (no external deep learning framework required).

Tasks covered:
1. Prepare a suitable text document corpus.
2. Perform text preprocessing (tokenization, stopword & punctuation removal).
3. Generate a vocabulary from the processed corpus.
4. Design a neural network-based Word2Vec (Skip-gram) model.
5. Train the model using the prepared document corpus.
6. Generate vector representations (embeddings) for words.
7. Display the embedding vectors for selected words.
8. Identify similar words using cosine similarity.
9. Visualize generated word embeddings using PCA (2D projection).
"""

from collections import Counter
from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "will", "with", "into", "using", "through", "can",
}


def get_corpus() -> list[str]:
    """Return a multi-topic text document corpus with clear semantic groupings."""
    return [
        # Topic 1: Neural Networks & Deep Learning
        "Neural networks learn hierarchical representations from training data.",
        "Deep learning models use multiple neural network layers for representation.",
        "Backpropagation computes gradients to update neural network weights.",
        "Gradient descent optimizes weights and reduces training loss in models.",
        "Convolutional neural networks extract spatial features from images.",
        "Recurrent neural networks process sequential data and text embeddings.",
        "Transformers learn contextual word embeddings with self attention layers.",
        "Activation functions introduce non linearity into neural network layers.",
        # Topic 2: Machine Learning & Data Science
        "Supervised learning trains regression and classification models on labeled data.",
        "Decision trees split features to classify samples accurately.",
        "Linear regression predicts continuous target values from input features.",
        "K means clustering groups unlabeled data points into clusters.",
        "Feature scaling improves clustering and regression model convergence.",
        "Cross validation evaluates machine learning model generalization performance.",
        "Principal component analysis reduces high dimensional data for visualization.",
        # Topic 3: Fruits & Nutrition
        "Apples and bananas are sweet fruits rich in dietary fiber.",
        "Oranges and lemons are citrus fruits containing vitamin c.",
        "Mangoes and pineapples are tropical sweet fruits grown in warm climates.",
        "Fresh apples bananas and oranges make a healthy fruit salad.",
        "Citrus fruits like oranges provide essential vitamins and antioxidants.",
        # Topic 4: Animals & Nature
        "Lions and tigers are wild predators living in forests and grasslands.",
        "Elephants and giraffes are large herbivores roaming African savannas.",
        "Eagles and hawks are birds flying high above mountain forests.",
        "Wolves and foxes hunt together across dense northern forests.",
        "Dolphins and whales are marine mammals swimming through deep oceans.",
    ]


def preprocess_corpus(corpus: list[str]) -> list[list[str]]:
    """Lowercase, strip punctuation, tokenize, and remove stopwords."""
    tokenized_docs: list[list[str]] = []
    for doc in corpus:
        tokens = re.findall(r"[a-z]+", doc.lower())
        filtered = [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]
        if filtered:
            tokenized_docs.append(filtered)
    return tokenized_docs


def build_vocabulary(tokenized_docs: list[list[str]]) -> tuple[dict[str, int], dict[int, str], Counter]:
    """Create word-to-index, index-to-word mappings, and token frequency counts."""
    counts = Counter(tok for doc in tokenized_docs for tok in doc)
    vocab = sorted(counts.keys())
    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for word, idx in word2idx.items()}
    return word2idx, idx2word, counts


def generate_skipgram_pairs(
    tokenized_docs: list[list[str]], word2idx: dict[str, int], window_size: int = 2
) -> list[tuple[int, int]]:
    """Build (center_word_idx, context_word_idx) training pairs."""
    pairs: list[tuple[int, int]] = []
    for doc in tokenized_docs:
        indices = [word2idx[w] for w in doc]
        for center_pos, center_idx in enumerate(indices):
            start = max(0, center_pos - window_size)
            end = min(len(indices), center_pos + window_size + 1)
            for ctx_pos in range(start, end):
                if ctx_pos != center_pos:
                    pairs.append((center_idx, indices[ctx_pos]))
    return pairs


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for 1D vector."""
    shifted = logits - np.max(logits)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


class SkipGramWord2Vec:
    """Two-layer neural network for Skip-Gram word embeddings."""

    def __init__(self, vocab_size: int, embedding_dim: int = 20, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        # W1: input-to-hidden embedding matrix (V x D)
        self.W1 = rng.normal(0.0, 0.1, size=(vocab_size, embedding_dim))
        # W2: hidden-to-output context matrix (D x V)
        self.W2 = rng.normal(0.0, 0.1, size=(embedding_dim, vocab_size))

    def train(
        self, pairs: list[tuple[int, int]], epochs: int = 200, learning_rate: float = 0.05, seed: int = 42
    ) -> list[float]:
        """Train Skip-Gram model using stochastic gradient descent."""
        rng = np.random.default_rng(seed)
        loss_history: list[float] = []
        pairs_arr = np.array(pairs, dtype=int)

        for epoch in range(1, epochs + 1):
            rng.shuffle(pairs_arr)
            total_loss = 0.0
            lr = learning_rate * max(0.2, 1.0 - (epoch / (epochs * 1.25)))

            for center_idx, context_idx in pairs_arr:
                # Forward pass: one-hot lookup in W1 -> hidden vector h
                h = self.W1[center_idx]  # shape (D,)
                logits = h @ self.W2     # shape (V,)
                probs = softmax(logits)  # shape (V,)

                # Cross-entropy loss for target context word
                total_loss += -float(np.log(probs[context_idx] + 1e-12))

                # Backward pass
                error = probs.copy()
                error[context_idx] -= 1.0  # dL/d(logits), shape (V,)

                grad_W2 = np.outer(h, error)       # shape (D, V)
                grad_h = self.W2 @ error           # shape (D,)

                self.W2 -= lr * grad_W2
                self.W1[center_idx] -= lr * grad_h

            avg_loss = total_loss / len(pairs_arr)
            loss_history.append(avg_loss)
            if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
                print(f"  Epoch {epoch:3d}/{epochs} - Avg Cross-Entropy Loss: {avg_loss:.4f}")

        return loss_history

    def get_embeddings(self) -> np.ndarray:
        """Return learned word embedding matrix (V x D)."""
        return self.W1.copy()


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def find_most_similar(
    query_word: str,
    embeddings: np.ndarray,
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    top_k: int = 4,
) -> list[tuple[str, float]]:
    """Find top-k most similar words to query_word using cosine similarity."""
    if query_word not in word2idx:
        return []
    q_vec = embeddings[word2idx[query_word]]
    sims: list[tuple[str, float]] = []
    for idx, word in idx2word.items():
        if word == query_word:
            continue
        sims.append((word, cosine_similarity(q_vec, embeddings[idx])))
    sims.sort(key=lambda item: item[1], reverse=True)
    return sims[:top_k]


def plot_embeddings_and_loss(
    loss_history: list[float],
    embeddings: np.ndarray,
    words_to_plot: list[str],
    word2idx: dict[str, int],
    output_path: Path,
) -> None:
    """Plot training loss curve and 2D PCA visualization of word embeddings."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left: Training loss curve
    axes[0].plot(range(1, len(loss_history) + 1), loss_history, color="royalblue", linewidth=2.0)
    axes[0].set_title("Skip-Gram Neural Network Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Average Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)

    # Right: 2D PCA projection of selected embeddings
    selected_indices = [word2idx[w] for w in words_to_plot if w in word2idx]
    selected_words = [w for w in words_to_plot if w in word2idx]
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(embeddings[selected_indices])

    axes[1].scatter(coords_2d[:, 0], coords_2d[:, 1], color="crimson", s=65, alpha=0.8)
    for word, (x, y) in zip(selected_words, coords_2d):
        axes[1].annotate(word, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9)
    axes[1].set_title("2D PCA Projection of Learned Word Embeddings")
    axes[1].set_xlabel("Principal Component 1")
    axes[1].set_ylabel("Principal Component 2")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved plot to: {output_path}")
    plt.show()


def main() -> None:
    print("=" * 70)
    print("Q6. Word Embedding Generation Using Neural Networks (Skip-Gram)")
    print("=" * 70)

    # 1 & 2. Prepare and preprocess text corpus
    corpus = get_corpus()
    tokenized_docs = preprocess_corpus(corpus)
    print(f"Documents: {len(tokenized_docs)}, Sample tokens (doc 0): {tokenized_docs[0]}")

    # 3. Generate vocabulary
    word2idx, idx2word, counts = build_vocabulary(tokenized_docs)
    vocab_size = len(word2idx)
    print(f"Vocabulary size: {vocab_size}")
    print(f"Top 8 frequent words: {counts.most_common(8)}")

    # 4 & 5. Generate Skip-gram training pairs & train 2-layer neural network
    pairs = generate_skipgram_pairs(tokenized_docs, word2idx, window_size=2)
    print(f"Generated {len(pairs)} (center, context) Skip-gram pairs.\n")

    model = SkipGramWord2Vec(vocab_size=vocab_size, embedding_dim=20, seed=42)
    print("Training Skip-Gram Neural Network:")
    loss_history = model.train(pairs, epochs=250, learning_rate=0.06, seed=42)

    # 6 & 7. Extract and display embedding vectors for selected words
    embeddings = model.get_embeddings()
    sample_words = ["neural", "learning", "regression", "oranges", "lions"]
    print("\nLearned Embedding Vectors (first 8 dimensions shown):")
    for w in sample_words:
        if w in word2idx:
            vec = np.round(embeddings[word2idx[w]][:8], 4)
            print(f"  {w:12s}: {vec}")

    # 8. Identify similar words using cosine similarity
    query_words = ["neural", "regression", "oranges", "lions", "clustering"]
    print("\nMost Similar Words (Cosine Similarity):")
    for q in query_words:
        similar = find_most_similar(q, embeddings, word2idx, idx2word, top_k=4)
        formatted = ", ".join(f"{w} ({score:.3f})" for w, score in similar)
        print(f"  {q:12s} -> {formatted}")

    # 9. Visualize embeddings using 2D PCA
    words_to_visualize = [
        "neural", "networks", "deep", "learning", "weights", "gradients", "layers",
        "regression", "classification", "clustering", "features", "models",
        "apples", "bananas", "oranges", "citrus", "fruits", "vitamin",
        "lions", "tigers", "forests", "elephants", "dolphins", "oceans",
    ]
    plot_embeddings_and_loss(
        loss_history,
        embeddings,
        words_to_visualize,
        word2idx,
        OUTPUT_DIR / "q6_word_embeddings.png",
    )


if __name__ == "__main__":
    main()
