"""Core math utilities: softmax, cross-entropy, one-hot encoding, data loading."""

import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

def softmax(logits):
    """Numerically stable softmax: subtract row-max before exp."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)

def cross_entropy(probs, y_onehot):
    """Mean cross-entropy loss = average negative log-likelihood."""
    n = probs.shape[0]
    # clip to avoid log(0)
    log_p = np.log(np.clip(probs, 1e-15, 1.0))
    return -np.sum(y_onehot * log_p) / n

def one_hot(y, k):
    """Convert integer labels to one-hot matrix."""
    n = len(y)
    mat = np.zeros((n, k))
    mat[np.arange(n), y] = 1.0
    return mat

def accuracy(probs, y):
    """Classification accuracy from probability matrix."""
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)

def l2_penalty(model):
    """Half the sum of squared Frobenius norms for weight matrices (not biases).

    Returns (1/2) * sum_W ||W||_F^2  so that the total regularised loss is
        CE + lambda * l2_penalty(model)
    and its gradient w.r.t. W equals  lambda * W, matching the gradient code
    in models.py.
    """
    total = 0.0
    for name, param in model.parameters().items():
        if name.startswith("W"):
            total += 0.5 * np.sum(param ** 2)
    return total

def load_synthetic(name):
    """Load a synthetic dataset (linear_gaussian or moons)."""
    data = np.load(DATA_DIR / f"{name}.npz")
    return (data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            data["X_test"], data["y_test"])

def load_digits():
    """Load digits dataset with the fixed train/val/test split."""
    digits = np.load(DATA_DIR / "digits_data.npz")
    splits = np.load(DATA_DIR / "digits_split_indices.npz")
    X, y = digits["X"], digits["y"]
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    return X[tr], y[tr], X[va], y[va], X[te], y[te]