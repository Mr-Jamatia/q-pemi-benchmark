# src/experiments/run_smoke.py
"""
CI-safe smoke runner for the Q-PEMI benchmark repo.
Runs a lightweight, deterministic proxy encoder on sklearn digits
so the GitHub Actions workflow can validate imports and pipeline basics.
Invoke as a module in CI:
  python -m src.experiments.run_smoke
"""
import sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---- simple proxy encoder (no qiskit) ----
def _normalize_vec(vec):
    v = np.asarray(vec, dtype=float)
    mn, mx = v.min(), v.max()
    if mx - mn < 1e-12:
        return np.zeros_like(v)
    return (v - mn) / (mx - mn)

def _block_average(vec, out_dim):
    arr = np.asarray(vec, dtype=float)
    blocks = np.array_split(arr, out_dim)
    return np.array([float(np.mean(b)) for b in blocks])

def angle_encode_proxy(patch_vector, n_qubits=4):
    arr = _normalize_vec(patch_vector)
    blocks = np.array_split(arr, n_qubits)
    angles = [float(np.mean(b) * np.pi) for b in blocks]
    return np.array([np.cos(a) for a in angles])

# ---- patch extraction for 8x8 digits -> 4x4 patches ----
def extract_patches(image, patch_size=4):
    H = image.shape[0]
    patches = []
    for i in range(0, H, patch_size):
        for j in range(0, H, patch_size):
            p = image[i:i+patch_size, j:j+patch_size].reshape(-1)
            patches.append(p)
    return np.stack(patches)

def image_to_embedding_proxy(image, encoder_fn, n_qubits=4):
    patches = extract_patches(image, patch_size=4)
    parts = [encoder_fn(p, n_qubits=n_qubits) for p in patches]
    return np.concatenate(parts)

def main():
    ds = load_digits()
    X = ds.images
    y = ds.target
    # restrict to classes 4 and 9 if present
    mask = (y == 4) | (y == 9)
    if mask.sum() < 10:
        # fall back to first 200 samples if digits selection small
        X_use = X[:200]
        y_use = y[:200]
    else:
        X_use = X[mask]
        y_use = (y[mask] == 9).astype(int)

    # compute embeddings using angle proxy for a small subset
    embeddings = []
    nmax = min(200, len(X_use))
    for img in X_use[:nmax]:
        emb = image_to_embedding_proxy(img, angle_encode_proxy, n_qubits=4)
        embeddings.append(emb)
    X_emb = np.stack(embeddings)

    # quick train/test split
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_emb, y_use[:X_emb.shape[0]], test_size=0.2, random_state=42, stratify=y_use[:X_emb.shape[0]]
        )
    except Exception:
        # fallback to non-stratified if insufficient class balance
        X_tr, X_te, y_tr, y_te = train_test_split(X_emb, y_use[:X_emb.shape[0]], test_size=0.2, random_state=42)

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    print("SMOKE: Angle-proxy embedding shape:", X_emb.shape)
    print(f"SMOKE: Logistic regression accuracy (proxy embeddings): {acc:.4f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
