"""Pseudo-labels for the unlabelled validation + test images.

Blends the four first-round models (equal weights on log-probabilities) and keeps every image
whose top class has probability >= 0.8. This reproduces outputs/pseudo_v1.npz (314 of 352 images).
train.py --extra outputs/pseudo_v1.npz then adds them to the training set of every fold.

Usage: python pseudo_label.py
"""
import numpy as np, pandas as pd

TAGS = ["dino_lr", "cnx_s384", "dinov2_b448", "eva02_b448"]
THRESHOLD = 0.8

m = pd.read_csv("folds.csv")
te = np.where(m.split != "train")[0]  # row indices of validation + test images, manifest order

T = sum(np.log(np.load(f"outputs/test_{t}.npy") + 1e-6) for t in TAGS) / len(TAGS)
P = np.exp(T)
P /= P.sum(1, keepdims=True)
keep = P.max(1) >= THRESHOLD

np.savez("outputs/pseudo_v1.npz", idx=te[keep], label=P.argmax(1)[keep])
print(f"kept {keep.sum()} of {len(te)} unlabelled images at confidence >= {THRESHOLD}")
print("pseudo-label counts per class:", np.bincount(P.argmax(1)[keep], minlength=7).tolist())
