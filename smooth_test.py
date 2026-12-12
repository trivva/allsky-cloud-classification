"""Does transductive smoothing help? Average each held-out image's log-probs with its nearest neighbours
*inside the same held-out fold* (mimics smoothing inside validation+test). Usage: python smooth_test.py tag1 tag2 ..."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

tags = sys.argv[1:]
m = pd.read_csv("folds.csv")
tr = np.where(m.split == "train")[0]
y = m.label.values[tr].astype(int)
fold = m.fold.values[tr]
E = np.load("data/cache/dino_emb.npy")[tr]
E /= np.linalg.norm(E, axis=1, keepdims=True)
O = sum(np.log(np.load(f"outputs/oof_{t}.npy") + 1e-6) for t in tags) / len(tags)
P = np.exp(O); P /= P.sum(1, keepdims=True)
print("base", round(f1_score(y, P.argmax(1), average="macro"), 4))
for k in (3, 5, 10):
    for th in (0.0, 0.97, 0.98):
        for alpha in (0.5, 1.0, 2.0):
            Q = P.copy()
            for f in range(5):
                i = np.where(fold == f)[0]
                s = E[i] @ E[i].T
                np.fill_diagonal(s, -1)
                nb = np.argsort(-s, 1)[:, :k]
                for r in range(len(i)):
                    w = np.array([s[r, j] if s[r, j] > th else 0 for j in nb[r]])
                    if w.sum() > 0:
                        Q[i[r]] = P[i[r]] + alpha * (w[:, None] * P[i[nb[r]]]).sum(0) / w.sum()
            print(f"k={k} th={th} alpha={alpha}: {f1_score(y, Q.argmax(1), average='macro'):.4f}")
