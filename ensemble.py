"""Blend saved OOF/test probabilities. Usage: python ensemble.py <sub_name> tag1 tag2 ... [--w 1,2,1] [--nobias]

Equal (or given) weights on log-probabilities, then per-class additive bias tuned for macro-F1.
The bias gain is reported honestly (fit on 4 folds, scored on the 5th) before fitting on all OOF.
Writes outputs/<sub_name>.csv and outputs/cm_<sub_name>.png
"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

args = sys.argv[1:]
nobias = "--nobias" in args
args = [x for x in args if x != "--nobias"]
w = None
if "--w" in args:
    i = args.index("--w")
    w = [float(x) for x in args[i + 1].split(",")]
    args = args[:i] + args[i + 2:]
name, tags = args[0], args[1:]
w = np.array(w if w else [1.0] * len(tags))
w = w / w.sum()

m = pd.read_csv("folds.csv")
tr = np.where(m.split == "train")[0]
te = np.where(m.split != "train")[0]
y = m.label.values[tr].astype(int)
fold = m.fold.values[tr]
classes = ["Clear", "Cb/Ns", "Cu", "Sc/As", "St", "Cs/Ci", "Ac/Cc"]


def blend(kind):
    return sum(wi * np.log(np.load(f"outputs/{kind}_{t}.npy") + 1e-6) for wi, t in zip(w, tags))


def mf1(lp, b=0):
    return f1_score(y[: len(lp)] if len(lp) == len(y) else None, (lp + b).argmax(1), average="macro")


def fit_bias(lp, yy, iters=3):
    b = np.zeros(7)
    best = f1_score(yy, lp.argmax(1), average="macro")
    for _ in range(iters):
        for c in range(7):
            for d in np.linspace(-1.5, 1.5, 31):
                bb = b.copy()
                bb[c] = d
                s = f1_score(yy, (lp + bb).argmax(1), average="macro")
                if s > best + 1e-9:
                    best, b = s, bb
    return b


for t in tags:
    print(f"{t:>16s}  OOF macro-F1 {f1_score(y, np.load(f'outputs/oof_{t}.npy').argmax(1), average='macro'):.4f}")
O, T = blend("oof"), blend("test")
base = f1_score(y, O.argmax(1), average="macro")
print(f"blend {dict(zip(tags, np.round(w, 2)))}: OOF macro-F1 {base:.4f}  acc {(O.argmax(1) == y).mean():.4f}")

b = np.zeros(7)
if not nobias:
    pred = np.zeros(len(y), int)
    for f in range(5):
        bf = fit_bias(O[fold != f], y[fold != f])
        pred[fold == f] = (O[fold == f] + bf).argmax(1)
    honest = f1_score(y, pred, average="macro")
    print(f"bias tuning, honest nested estimate: {honest:.4f} (gain {honest - base:+.4f})")
    if honest > base + 0.002:
        b = fit_bias(O, y)
        print("bias applied:", np.round(b, 2), "in-sample", round(f1_score(y, (O + b).argmax(1), average="macro"), 4))
    else:
        print("bias not applied (no reliable gain)")

p = (O + b).argmax(1)
print("per-class F1", dict(zip(classes, np.round(f1_score(y, p, average=None), 3))))
cm = confusion_matrix(y, p)
print(cm)
sub = pd.DataFrame({"image_id": m.image_id.values[te], "prediction": (T + b).argmax(1)})
sub.to_csv(f"outputs/{name}.csv", index=False)
print(f"wrote outputs/{name}.csv", sub.prediction.value_counts().sort_index().to_dict())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
plt.figure(figsize=(7, 6))
sns.heatmap(cm / cm.sum(1, keepdims=True), annot=cm, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, cbar=False)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{name}: OOF macro-F1 {f1_score(y, p, average='macro'):.3f}")
plt.tight_layout(); plt.savefig(f"outputs/cm_{name}.png", dpi=130)
