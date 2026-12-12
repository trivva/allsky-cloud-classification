"""Quick preprocessing ablation: frozen DINOv2 features + logistic regression on the fixed grouped folds."""
import numpy as np, pandas as pd, torch, timm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

dev = "cuda"
m = pd.read_csv("folds.csv")
X = np.load("data/cache/img448.npy")
tr = np.where(m.split == "train")[0]
y = m.label.values[tr].astype(int)
fold = m.fold.values[tr]
Xt = torch.from_numpy(X[tr])
S = X.shape[1]
yy, xx = np.mgrid[:S, :S]
r = np.sqrt((yy - (S - 1) / 2) ** 2 + (xx - (S - 1) / 2) ** 2) / (S / 2)
disk = torch.from_numpy(X[:100].max(axis=(0, 3)) > 0).to(dev)[None, None].float()
inner = torch.from_numpy(r < 0.9).to(dev)[None, None].float() * disk
n = disk.sum()


def dmean(x, keep_c=True):
    d = (2, 3) if keep_c else (1, 2, 3)
    return (x * disk).sum(d, keepdim=True) / (n * (1 if keep_c else 3))


def raw(x): return x
def meanfill(x): return x * disk + dmean(x) * (1 - disk)
def horizon10(x): return x * inner
def horizon10_meanfill(x): return x * inner + dmean(x) * (1 - inner)
def gray(x): return ((0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]) * disk).expand(-1, 3, -1, -1)
def colorbal(x): return (x * dmean(x, False) / dmean(x).clamp(min=1)).clamp(0, 255) * disk
def bcnorm(x):
    mu = dmean(x, False)
    sd = ((((x - mu) ** 2) * disk).sum((1, 2, 3), keepdim=True) / (n * 3)).sqrt().clamp(min=1)
    return ((x - mu) / sd * 50 + 128).clamp(0, 255) * disk


model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=S).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255

feats = {}
for fn in (raw, meanfill, horizon10, horizon10_meanfill, bcnorm, colorbal, gray):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(Xt), 32):
            x = (fn(Xt[i:i + 32].to(dev).permute(0, 3, 1, 2).float()) - mean) / std
            f = 0
            for v in (x, x.flip(3)):
                tok = model.forward_features(v).float()
                f = f + torch.cat([tok[:, 0], tok[:, 1:].mean(1)], 1)
            out.append((f / 2).cpu().numpy())
    E = np.concatenate(out)
    feats[fn.__name__] = E
    res = []
    for C in (0.01, 0.03):
        oof = np.zeros((len(tr), 7))
        for k in range(5):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
            clf.fit(E[fold != k], y[fold != k])
            oof[fold == k] = clf.predict_proba(E[fold == k])
        res.append(f1_score(y, oof.argmax(1), average="macro"))
        pc = f1_score(y, oof.argmax(1), average=None)
    print(f"{fn.__name__:>20s}  macro-F1 C=0.01 {res[0]:.4f} | C=0.03 {res[1]:.4f} | per-class(C=.03) {np.round(pc, 3)}", flush=True)
