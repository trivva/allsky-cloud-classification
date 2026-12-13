"""Statistical analysis of the validation: leakage, noise, selection bias, diversification.

Runs on the saved out-of-fold predictions (outputs/oof_*.npy) and folds.csv. No GPU, no retraining.
Part 1 (leakage) also needs data/cache/dino_emb.npy, made by prep.py from the dataset; it is skipped if missing.

Usage (from the repo root): python analysis/quant_analysis.py
Writes figures/*.png and analysis/results.md
"""
import itertools, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

rng = np.random.default_rng(0)
B = 2000  # bootstrap resamples
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
os.makedirs("figures", exist_ok=True)
out = []


def say(s=""):
    print(s)
    out.append(s)


m = pd.read_csv("folds.csv")
tr = np.where(m.split == "train")[0]
y = m.label.values[tr].astype(int)
fold = m.fold.values[tr]
grp = m.group.values[tr]
N = len(y)

NAMES = {"dino_lr": "Baseline (frozen DINOv2 + LR)", "cnx_s384": "ConvNeXt-S", "dinov2_b448": "DINOv2-B",
         "dinov2_b448_pl": "DINOv2-B + pseudo-labels", "eva02_b448": "EVA-02-B seed 0",
         "eva02_b448_s1": "EVA-02-B seed 1", "eva02_b448_pl": "EVA-02-B + pseudo-labels"}
TAGS = list(NAMES)
LP = {t: np.log(np.load(f"outputs/oof_{t}.npy") + 1e-6) for t in TAGS}
BEST = ("eva02_b448_s1", "dinov2_b448_pl", "cnx_s384")
SUB07 = ("eva02_b448", "eva02_b448_s1", "dinov2_b448", "dino_lr")
SUB09 = ("eva02_b448_pl", "cnx_s384", "dino_lr")


def pred(tags):
    return (sum(LP[t] for t in tags) / len(tags)).argmax(1)


def mf1(yt, p):
    return f1_score(yt, p, labels=range(7), average="macro", zero_division=0)


# ---------------------------------------------------------------- 1. leakage
say("## 1. Leakage: near-duplicate frames")
ef = "data/cache/dino_emb.npy"
if os.path.exists(ef):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    E = np.load(ef)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    S = En @ En.T
    iu = np.triu_indices(len(S), 1)
    sp = m.split.values
    share = m.split.value_counts(normalize=True)
    chance = (share ** 2).sum()
    ths = np.array([0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.993, 0.995])
    rates, counts = [], []
    for th in ths:
        k = S[iu] > th
        rates.append((sp[iu[0][k]] == sp[iu[1][k]]).mean())
        counts.append(int(k.sum()))
    for th, r, c in zip(ths, rates, counts):
        say(f"- pairs with cosine similarity > {th}: {c}, in the same official split {r:.1%} (chance {chance:.1%})")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(ths, np.array(rates) * 100, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=2)
    ax.axhline(chance * 100, color=GRAY, lw=1.5, ls="--")
    ax.text(ths[-1], chance * 100 + 0.8, f"chance {chance:.0%}", color=INK2, va="bottom", ha="right")
    for th, r, c in zip(ths, rates, counts):
        ax.annotate(f"{c}", (th, r * 100), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("Cosine similarity threshold (number of image pairs above it shown at each point)")
    ax.set_ylabel("Pairs in the same split (%)")
    ax.set_title("The closer two frames are, the more likely they share a split", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig("figures/q1_leakage.png", dpi=150)
    plt.close(fig)
    Etr = E[tr]

    def cv(folds):
        p = np.zeros(N, int)
        for f in range(5):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
            clf.fit(Etr[folds != f], y[folds != f])
            p[folds == f] = clf.predict(Etr[folds == f])
        return mf1(y, p)

    g_score = cv(fold)
    r_scores = []
    for seed in range(5):
        rf = np.zeros(N, int)
        for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(Etr, y)):
            rf[va] = f
        r_scores.append(cv(rf))
    r_scores = np.array(r_scores)
    say(f"- baseline macro-F1, grouped folds: {g_score:.3f}")
    say(f"- baseline macro-F1, random folds (5 seeds): {r_scores.mean():.3f} (range {r_scores.min():.3f} to {r_scores.max():.3f})")
    say(f"- difference random minus grouped: {r_scores.mean() - g_score:+.3f}")
else:
    say("- skipped: data/cache/dino_emb.npy not found (run prep.py on the dataset)")

# ---------------------------------------------------------------- 2. bootstrap CIs (cluster bootstrap)
say("\n## 2. Uncertainty: cluster bootstrap over near-duplicate groups")
ug = np.unique(grp)
members = {g: np.where(grp == g)[0] for g in ug}
boot_idx = [np.concatenate([members[g] for g in rng.choice(ug, len(ug))]) for _ in range(B)]
models = [(NAMES[t], (t,)) for t in TAGS] + [("Blend sub_07", SUB07), ("Blend sub_09", SUB09), ("Best blend", BEST)]
P = {name: pred(tags) for name, tags in models}
ci = {}
for name, _ in models:
    s = np.array([mf1(y[i], P[name][i]) for i in boot_idx])
    ci[name] = (mf1(y, P[name]), *np.percentile(s, [2.5, 97.5]))
    say(f"- {name:32s} {ci[name][0]:.3f}  95% CI {ci[name][1]:.3f} to {ci[name][2]:.3f}")


def paired(a, b):
    d = np.array([mf1(y[i], P[a][i]) - mf1(y[i], P[b][i]) for i in boot_idx])
    return mf1(y, P[a]) - mf1(y, P[b]), *np.percentile(d, [2.5, 97.5]), (d > 0).mean()


say("\nPaired differences (same resamples for both models):")
for a, b in (("Best blend", "EVA-02-B seed 1"), ("Best blend", "Blend sub_07"), ("Best blend", "Blend sub_09"),
             ("EVA-02-B seed 1", "EVA-02-B seed 0"), ("DINOv2-B + pseudo-labels", "DINOv2-B")):
    d, lo, hi, pp = paired(a, b)
    say(f"- {a} minus {b}: {d:+.3f}, 95% CI {lo:+.3f} to {hi:+.3f}, P(diff > 0) = {pp:.2f}")

order = sorted(ci, key=lambda k: ci[k][0])
fig, ax = plt.subplots(figsize=(7, 4.2))
for i, k in enumerate(order):
    c = BLUE if k.startswith(("Blend", "Best")) else GRAY
    ax.plot([ci[k][1], ci[k][2]], [i, i], color=c, lw=2, solid_capstyle="round")
    ax.plot(ci[k][0], i, "o", color=c, ms=8, mec="white", mew=2)
ax.set_yticks(range(len(order)), order)
ax.set_xlabel("Out-of-fold macro-F1 with 95% cluster-bootstrap interval")
ax.set_title("Blending helps; the blends themselves are tied", loc="left", color=INK)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig("figures/q2_bootstrap_ci.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3. leaderboard noise
say("\n## 3. How noisy is a 175-image leaderboard?")
n_lb = 175
sims = {}
for name in ("Best blend", "Blend sub_09"):
    s = []
    for _ in range(B):
        idx = []
        for g in rng.permutation(ug):  # whole near-duplicate groups, like the organisers' time blocks
            idx.extend(members[g])
            if len(idx) >= n_lb:
                break
        idx = np.array(idx[:n_lb])
        s.append(mf1(y[idx], P[name][idx]))
    sims[name] = np.array(s)
    q = np.percentile(sims[name], [5, 50, 95])
    say(f"- {name}: simulated 175-image macro-F1 median {q[1]:.3f}, std {sims[name].std():.3f}, 90% range {q[0]:.3f} to {q[2]:.3f}")
TEST = 0.9079  # final score on the 177 hidden test images
for name in ("Best blend", "Blend sub_09"):
    say(f"- final test score {TEST:.3f} vs simulated {name}: {(sims[name] <= TEST).mean():.1%} of draws score this low or lower")
flip = []
for _ in range(500):
    idx = rng.choice(N, n_lb, replace=False)
    p = P["Best blend"][idx].copy()
    base = mf1(y[idx], p)
    j = rng.integers(n_lb)
    p[j] = (p[j] + 1 + rng.integers(6)) % 7
    flip.append(abs(mf1(y[idx], p) - base))
flip = np.array(flip)
say(f"- changing one prediction moves 175-image macro-F1 by {np.median(flip):.3f} (median), up to {flip.max():.3f}")
lb = pd.DataFrame({"sub": ["sub_01", "sub_02", "sub_03", "sub_04", "sub_05", "sub_06", "sub_07", "sub_09", "sub_10", "sub_11"],
                   "oof": [0.914, 0.923, 0.933, 0.936, 0.936, np.nan, 0.942, 0.940, 0.941, 0.944],
                   "lb": [0.930, 0.9627, 0.9470, 0.9636, 0.9470, 0.9613, 0.9575, 0.9692, 0.9617, 0.9575]})
v = lb.dropna()
rho = v.oof.rank().corr(v.lb.rank())
say(f"- rank correlation between out-of-fold and leaderboard over {len(v)} uploads: {rho:.2f}; without the weak first upload: "
    f"{v.oof[1:].rank().corr(v.lb[1:].rank()):.2f}")

fig, ax = plt.subplots(figsize=(7, 3.4))
s = sims["Blend sub_09"]
ax.hist(s, bins=np.arange(0.84, 1.0, 0.005), color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.8)
ax.axvline(mf1(y, P["Blend sub_09"]), color=INK, lw=1.5, ls="--")
ax.axvline(0.9692, color=ORANGE, lw=2)
ax.axvline(TEST, color=AQUA, lw=2)
yl = ax.get_ylim()[1]
ax.text(TEST - 0.002, yl * 0.92, f"final test\n{TEST:.3f}", ha="right", va="top", color=INK)
ax.text(mf1(y, P["Blend sub_09"]) - 0.002, yl * 0.92, "out-of-fold\n0.940", ha="right", va="top", color=INK)
ax.text(0.9692 + 0.002, yl * 0.92, "its leaderboard\nscore 0.969", ha="left", va="top", color=INK)
ax.set_xlabel("sub_09 macro-F1 on simulated 175-image leaderboards (resampled out-of-fold predictions)")
ax.set_ylabel("Samples")
ax.set_title("Leaderboard and test scores are single draws from a wide distribution", loc="left", color=INK)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig("figures/q3_leaderboard_noise.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 4. selection bias
say("\n## 4. Selection bias: picking the best of many blends")
subsets = [c for r in range(1, len(TAGS) + 1) for c in itertools.combinations(TAGS, r)]
Pall = np.stack([pred(c) for c in subsets])
scores = np.array([mf1(y, p) for p in Pall])
say(f"- {len(subsets)} equal-weight blends of the 7 models: median {np.median(scores):.3f}, best {scores.max():.3f} "
    f"({' + '.join(subsets[scores.argmax()])})")
nested = np.zeros(N, int)
picked = []
for f in range(5):
    tr_f = fold != f
    k = int(np.argmax([mf1(y[tr_f], p[tr_f]) for p in Pall]))
    picked.append(" + ".join(subsets[k]))
    nested[~tr_f] = Pall[k][~tr_f]
ns = mf1(y, nested)
say(f"- nested estimate (choose the blend on 4 folds, score it on the 5th): {ns:.3f}")
say(f"- optimism of the in-sample best: {scores.max() - ns:+.3f}")
say(f"- blends chosen in the 5 outer folds: {len(set(picked))} different ones")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(scores, bins=np.arange(0.91, 0.95, 0.002), color=GRAY, edgecolor="white", linewidth=0.8)
ax.axvline(scores.max(), color=ORANGE, lw=2)
ax.axvline(ns, color=BLUE, lw=2)
yl = ax.get_ylim()[1]
ax.text(scores.max() + 0.0005, yl * 0.95, f"best in-sample\n{scores.max():.3f}", va="top", color=INK)
ax.text(ns - 0.0005, yl * 0.95, f"nested estimate\n{ns:.3f}", ha="right", va="top", color=INK)
ax.set_xlabel(f"Out-of-fold macro-F1 of all {len(subsets)} equal-weight blends")
ax.set_ylabel("Blends")
ax.set_title("Choosing the best of 127 blends: how much is luck?", loc="left", color=INK)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig("figures/q4_selection_bias.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 5. diversification
say("\n## 5. Why blending works: error correlation")
short = {"dino_lr": "Baseline", "cnx_s384": "ConvNeXt", "dinov2_b448": "DINOv2", "dinov2_b448_pl": "DINOv2 PL",
         "eva02_b448": "EVA s0", "eva02_b448_s1": "EVA s1", "eva02_b448_pl": "EVA PL"}
err = np.stack([(LP[t].argmax(1) != y).astype(float) for t in TAGS])
C = np.corrcoef(err)
iu7 = np.triu_indices(7, 1)
say(f"- correlation of error indicators between models: mean {C[iu7].mean():.2f}, range {C[iu7].min():.2f} to {C[iu7].max():.2f}")
for a, b in (("eva02_b448", "eva02_b448_s1"), ("eva02_b448_s1", "cnx_s384"), ("eva02_b448_s1", "dino_lr")):
    say(f"  - {short[a]} vs {short[b]}: {C[TAGS.index(a), TAGS.index(b)]:.2f}")
e_best = [err[TAGS.index(t)].sum() for t in BEST]
say(f"- errors: {', '.join(f'{short[t]} {int(e)}' for t, e in zip(BEST, e_best))}; best blend {int((P['Best blend'] != y).sum())}")
both = int(((err[TAGS.index('eva02_b448_s1')] == 1) & (err[TAGS.index('cnx_s384')] == 1)).sum())
say(f"- EVA s1 and ConvNeXt are wrong on the same image only {both} times")
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
lab = [short[t] for t in TAGS]
ax.set_xticks(range(7), lab, rotation=45, ha="right")
ax.set_yticks(range(7), lab)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if C[i, j] > 0.6 else INK)
ax.grid(False)
ax.set_title("Error correlation between models", loc="left", color=INK)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig("figures/q5_error_correlation.png", dpi=150)
plt.close(fig)

with open("analysis/results.md", "w") as fh:
    fh.write("# Output of analysis/quant_analysis.py\n\n" + "\n".join(out) + "\n")
print("\nwrote analysis/results.md and figures/q*.png")
