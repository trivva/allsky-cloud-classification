# All-sky cloud classification: getting an honest score from small, noisy data

**TU Berlin Machine Learning Hackathon, 12 December 2026 · 1st place (LightningChart data-visualisation prize) · 2nd place (main challenge)**

The task: sort 1,733 fisheye sky photos into 7 cloud types, in 5 hours. Cloud type tells a grid operator how much solar power to expect and how fast it will change.

The model part was the easy half. The hard half was statistical: only 1,381 labelled images, very unbalanced classes, near-identical frames everywhere, and a live leaderboard scored on just 175 images. I built and ran the whole pipeline locally on one RTX 5070 Ti. This README explains how I got to **96.92%** on the leaderboard, why the final score on new data was **90.79%**, and why I saw that coming.

## Three scores, three meanings

| Score | Data | What it is for | Result |
|---|---|---|---|
| **Cross-validation (out-of-fold)** | 1,381 labelled images, 5 grouped folds | Choosing models | **0.944** macro-F1, 95% CI 0.928–0.957 |
| **Validation leaderboard** | 175 hidden images, live during the event | Feedback only | **96.92%** (my best upload) |
| **Final test** | 177 hidden images, never shown during the event | The real out-of-sample check | **90.79%** |

The leaderboard is not the result. With 175 images, one changed prediction moves macro-F1 by about 0.6 points (up to 3). Cross-validation was my estimate, and the test set was the only truly new data.

## How I got to 96.92%

| Time | Step | Cross-validation | Leaderboard |
|---|---|:-:|:-:|
| First hour | Leakage check, grouped folds, frozen DINOv2 + logistic regression | 0.914 | 93.0% |
| + ConvNeXt-Small fine-tuned at 384 px | Blend with the baseline | 0.923 | 96.27% |
| + EVA-02 and DINOv2 fine-tuned at 448 px | 4-model blend | 0.936 | 96.36% |
| + pseudo-labels | EVA-02 retrained on 314 confidently labelled unlabelled images, blended with ConvNeXt and the baseline | 0.940 | **96.92%** |
| Last runs | Second EVA-02 seed, DINOv2 with pseudo-labels | **0.944** | 95.75–96.17% |

The methodology, in order:

1. **Look at the data first.** 769×769 RGBA images, already masked to the sky disk. Seven classes, from 491 training images (stratocumulus/altostratus) down to 60 (altocumulus/cirrocumulus). The metric is macro-F1, so the rare classes count as much as the common ones.
2. **Check for leakage before training anything.** The camera shoots in sequence, so many frames are near-copies of each other (section 1). I grouped near-duplicates and built one stratified, grouped 5-fold split ([`folds.csv`](folds.csv)) that every model reuses.
3. **Get a baseline within the first hour.** Frozen DINOv2-Base features + logistic regression: 0.914.
4. **Fine-tune strong backbones without wasting the GPU** ([`train.py`](train.py)). All images are decoded once and cached in memory; augmentation runs on the GPU. Only physically valid augmentations: rotation at any angle and flips, since a sky dome has no "up". No colour jitter, because the red-to-blue ratio is what separates cloud from sky. AdamW with layer-wise learning-rate decay, cosine schedule, EMA weights, bf16, label smoothing 0.1, class weights ∝ 1/√frequency. Fixed 15 epochs and the last epoch kept, so no epoch is picked on validation data. Predictions averaged over 8 rotated and flipped views.
5. **Blend** ([`ensemble.py`](ensemble.py)): equal-weight average of log-probabilities.
6. **Pseudo-label** ([`pseudo_label.py`](pseudo_label.py)): the 4-model blend labels the unlabelled images it is at least 80% sure of (314 of 352), and I retrained EVA-02 and DINOv2 with them added.
7. **Keep running experiments in the background.** Training queues ([`queue.ps1`](queue.ps1), [`queue2.ps1`](queue2.ps1), [`queue3.ps1`](queue3.ps1)) kept the GPU busy while I tested ideas on frozen features.

## Why the final score on new data was 90.79%

**The 96.92% was the luckiest of many noisy draws.** Each upload is one draw of a 175-image sample. My blends were all around 0.94 in cross-validation, and I uploaded about ten of them. The best of ten noisy draws is biased upwards: the winner's curse. It doesn't measure the model; it measures the model plus the luckiest noise.

**Simulation.** I drew 175-image samples (whole near-duplicate groups, like the organisers' time blocks) from my out-of-fold predictions, 2,000 times. The same blend scores anywhere from 0.90 to 0.97 (90% interval), with a standard deviation of 2.3 points. 96.92% sits in the upper tail; 90.79% sits at about the 10th percentile.

<p align="center"><img src="figures/q3_leaderboard_noise.png" width="85%" alt="Distribution of simulated 175-image scores for the sub_09 blend, with its leaderboard score and the final test score"></p>

**The leaderboard order didn't follow cross-validation.** Over my uploads, the rank correlation between cross-validation and leaderboard was 0.29, and about zero without the weak first upload. My best cross-validation blend got one of the lowest leaderboard scores:

| Upload | Cross-validation | Leaderboard |
|---|:-:|:-:|
| `sub_01` frozen baseline | 0.914 | 93.0% |
| `sub_02` ConvNeXt + baseline | 0.923 | 96.27% |
| `sub_04` EVA-02 + DINOv2 + ConvNeXt + baseline | 0.936 | 96.36% |
| `sub_07` 2 × EVA-02 + DINOv2 + baseline | 0.942 | 95.75% |
| `sub_09` EVA-02 pseudo-labels + ConvNeXt + baseline | 0.940 | **96.92%** |
| `sub_10` EVA-02 + DINOv2, both with pseudo-labels | 0.941 | 96.17% |
| `sub_11` EVA-02 seed 1 + DINOv2 pseudo-labels + ConvNeXt | **0.944** | 95.75% |

**The test images were taken on other days.** The organisers split the data by time blocks (section 1), so the test set holds different weather situations than the training set. Some drop below cross-validation is expected for that reason alone.

**Why I wasn't surprised.** I never chose models by the leaderboard. I chose them by cross-validation, which carries no leaderboard luck. The final ranking takes the best test score among the ten most recent uploads, so I spent the last uploads on a set of strong but different blends rather than one final guess.

## The statistical analysis

Everything below comes from [`analysis/quant_analysis.py`](analysis/quant_analysis.py), which runs on the saved predictions in about a minute on a CPU. Its full output is in [`analysis/results.md`](analysis/results.md).

### 1. Leakage: near-duplicate frames

The images carry no timestamps, but near-copies of the same moment are everywhere. If a near-copy of a validation image sits in the training set, the score measures memory instead of skill (like look-ahead bias from overlapping samples in a backtest).

I embedded every image with a frozen DINOv2 model and compared all pairs. The closer two frames are, the more often they fall in the same official split: 66% by chance, 77% above 0.985 cosine similarity (421 pairs), 94% above 0.995 (17 pairs). So the organisers split by time blocks, and random cross-validation would mix blocks they keep apart.

<p align="center"><img src="figures/q1_leakage.png" width="80%" alt="Share of near-duplicate pairs in the same official split, by similarity threshold"></p>

The fix: link all pairs above 0.985, take connected components as groups, and use `StratifiedGroupKFold`. I then tested whether it mattered. For the frozen baseline, grouped and random folds give the same score (0.913 vs 0.905–0.914 over 5 seeds). Fine-tuned networks memorise near-copies far more easily than a linear model, so I kept the grouping for every run as cheap insurance.

### 2. Uncertainty: how sure is 0.944?

A score without an error bar says little. I resampled near-duplicate groups 2,000 times (a cluster bootstrap, so correlated frames stay together, like a block bootstrap on time series) and recomputed every score.

<p align="center"><img src="figures/q2_bootstrap_ci.png" width="85%" alt="Out-of-fold macro-F1 with 95% bootstrap intervals for every model and blend"></p>

| Paired comparison (same resamples) | Difference | 95% CI | P(better) |
|---|:-:|:-:|:-:|
| Best blend vs best single model (EVA-02 seed 1) | +0.008 | −0.000 to +0.016 | 0.97 |
| Best blend vs `sub_07` | +0.002 | −0.004 to +0.007 | 0.76 |
| Best blend vs `sub_09` | +0.004 | −0.004 to +0.012 | 0.85 |
| EVA-02 seed 1 vs seed 0 (same model, new seed) | +0.007 | −0.004 to +0.018 | 0.90 |
| DINOv2 with vs without pseudo-labels | +0.008 | −0.001 to +0.018 | 0.95 |

The seed row is the control. Retraining the same model with another random seed moves the score by 0.007, as much as most "improvements". A gain smaller than that is not evidence.

### 3. Selection bias: picking the best of 127 blends

Trying many combinations and keeping the maximum is the multiple-testing trap. I tested it with a nested procedure: in each fold, choose the best of all 127 equal-weight blends using only the other 4 folds, then score that choice on the held-out fold.

<p align="center"><img src="figures/q4_selection_bias.png" width="80%" alt="Out-of-fold scores of all 127 blends, with the in-sample best and the nested estimate"></p>

Nested estimate 0.943 against 0.944 in-sample; the 5 outer folds picked only 2 different blends. The bias stayed small because I kept the search narrow: equal weights only, no tuned weights. Per-class decision thresholds were tested the same way, gave no gain under nested cross-validation, and were dropped.

### 4. Diversification: why the blend works

A blend only gains if its members make different mistakes, as with combining signals. The matrix shows the correlation of error indicators (1 = the model is wrong on that image).

<p align="center"><img src="figures/q5_error_correlation.png" width="55%" alt="Error correlation between the seven models"></p>

The two transformer families (DINOv2, EVA-02) are strongly correlated with each other (0.72–0.84). ConvNeXt, a CNN, is the most different (about 0.5). That is why the best blend is EVA-02 + DINOv2 + ConvNeXt rather than three transformers: 66 errors, against 74 for the best single model. EVA-02 and ConvNeXt are wrong on the same image only 45 times.

### 5. What didn't help

- **Five preprocessing variants** (mean-colour fill outside the disk, 10% horizon mask, brightness/contrast normalisation, colour balancing, grayscale): all within ±0.01 of the raw image ([`ablate_prep.py`](ablate_prep.py)).
- **Smoothing predictions across similar images** ([`smooth_test.py`](smooth_test.py)): no gain.
- **Bigger frozen backbones:** DINOv2-Large 0.899, SigLIP-So400m 0.910, EVA-02-Large 0.899, all below frozen DINOv2-Base ([`frozen.py`](frozen.py)).

**Label noise sets the ceiling.** On 64 training images, two different models agree with each other and disagree with the label: mostly overcast skies labelled stratocumulus that look like stratus, and thin cirrus that looks like clear sky.

<p align="center"><img src="outputs/confused_examples.png" width="100%" alt="Training images where two models agree with each other and not with the label"></p>

### In backtesting terms

| Here | In a backtest |
|---|---|
| Near-duplicate frames across folds | Overlapping samples, look-ahead bias → purged / grouped cross-validation |
| Cluster bootstrap over near-duplicate groups | Block bootstrap on autocorrelated returns |
| 175-image leaderboard | A short live track record: high variance |
| 96.92% on the leaderboard → 90.79% on new data | Best of many backtests → live performance (winner's curse) |
| Best of 127 blends + nested check | Multiple testing across strategies |
| Seed-to-seed variation | The noise floor any improvement must beat |
| Blending low-correlation models | Diversification across uncorrelated signals |

## Results by model

| Model | Input | Cross-validation macro-F1 |
|---|:-:|:-:|
| Frozen DINOv2-Base + logistic regression | 448 | 0.914 |
| ConvNeXt-Small | 384 | 0.916 |
| DINOv2-Base / with pseudo-labels | 448 | 0.927 / 0.935 |
| EVA-02-Base seed 0 / seed 1 / with pseudo-labels | 448 | 0.929 / 0.936 / 0.934 |
| **Blend: EVA-02 seed 1 + DINOv2 pseudo-labels + ConvNeXt** | | **0.944** (accuracy 95.2%) |

Per-class F1 of the best blend: clear 0.967 · cumulonimbus/nimbostratus 0.937 · cumulus 0.938 · stratocumulus/altostratus 0.963 · stratus 0.939 · cirrostratus/cirrus 0.951 · altocumulus/cirrocumulus 0.911.

## Hardware

Everything ran on my own PC: AMD Ryzen 7 9800X3D, 32 GB DDR5, NVIDIA RTX 5070 Ti (16 GB, Blackwell), Windows 11, PyTorch 2.11 with CUDA 12.8. 5 folds take about 11 minutes for ConvNeXt, 28–34 for DINOv2 and 38–46 for EVA-02.

## Reproduce

The dataset belongs to the organisers (Chair of Lighting Technology, TU Berlin) and is not included. Every out-of-fold and test prediction is in [`outputs/`](outputs), so all blends and the analysis can be rerun without the images or a GPU:

```bash
pip install -r requirements.txt
python analysis/quant_analysis.py      # everything except the leakage check, which needs the dataset
python ensemble.py sub_11 eva02_b448_s1 dinov2_b448_pl cnx_s384 --nobias
```

With the dataset in `data/` (`data/manifest.csv`, `data/images/`):

```bash
python prep.py              # image cache at 448 px + DINOv2 embeddings
python baseline.py          # near-duplicate groups, folds.csv, frozen baseline
python train.py --model convnext_small.fb_in22k_ft_in1k_384 --img 384 --bs 32 --lr 2e-4 --llrd 0.8 --tag cnx_s384
python train.py --model eva02_base_patch14_448.mim_in22k_ft_in22k_in1k --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --tag eva02_b448
python train.py --model vit_base_patch14_dinov2.lvd142m --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --tag dinov2_b448
python train.py --model eva02_base_patch14_448.mim_in22k_ft_in22k_in1k --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --seed 1 --tag eva02_b448_s1
python pseudo_label.py
python train.py --model vit_base_patch14_dinov2.lvd142m --img 448 --bs 16 --lr 5e-5 --llrd 0.75 --seed 2 --extra outputs/pseudo_v1.npz --tag dinov2_b448_pl
```

`baseline.py` rewrites `folds.csv`; keep the committed file to get exactly my folds. The `queue*.ps1` scripts are the Windows training queues I ran; change the folder path on their first line before using them.

## Repository layout

```
prep.py                image cache + DINOv2 embeddings
baseline.py            near-duplicate groups, grouped folds, frozen baseline
train.py               5-fold fine-tuning with GPU augmentation, EMA and test-time augmentation
frozen.py              frozen-backbone features + logistic regression
pseudo_label.py        confident pseudo-labels for the unlabelled images
ensemble.py            blending, nested threshold check, confusion matrix, submission file
ablate_prep.py         preprocessing ablation
smooth_test.py         prediction smoothing test
env_check.py, gpu_test.py, predownload_weights.py   setup checks
queue*.ps1             background training queues
folds.csv              the fixed grouped 5-fold split
analysis/              statistical analysis and its output
outputs/               logs, out-of-fold and test probabilities, pseudo-labels, submissions, confusion matrices
figures/               analysis figures
```

Built with PyTorch, timm and scikit-learn. Code under the MIT license.
