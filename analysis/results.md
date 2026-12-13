# Output of analysis/quant_analysis.py

## 1. Leakage: near-duplicate frames
- pairs with cosine similarity > 0.95: 24527, in the same official split 67.5% (chance 65.6%)
- pairs with cosine similarity > 0.96: 11360, in the same official split 69.1% (chance 65.6%)
- pairs with cosine similarity > 0.97: 4089, in the same official split 71.2% (chance 65.6%)
- pairs with cosine similarity > 0.98: 1010, in the same official split 73.3% (chance 65.6%)
- pairs with cosine similarity > 0.985: 421, in the same official split 77.4% (chance 65.6%)
- pairs with cosine similarity > 0.99: 132, in the same official split 84.1% (chance 65.6%)
- pairs with cosine similarity > 0.993: 40, in the same official split 87.5% (chance 65.6%)
- pairs with cosine similarity > 0.995: 17, in the same official split 94.1% (chance 65.6%)
- baseline macro-F1, grouped folds: 0.913
- baseline macro-F1, random folds (5 seeds): 0.910 (range 0.905 to 0.914)
- difference random minus grouped: -0.003

## 2. Uncertainty: cluster bootstrap over near-duplicate groups
- Baseline (frozen DINOv2 + LR)    0.914  95% CI 0.895 to 0.931
- ConvNeXt-S                       0.916  95% CI 0.897 to 0.933
- DINOv2-B                         0.927  95% CI 0.908 to 0.943
- DINOv2-B + pseudo-labels         0.935  95% CI 0.917 to 0.949
- EVA-02-B seed 0                  0.929  95% CI 0.910 to 0.945
- EVA-02-B seed 1                  0.936  95% CI 0.919 to 0.950
- EVA-02-B + pseudo-labels         0.934  95% CI 0.916 to 0.949
- Blend sub_07                     0.942  95% CI 0.925 to 0.955
- Blend sub_09                     0.940  95% CI 0.922 to 0.954
- Best blend                       0.944  95% CI 0.928 to 0.957

Paired differences (same resamples for both models):
- Best blend minus EVA-02-B seed 1: +0.008, 95% CI -0.000 to +0.016, P(diff > 0) = 0.97
- Best blend minus Blend sub_07: +0.002, 95% CI -0.004 to +0.007, P(diff > 0) = 0.76
- Best blend minus Blend sub_09: +0.004, 95% CI -0.004 to +0.012, P(diff > 0) = 0.85
- EVA-02-B seed 1 minus EVA-02-B seed 0: +0.007, 95% CI -0.004 to +0.018, P(diff > 0) = 0.90
- DINOv2-B + pseudo-labels minus DINOv2-B: +0.008, 95% CI -0.001 to +0.018, P(diff > 0) = 0.95

## 3. How noisy is a 175-image leaderboard?
- Best blend: simulated 175-image macro-F1 median 0.941, std 0.022, 90% range 0.901 to 0.973
- Blend sub_09: simulated 175-image macro-F1 median 0.938, std 0.023, 90% range 0.898 to 0.970
- final test score 0.908 vs simulated Best blend: 8.5% of draws score this low or lower
- final test score 0.908 vs simulated Blend sub_09: 10.1% of draws score this low or lower
- changing one prediction moves 175-image macro-F1 by 0.006 (median), up to 0.031
- rank correlation between out-of-fold and leaderboard over 9 uploads: 0.29; without the weak first upload: -0.02

## 4. Selection bias: picking the best of many blends
- 127 equal-weight blends of the 7 models: median 0.937, best 0.944 (cnx_s384 + dinov2_b448_pl + eva02_b448_s1)
- nested estimate (choose the blend on 4 folds, score it on the 5th): 0.943
- optimism of the in-sample best: +0.001
- blends chosen in the 5 outer folds: 2 different ones

## 5. Why blending works: error correlation
- correlation of error indicators between models: mean 0.63, range 0.46 to 0.84
  - EVA s0 vs EVA s1: 0.76
  - EVA s1 vs ConvNeXt: 0.49
  - EVA s1 vs Baseline: 0.48
- errors: EVA s1 74, DINOv2 PL 75, ConvNeXt 101; best blend 66
- EVA s1 and ConvNeXt are wrong on the same image only 45 times
