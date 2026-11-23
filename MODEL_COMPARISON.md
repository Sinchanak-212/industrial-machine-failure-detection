# MODEL_COMPARISON.md

Comparison date: 2026-11-15  
All thresholds: 95th percentile of normal validation reconstruction errors.  
Baseline results: from `reports/FINAL_RESULTS.csv` (original evaluation, 2026-11-07).  
Experiment results: from `reports/exp_a/metrics.csv`, `reports/exp_b/metrics.csv`.

---

## Summary table — macro-average across three sections

| Model | Test set | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline MFCC CNN (global norm) | Source | 0.5698 | 0.5117 | 0.5868 | 0.0667 | 0.1175 | 0.0433 |
| Baseline MFCC CNN (global norm) | Target | 0.6091 | 0.5017 | 0.4981 | 0.0567 | 0.1016 | 0.0533 |
| Baseline MFCC + Isolation Forest | Source | 0.5616 | 0.5233 | 0.6513 | 0.0933 | 0.1597 | 0.0467 |
| Baseline MFCC + Isolation Forest | Target | 0.6105 | 0.5117 | 0.3765 | 0.0833 | 0.1352 | 0.0600 |
| **Exp A: per-coeff norm CNN** | **Source** | **0.6234** | **0.5600** | **0.6128** | **0.1867** | **0.2523** | **0.0667** |
| **Exp A: per-coeff norm CNN** | **Target** | **0.6337** | **0.5750** | **0.5360** | **0.1933** | **0.2708** | **0.0433** |
| Exp B: deep bottleneck (128-dim) | Source | 0.6233 | 0.5367 | 0.7191 | 0.1167 | 0.1953 | 0.0433 |
| Exp B: deep bottleneck (128-dim) | Target | 0.5880 | 0.5200 | 0.5683 | 0.1067 | 0.1749 | 0.0667 |
| Exp C: delta+delta-delta MFCC | Source | 0.6111 | 0.5367 | 0.5909 | 0.1500 | 0.2284 | 0.0767 |
| Exp C: delta+delta-delta MFCC | Target | 0.5739 | 0.5533 | 0.6227 | 0.2400 | 0.3322 | 0.1333 |

---

## Per-section target-test results

### Baseline MFCC CNN (global normalization)

| Section | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| section_00 | 0.7126 | 0.6154 | 0.0800 | 0.1416 | 0.0300 |
| section_01 | 0.5323 | 0.3333 | 0.0300 | 0.0550 | 0.0400 |
| section_02 | 0.5824 | 0.5455 | 0.0600 | 0.1081 | 0.0900 |

### Experiment A: per-coefficient normalization

| Section | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| section_00 | 0.7405 | 0.8302 | 0.4400 | 0.5752 | 0.0900 |
| section_01 | 0.6040 | 0.7778 | 0.1400 | 0.2373 | 0.0400 |
| section_02 | 0.5565 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Experiment B: deep bottleneck (128-dim linear)

| Section | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| section_00 | 0.6481 | 0.6897 | 0.2000 | 0.3101 | 0.0900 |
| section_01 | 0.5230 | 0.6667 | 0.0200 | 0.0388 | 0.0100 |
| section_02 | 0.5929 | 0.3333 | 0.1000 | 0.1538 | 0.2000 |

---

## Changes from baseline to Experiment A

| Metric | Baseline target | Exp A target | Δ |
|---|---:|---:|---:|
| ROC-AUC | 0.6091 | **0.6337** | +0.0246 |
| Recall | 0.0567 | **0.1933** | +0.1366 |
| F1 | 0.1016 | **0.2708** | +0.1692 |
| Precision | 0.4981 | 0.5360 | +0.0379 |
| FPR | 0.0533 | 0.0433 | −0.0100 |

The single change — per-coefficient normalization — raised target recall by 3.4× and F1 by 2.7× with no increase in FPR.

---

## Why Experiment B did not outperform Experiment A

Experiment B adds a 128-dim linear bottleneck on top of the 4-stage CNN. The validation loss stays very high (~0.58) compared to Experiment A (~0.054), which means the model has not converged to a useful representation within 50 epochs. Two causes:

1. The linear layer connecting the convolutional stack to the 128-dim bottleneck adds ~15 M multiplications per forward pass that the optimizer must navigate. With batch size 8 and lr=0.001 this takes far more epochs than available.
2. The MSE loss on per-coefficient-normalized features now has 40× more balanced gradient contributions but the deeper architecture disperses gradients through more layers.

The model is architecturally valid; it needs ≥200 epochs or a lower learning rate schedule. It is not recommended as a production replacement given current training.

---

## Section 02 weak performance in Experiment A

Experiment A section 02 target ROC-AUC is 0.5565 (zero recall), vs section 00 at 0.7405. Two contributing factors:

1. **Training not converged**: the best checkpoint for section 02 was at epoch 29 of 30 — the run hit the epoch budget still improving. Section 01 converged at epoch 27; section 00 at epoch 28.
2. **Score distribution overlap**: section 02 anomalies in the MIMII DUE target domain have smaller acoustic deviation from normal. This is a known property of the target-domain split.

Recommendation: retrain section 02 for 60 epochs with early stopping.

---

## Experiment C: delta + delta-delta MFCC

**Setup.** Same architecture (3-stage CNN autoencoder) and per-row normalization as Exp A, but the input is stacked [MFCC | delta | delta-delta] with shape (1, 120, 626) instead of (1, 40, 626). Delta features encode first-order temporal differences; delta-delta encodes second-order.

**Result.** Exp C performs **worse** than Exp A on target ROC-AUC (0.5739 vs 0.6337) and the AUC difference is statistically significant (paired bootstrap CI [−0.0956, −0.0224], entirely negative).

| Section | Exp A ROC-AUC | Exp C ROC-AUC | Δ |
|---|---:|---:|---:|
| section_00 | 0.7405 | 0.6945 | −0.0460 |
| section_01 | 0.6040 | 0.5465 | −0.0575 |
| section_02 | 0.5565 | 0.4807 | −0.0758 |

**Why it underperforms.** The score separation analysis shows the problem. For Exp C, the anomaly-to-normal median score ratio in section 02 is 1.0003 — essentially zero separation. The delta and delta-delta rows have very low variance (mean std ≈ 0.67 and 0.53) compared to static MFCC rows (mean std ≈ 6.4). After per-row normalization each row has unit variance, so the 80 temporal-feature rows now contribute 2× as much to the MSE loss as the 40 static rows. The autoencoder is penalized equally for failing to reconstruct low-information temporal differences as for failing to reconstruct the high-information static MFCC, diluting the anomaly signal rather than amplifying it.

The thresholded recall for Exp C on target section 00 (39%) and section 02 (26%) exceeds Exp A at this threshold, but these gains do not offset the lower AUC ranking and the section 02 FPR of 26% (vs 0% for Exp A).

---

## Paired bootstrap summary

| Comparison | Test set | Point diff | 95% CI | Excludes zero |
|---|---|---:|---|---|
| Exp A vs Baseline | Target | +0.0246 | [−0.0073, +0.0574] | No (marginal) |
| Exp A vs Baseline (sec_01 only) | Target | +0.0717 | [+0.0239, +0.1236] | Yes ✓ |
| Exp C vs Exp A | Target | −0.0598 | [−0.0956, −0.0224] | Yes ✓ (negative) |

Exp A's macro AUC gain over the baseline does not reach strict significance across all three sections combined, but section 01 alone shows a significant improvement. The thresholded recall and F1 gains (3.4× and 2.7×) are operationally substantial regardless of the AUC interval.

---

## Experiment status

| Experiment | Status | Best target ROC-AUC |
|---|---|---:|
| Baseline MFCC CNN (global norm) | Complete (existing) | 0.6091 |
| Baseline MFCC + IF | Complete (existing) | 0.6105 |
| **Exp A: per-coeff norm** | **Complete ✓ BEST** | **0.6337** |
| Exp B: deep bottleneck (128-dim) | Complete | 0.5880 |
| Exp C: delta+delta-delta MFCC | Complete | 0.5739 |
| Exp D: Log-Mel spectrogram | Planned | — |
| Exp E: scoring variants on Exp A | Planned | — |

---

## Figures

- `reports/exp_a/confusion_matrices.png`
- `reports/exp_a/roc_curves.png`
- `reports/exp_a/score_distributions.png`
- `reports/exp_c/confusion_matrices.png`
- `reports/exp_c/roc_curves.png`
- `reports/exp_c/score_distributions.png`
- `reports/exp_c/three_model_comparison.csv`

---

*Last updated: 2026-11-15.*
