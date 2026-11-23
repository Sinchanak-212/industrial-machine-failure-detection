# Section 02 Investigation

**Date:** 2026-11-23  
**Scope:** Experiment A only; no model, checkpoint, dashboard, or threshold changes  
**Purpose:** Diagnose the section 02 target-test failure before a temporal-feature experiment

## Executive findings

Section 02 has two related problems:

1. **Weak ranking.** Target-test ROC-AUC is only **0.5565**, so normal and anomalous reconstruction-score distributions have substantial overlap.
2. **Fixed-threshold calibration mismatch.** The validation-normal 95th-percentile threshold is **0.0579543859**, while the entire target normal and anomalous score distributions fall below it. The target has 100 normal and 100 anomalous scores below the threshold.

The threshold does not create false positives, but it also rejects all 100 target anomalies. The issue is therefore **both ranking and threshold scale/domain calibration**, with weak ranking as the underlying representation problem and threshold mismatch as the operating-point mechanism that yields zero recall.

## 1. Training and validation histories

All Experiment A section models were trained for 30 epochs.

| Section | Best epoch | Best validation loss | Epoch 30 train loss | Epoch 30 validation loss |
|---|---:|---:|---:|---:|
| section_00 | 28 | 0.05436585 | 0.06620831 | 0.05514254 |
| section_01 | 27 | 0.05598294 | 0.06420542 | 0.07229556 |
| section_02 | 29 | 0.05141428 | 0.05386610 | 0.06304649 |

Section 02's history is not monotonically stable:

- Validation loss decreases from epoch 28's **0.05211290** to epoch 29's **0.05141428**.
- Epoch 30 validation loss rises sharply to **0.06304649**.
- The saved best checkpoint is epoch 29.
- Training loss continues to improve at epoch 30, indicating fitting behavior rather than the checkpoint being trapped in an epoch-early phase.

The main section 02 weakness is not a missing-convergence-at-epoch-30 result: the frozen checkpoint is already the minimum-validation-loss checkpoint and was followed by overfitting-like validation degradation. The lack of extended training is secondary evidence, not the main demonstrated cause of poor target ranking.

The section 00 and 01 curves are also not perfectly monotonic, but their selected checkpoints occur earlier and do not show a comparable abrupt 29-to-30 change.

## 2. Normal-validation, source-test, and target-test reconstruction scores

### Validation-normal reconstruction scores

| Section | Threshold | Validation median | Validation p95 | Validation max |
|---|---:|---:|---:|---:|
| section_00 | 0.0575966761 | 0.05367405 | 0.05759668 | 0.08301868 |
| section_01 | 0.0616629533 | 0.05555011 | 0.06166295 | 0.06977030 |
| section_02 | 0.0579543859 | 0.05003896 | 0.05795438 | 0.06178310 |

Section 02 validation scores are lower-scale than section 00 and 01 validation scores. This matters because the thresholds are section-specific but the target-domain scale can differ again.

### Source test

| Section | Normal median | Anomaly median | Threshold | Target of threshold |
|---|---:|---:|---:|---|
| section_00 | 0.05418892 | 0.05745254 | 0.05759668 | 47 TP, 12 FP |
| section_01 | 0.05530517 | 0.05662355 | 0.06166295 | 6 TP, 3 FP |
| section_02 | 0.05086979 | 0.05187937 | 0.05795438 | 3 TP, 5 FP |

Section 02 source ranking is weak: the median normal/anomaly difference is only **0.0010096**. Both distributions occupy a narrow common range, and only 3 of 100 anomalies exceed the threshold.

### Target test

| Section | Normal median | Anomaly median | Median difference | Threshold | Target recall |
|---|---:|---:|---:|---:|---:|
| section_00 | 0.05389063 | 0.05718415 | 0.00329353 | 0.05759668 | 44% |
| section_01 | 0.05648669 | 0.05811721 | 0.00163052 | 0.06166295 | 14% |
| section_02 | 0.05117456 | 0.05135338 | 0.00017882 | 0.05795438 | 0% |

Section 02 target normal/anomalous medians are effectively identical. The target score range is:

- Normal: approximately 0.048290 to 0.056741
- Anomaly: approximately 0.048842 to 0.056962
- 95th percentiles: normal 0.054218, anomaly 0.054324
- Threshold: 0.057954

Thus the threshold lies above every one of the 200 target section 02 scores. The target normal and anomaly distributions also have nearly identical IQRs and medians.

## 3. Cross-section comparison

Target ROC-AUC and thresholded recall decrease from section 00 to section 02:

| Section | Target ROC-AUC | Normal median | Anomaly median | Median separation | Target recall | Target FPR |
|---|---:|---:|---:|---:|---:|---:|
| section_00 | 0.7405 | 0.053891 | 0.057184 | 0.003294 | 44% | 9% |
| section_01 | 0.6040 | 0.056487 | 0.058117 | 0.001631 | 14% | 4% |
| section_02 | 0.5565 | 0.051175 | 0.051353 | 0.000179 | 0% | 0% |

Section 02 has the smallest normal/anomaly median separation. It also has a substantially lower reconstruction-score scale than section 01 and a separate threshold scale from section 00.

Section 02 source-target target ranking is also weaker than sections 00 and 01:

- Section 02 source AUC: 0.5773
- Section 02 target AUC: 0.5565
- Source median difference: 0.0010096
- Target median difference: 0.0001788

There is no evidence of a target-section 02 anomaly tail above the fixed threshold. The fixed threshold is not simply a small barrier: it is outside the observed target distribution.

## 4. Overlap and ranking diagnosis

The target normal/anomalous distributions for section 02 overlap heavily:

- Normal median: 0.0511746
- Anomaly median: 0.0513534
- Difference: 0.0001788
- Normal p05-p95: 0.0490661 to 0.0542180
- Anomaly p05-p95: 0.0495373 to 0.0543242

Target ROC-AUC 0.5565 is close to random ranking (0.5). By itself, lowering or raising the threshold could not make all anomalies detectable because the distributions are interleaved.

However, the fixed threshold is demonstrably too high for the target section 02 score scale:

- 100/100 target normal scores are below threshold.
- 100/100 target anomalous scores are below threshold.
- A lower threshold would create predictions and potentially expose ranking information, but it would not be a target-tuned threshold and would not address the weak AUC.

**Diagnosis:**

- **Primary issue:** poor ranking/separation in section 02.
- **Secondary but direct issue:** threshold calibration mismatch between the validation-normal score scale and the target section 02 score scale.
- The two issues combine to produce 100 false negatives and zero false positives.

## 5. Audio and feature-statistic observations

The live-MFCC coefficient statistics were computed from source and target test recordings for descriptive domain comparison. They were not used for threshold or hyperparameter selection.

| Domain/class | Coefficient mean range | Coefficient std range | Pooled MFCC std |
|---|---|---|---:|
| Source normal | [-305.025, 76.544] | [4.091, 19.327] | 50.036 |
| Source anomaly | [-310.942, 83.245] | [3.977, 21.361] | 51.248 |
| Target normal | [-295.468, 72.973] | [3.686, 17.903] | 48.369 |
| Target target anomaly | [-301.466, 76.687] | [3.707, 20.062] | 49.448 |

The training-normal section 02 MFCC coefficient mean range is approximately **[-306.420, 77.908]**, with coefficient standard-deviation range **[4.125, 17.502]** and pooled standard deviation **50.272**.

This indicates relatively close static-MFCC domains: target normal and target anomaly are close in pooled coefficient scale (48.369 vs 49.448), although anomaly recordings have slightly wider coefficient variation.

Audio-domain summaries for target section 02:

| Class | RMS median | Spectral centroid median | Bandwidth median | Rolloff median |
|---|---:|---:|---:|---:|
| Target normal | 0.015154 | 2048.97 Hz | 2078.15 Hz | 4601.91 Hz |
| Target anomaly | 0.015176 | 1997.22 Hz | 2067.86 Hz | 4180.70 Hz |

The target anomaly class is slightly lower in median spectral centroid and substantially lower in median rolloff, but RMS is nearly identical. Source section 02 anomaly recordings are also slightly lower in median centroid and rolloff.

These results suggest that section 02 anomalies may contain more useful temporal/spectral-shape differences than a global reconstruction-MSE static-MFCC representation is capturing. The static coefficient distributions are close, and the anomaly/normal difference is not a large RMS or energy shift.

No test label was used to modify a split, threshold, normalization statistic, or architecture. These statistics are only domain characterization.

## 6. Likelihood of temporal improvement

A temporal-feature experiment is plausible for section 02 because:

- Static coefficient distributions largely overlap.
- The target anomaly/normal difference is not strong in RMS alone.
- Spectral centroid and rolloff show directional differences.
- Reconstruction-MSE ranking is close to chance.
- Temporal dynamics could separate operating-condition variations that static coefficients summarize incompletely.

It should not be assumed that delta or delta-delta features will improve the section. Temporal rows can dilute reconstruction MSE if they contain weak signal, as seen in the existing Experiment C audit. For this reason, the next implementation must preserve Experiment A as the comparator and evaluate ranking and confusion metrics without test-derived tuning.

## 7. Remaining open questions

1. Will MFCC delta and delta-delta coefficients provide temporal anomaly signal not captured by static MFCC values?
2. Can a temporal CNN extract local frame-to-frame patterns while keeping normal-only training?
3. Can section 02 improve AUC without sacrificing the already better sections 00 and 01?
4. Will a frozen validation threshold improve operating-point recall, or only increase false positives?

## Stop point

Task 1 is complete. No temporal experiment, training, checkpoint, inference, dashboard, or existing report has been changed.
