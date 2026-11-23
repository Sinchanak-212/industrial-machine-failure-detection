# Temporal MFCC Experiment Report

**Date:** 2026-11-23  
**Baseline:** Experiment A per-coefficient-normalized MFCC CNN  
**Experiment:** `exp_temporal_mfcc`  
**Status:** Complete; no dashboard or inference integration

## 1. Experimental setup

Three feature configurations were trained independently using the existing normal-only section splits:

| Variant | Feature rows | Tensor shape |
|---|---:|---|
| `static` | 40 static MFCC | `(1, 40, 626)` |
| `static_delta` | 40 static + 40 first delta | `(1, 80, 626)` |
| `static_delta_delta2` | 40 static + 40 delta + 40 delta-delta | `(1, 120, 626)` |

All training and evaluation use 16 kHz audio, 40 MFCC coefficients, `n_fft=1024`, and `hop_length=256`.

The model is a compact three-stage convolutional autoencoder:

- Encoder: 1 -> 16 -> 32 -> 64 channels
- Decoder: 64 -> 32 -> 16 -> 1 channels
- Optimizer: Adam, learning rate 0.001
- Batch size: 8
- Maximum epochs: 50
- Early stopping patience: 15 validation-loss epochs
- ReduceLROnPlateau: factor 0.5, patience 6
- Seed: 42

Training used only normal recordings. Each section used 902 normal training recordings and 101 normal validation recordings from the existing seed-42 90/10 split.

## 2. Normalization and threshold discipline

For every section and feature variant, row mean and row standard deviation were calculated by aggregating over:

- The 902 training-normal recording indices
- All 626 frames

The validation indices were excluded from normalization statistics.

The same split was used to calculate:

- 95th-percentile normal-validation reconstruction threshold
- Section-specific threshold for source and target evaluation

Source and target test data were used only after threshold locks were fixed. Test labels were not used to tune architecture, feature choice, threshold, or hyperparameters.

## 3. Training result

| Variant | Section | Best epoch | Best validation loss |
|---|---|---:|---:|
| static | section_00 | 50 | 0.038604 |
| static | section_01 | 50 | 0.034235 |
| static | section_02 | 48 | 0.034671 |
| static_delta | section_00 | 44 | 0.022933 |
| static_delta | section_01 | 45 | 0.021941 |
| static_delta | section_02 | 48 | 0.022024 |
| static_delta_delta2 | section_00 | 50 | 0.018110 |
| static_delta_delta2 | section_01 | 47 | 0.018748 |
| static_delta_delta2 | section_02 | 50 | 0.021608 |

Loss histories are retained alongside every variant's checkpoints.

## 4. Macro source-test results

| Variant | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Experiment A | 0.6234 | 0.5600 | 0.6128 | 0.1867 | 0.2523 | 0.0667 |
| Static | 0.6346 | 0.5517 | 0.7473 | 0.1467 | 0.2379 | 0.0433 |
| Static + delta | 0.6168 | 0.5733 | 0.6977 | 0.2133 | 0.3016 | 0.0667 |
| Static + delta + delta-delta | 0.6117 | 0.5333 | 0.5637 | 0.1533 | 0.2315 | 0.0867 |

## 5. Macro target-test results

| Variant | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Experiment A | 0.6337 | 0.5750 | 0.5360 | 0.1933 | 0.2708 | 0.0433 |
| Static | 0.6405 | 0.5683 | 0.7346 | 0.2033 | 0.3015 | 0.0667 |
| Static + delta | 0.6213 | 0.5633 | 0.6414 | 0.2267 | 0.3255 | 0.1000 |
| Static + delta + delta-delta | 0.5781 | 0.5583 | 0.6496 | 0.2500 | 0.3443 | 0.1333 |

Adding delta features improved thresholded recall and F1 over Experiment A, but it also increased target FPR. Adding delta-delta further improved recall/F1 but produced the lowest macro ROC-AUC and the highest target FPR.

## 6. Per-section target-test results

### Section 00

| Variant | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Experiment A | 0.7405 | 0.6750 | 0.8302 | 0.4400 | 0.5752 | 0.0900 |
| Static | 0.7388 | 0.6400 | 0.8333 | 0.3500 | 0.4930 | 0.0700 |
| Static + delta | 0.7524 | 0.6800 | 0.8600 | 0.4300 | 0.5733 | 0.0700 |
| Static + delta + delta-delta | 0.6950 | 0.6600 | 0.8333 | 0.4000 | 0.5405 | 0.0800 |

### Section 01

| Variant | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Experiment A | 0.6040 | 0.5500 | 0.7778 | 0.1400 | 0.2373 | 0.0400 |
| Static | 0.5997 | 0.5500 | 0.6563 | 0.2100 | 0.3182 | 0.1100 |
| Static + delta | 0.5870 | 0.5200 | 0.6000 | 0.1200 | 0.2000 | 0.0800 |
| Static + delta + delta-delta | 0.5569 | 0.5150 | 0.6154 | 0.0800 | 0.1416 | 0.0500 |

### Section 02

| Variant | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Experiment A | 0.5565 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Static | 0.5829 | 0.5150 | 0.7143 | 0.0500 | 0.0935 | 0.0200 |
| Static + delta | 0.5244 | 0.4900 | 0.4643 | 0.1300 | 0.2031 | 0.1500 |
| Static + delta + delta-delta | 0.4824 | 0.5000 | 0.5000 | 0.2700 | 0.3506 | 0.2700 |

This is the central result:

- Static-only slightly improves section 02 ranking and moves it from 0 to 5 detected anomalies.
- Static + delta lowers section 02 ranking but raises recall to 13%.
- Static + delta + delta-delta produces 27 detections, but ROC-AUC falls below random and FPR rises to 27%.

Temporal feature additions did not provide a reliable section 02 improvement. The gain in thresholded recall for the full variant is purchased by many false positives and coincides with worse ranking.

## 7. Paired bootstrap comparison with Experiment A

Paired stratified bootstrap used 2,000 replicates, seed `20261123`, 100 normal and 100 anomalous observations per section per replicate, and matched target filenames for Experiment A and each temporal variant.

Differences are defined as temporal variant minus Experiment A.

### Target-test macro ROC-AUC

| Variant | Point difference | 95% CI | Conclusion |
|---|---:|---:|---|
| Static | +0.0066 | [-0.0196, +0.0321] | CI includes zero |
| Static + delta | -0.0121 | [-0.0431, +0.0179] | CI includes zero |
| Static + delta + delta-delta | -0.0555 | [-0.0912, -0.0211] | Entirely negative |

### Source-test macro ROC-AUC

| Variant | Point difference | 95% CI | Conclusion |
|---|---:|---:|---|
| Static | +0.0114 | [-0.0130, +0.0360] | CI includes zero |
| Static + delta | -0.0068 | [-0.0391, +0.0249] | CI includes zero |
| Static + delta + delta-delta | -0.0125 | [-0.0545, +0.0289] | CI includes zero |

### Section 02 target paired differences

| Variant | Point difference | 95% CI | Conclusion |
|---|---:|---:|---|
| Static | +0.0260 | [-0.0401, +0.0901] | CI includes zero |
| Static + delta | -0.0319 | [-0.1010, +0.0377] | CI includes zero |
| Static + delta + delta-delta | -0.0744 | [-0.1500, +0.0006] | Nearly entirely negative |

## 8. Confusion-matrix summary

### Target test

| Variant | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| Experiment A | 58 | 287 | 13 | 242 |
| Static | 61 | 280 | 20 | 239 |
| Static + delta | 68 | 270 | 30 | 232 |
| Static + delta + delta-delta | 75 | 260 | 40 | 225 |

### Section 02 target test

| Variant | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| Experiment A | 0 | 100 | 0 | 100 |
| Static | 5 | 98 | 2 | 95 |
| Static + delta | 13 | 85 | 15 | 87 |
| Static + delta + delta-delta | 27 | 73 | 27 | 73 |

## 9. Conclusion

Temporal features do not yet establish a clear improvement over Experiment A:

- The static control is slightly better in target macro ROC-AUC, but the paired confidence interval includes zero.
- Delta raises thresholded recall and F1, but lowers target ranking and triples target FPR versus Experiment A.
- Delta-delta does not improve ranking: target macro ROC-AUC is significantly worse than Experiment A, and section 02 ROC-AUC is only 0.4824.
- The full variant's section 02 recall gain comes with 27% FPR and 27 false positives, making it unsuitable as a direct replacement.

Experiment A remains the preferred baseline from this experiment. Temporal features are not recommended for integration based on these results. No further experiment should begin until this result is reviewed.

## 10. Deliverables

- Training: `src/exp_temporal_train.py`
- Evaluation: `src/exp_temporal_evaluate.py`
- Checkpoints: `models/exp_temporal_mfcc/<variant>/<section>_autoencoder.pth`
- Histories: `models/exp_temporal_mfcc/<variant>/<section>_history.json`
- Metrics: `reports/exp_temporal_mfcc/<variant>/metrics.csv`
- Predictions: `reports/exp_temporal_mfcc/<variant>/predictions_source.csv`
- Predictions: `reports/exp_temporal_mfcc/<variant>/predictions_target.csv`
- ROC and precision-recall plots: `reports/exp_temporal_mfcc/<variant>/`
- Confusion matrices: `reports/exp_temporal_mfcc/<variant>/confusion_matrices.png`
- Variant comparison: `reports/exp_temporal_mfcc/temporal_variants_comparison.csv`
- Paired bootstrap: `reports/exp_temporal_mfcc/paired_bootstrap.csv`
