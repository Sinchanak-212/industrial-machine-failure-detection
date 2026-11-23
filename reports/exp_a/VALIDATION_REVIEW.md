# Experiment A Validation Review

**Review date:** 2026-11-23  
**Scope:** Experiment A, per-coefficient MFCC normalization  
**Decision status:** Validation review complete; no further experiment started

## Executive conclusion

Experiment A performs better than the original section-specific global-normalization MFCC CNN baseline in both held-out test domains at the fixed 95th-percentile-normal-validation operating point.

- Source macro ROC-AUC: **0.6234 vs 0.5698 baseline** (+0.0536)
- Target macro ROC-AUC: **0.6337 vs 0.6091 baseline** (+0.0246)
- Target macro recall: **0.1933 vs 0.0567 baseline** (+0.1367)
- Target macro F1: **0.2708 vs 0.1016 baseline** (+0.1692)
- Target macro FPR: **0.0433 vs 0.0533 baseline** (-0.0100)

The target macro ROC-AUC improvement is positive but statistically marginal: the paired bootstrap 95% interval includes zero. Improvement is concentrated in section 01 and is especially operationally notable in section 00. Section 02 remains a weakness and has zero target recall.

## Audited evidence

The following repository artifacts were inspected:

- `MODEL_AUDIT.md`
- `MODEL_COMPARISON.md`
- `RECOMMENDED_MODEL.md`
- `src/exp_a_train.py`
- `src/exp_a_evaluate.py`
- `reports/exp_a/metrics.csv`
- `reports/exp_a/baseline_comparison.csv`
- `reports/exp_a/predictions_source.csv`
- `reports/exp_a/predictions_target.csv`
- `reports/FINAL_RESULTS.csv`
- `reports/FINAL_TEST_PREDICTIONS.csv`
- `reports/VALIDATION_THRESHOLD_DETAILS.csv`
- `reports/CONFIDENCE_INTERVAL_ANALYSIS.md`
- `reports/BOOTSTRAP_RESULTS.csv`
- All three `models/exp_a_per_coeff_norm/*_autoencoder.pth` checkpoints and history JSON files

The existing audits accurately describe the Experiment A change and limitation. The checkpoint files store a `(40,)` coefficient mean and standard deviation with `normalization: "per_coefficient"`.

## Experiment A results

### Source test

| Section | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR | TP | TN | FP | FN | N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| section_00 | 0.6984 | 0.6750 | 0.7966 | 0.4700 | 0.5912 | 0.1200 | 47 | 88 | 12 | 53 | 200 |
| section_01 | 0.5945 | 0.5150 | 0.6667 | 0.0600 | 0.1101 | 0.0300 | 6 | 97 | 3 | 94 | 200 |
| section_02 | 0.5773 | 0.4900 | 0.3750 | 0.0300 | 0.0556 | 0.0500 | 3 | 95 | 5 | 97 | 200 |
| **Macro** | **0.6234** | **0.5600** | **0.6128** | **0.1867** | **0.2523** | **0.0667** | **56** | **280** | **20** | **244** | **600** |

### Target test

| Section | ROC-AUC | Accuracy | Precision | Recall | F1 | FPR | TP | TN | FP | FN | N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| section_00 | 0.7405 | 0.6750 | 0.8302 | 0.4400 | 0.5752 | 0.0900 | 44 | 91 | 9 | 56 | 200 |
| section_01 | 0.6040 | 0.5500 | 0.7778 | 0.1400 | 0.2373 | 0.0400 | 14 | 96 | 4 | 86 | 200 |
| section_02 | 0.5565 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 100 | 0 | 100 | 200 |
| **Macro** | **0.6337** | **0.5750** | **0.5360** | **0.1933** | **0.2708** | **0.0433** | **58** | **287** | **13** | **242** | **600** |

### Source versus target

Experiment A is better in aggregate on target test for ROC-AUC, accuracy, recall, F1, and FPR, despite no test-derived tuning.

| Metric | Source macro | Target macro | Target - source |
|---|---:|---:|---:|
| ROC-AUC | 0.6234 | 0.6337 | +0.0103 |
| Accuracy | 0.5600 | 0.5750 | +0.0150 |
| Precision | 0.6128 | 0.5360 | -0.0768 |
| Recall | 0.1867 | 0.1933 | +0.0067 |
| F1 | 0.2523 | 0.2708 | +0.0185 |
| FPR | 0.0667 | 0.0433 | -0.0233 |

Section-level source-to-target differences:

| Section | Source AUC | Target AUC | Target - source | Source recall | Target recall |
|---|---:|---:|---:|---:|---:|
| section_00 | 0.6984 | 0.7405 | +0.0421 | 0.4700 | 0.4400 |
| section_01 | 0.5945 | 0.6040 | +0.0095 | 0.0600 | 0.1400 |
| section_02 | 0.5773 | 0.5565 | -0.0208 | 0.0300 | 0.0000 |

The source and target section 00 and 01 rankings are materially better than section 02. Target section 01 recall improves substantially, while target section 02 has no thresholded detections.

## Baseline comparison

### Original baseline versus Experiment A

| Dataset | Metric | Baseline | Experiment A | Difference |
|---|---|---:|---:|---:|
| Source | ROC-AUC | 0.5698 | 0.6234 | +0.0536 |
| Target | ROC-AUC | 0.6091 | 0.6337 | +0.0246 |
| Target | Accuracy | 0.5017 | 0.5750 | +0.0733 |
| Target | Precision | 0.4981 | 0.5360 | +0.0379 |
| Target | Recall | 0.0567 | 0.1933 | +0.1367 |
| Target | F1 | 0.1016 | 0.2708 | +0.1692 |
| Target | FPR | 0.0533 | 0.0433 | -0.0100 |

### Target baseline and Experiment A by section

| Section | Baseline AUC | Experiment A AUC | AUC difference | Baseline recall | Experiment A recall |
|---|---:|---:|---:|---:|---:|
| section_00 | 0.7126 | 0.7405 | +0.0279 | 0.0800 | 0.4400 |
| section_01 | 0.5323 | 0.6040 | +0.0717 | 0.0300 | 0.1400 |
| section_02 | 0.5824 | 0.5565 | -0.0259 | 0.0600 | 0.0000 |

Experiment A improves section 00 and 01 but degrades section 02. The section 00 recall improvement is the largest practical operational gain.

## Paired bootstrap confidence intervals

Method: 2,000 stratified bootstrap replicates, seeded with NumPy `20261107`, with replacement separately within normal and anomalous groups for each section. The same resample indices were used for the baseline and Experiment A. Section ROC-AUC values were paired first, then averaged as an equal-section macro statistic. The 95% interval is the 2.5th to 97.5th percentile of paired macro differences. Differences are defined as Experiment A minus original baseline.

| Dataset | Baseline macro AUC | Experiment A macro AUC | Point difference | 95% CI |
|---|---:|---:|---:|---:|
| Source | 0.5698 | 0.6234 | +0.0544 | [+0.0233, +0.0853] |
| Target | 0.6091 | 0.6337 | +0.0249 | [-0.0065, +0.0567] |

Target section-level paired AUC differences:

| Section | Point difference | 95% CI | Excludes zero |
|---|---:|---:|---|
| section_00 | +0.0279 | [-0.0253, +0.0824] | No |
| section_01 | +0.0727 | [+0.0261, +0.1232] | **Yes** |
| section_02 | -0.0258 | [-0.0867, +0.0377] | No |

Therefore, the target macro AUC gain is positive but not strict at 95% confidence. Section 01 has a statistically significant paired improvement. Section 02 is not statistically significantly worse.

The source macro AUC CI excludes zero; this result is held-out but not an independent second replication.

## Normalization leakage verification

For each section, `src/exp_a_train.py` performs the 90/10 split first using `train_test_split(..., random_state=42)`, with:

- 902 normal training recordings
- 101 normal validation recordings

It then computes:

- `coeff_mean = train_data.mean(axis=(0, 2))`
- `coeff_std = sqrt(train_data.var(axis=(0, 2)))`

These statistics aggregate only over the 902 training indices, not the 101 validation indices and not source or target test recordings.

The checkpoint arrays were independently compared with statistics recomputed from the training-only split:

| Section | Training-only samples | Max checkpoint mean difference | Max checkpoint std difference |
|---|---:|---:|---:|
| section_00 | 902 | 1.04e-05 | 6.43e-07 |
| section_01 | 902 | 1.47e-05 | 7.17e-07 |
| section_02 | 902 | 5.33e-06 | 9.29e-07 |

The differences are floating-point/serialization precision differences, not evidence that validation or test recordings contributed to normalization.

**Conclusion:** normalization statistics are confirmed to have been calculated only from training-normal data.

## Threshold and test-leakage verification

For each section, `src/exp_a_evaluate.py`:

1. Reconstructs the 902/101 normal split with seed 42.
2. Scores only the 101 normal validation recordings using the frozen Experiment A checkpoint.
3. Selects the threshold at NumPy percentile 95 of those validation-normal reconstruction errors.
4. Scores the source and target test files only after the section threshold is fixed.
5. Uses test labels solely for the resulting metrics and ROC-AUC.

The Experiment A threshold is separate for each section. The recorded threshold values are:

| Section | 95th-percentile normal-validation threshold |
|---|---:|
| section_00 | 0.0575966761 |
| section_01 | 0.0616629533 |
| section_02 | 0.0579543859 |

The source and target data were not used to calculate these thresholds. The evaluation script contains no target/source threshold search or percentile sensitivity-driven tuning.

The existing `VALIDATION_THRESHOLD_DETAILS.csv` also documents `test_data_used_for_threshold=False` and `test_labels_used_for_threshold=False` across the recorded threshold analyses.

**Conclusion:** test data and test labels were not used for threshold selection or model tuning. The source and target test sets were held out evaluation sets.

## Remaining weaknesses

1. **Target section 02 is not operationally usable.** It has ROC-AUC 0.5565 and zero recall, precision, and F1 at the fixed threshold.
2. **Overall target recall remains low.** Experiment A detects 58/300 target anomalies at the fixed 95th-percentile operating point, or 19.33%, so 242 target anomalies are missed.
3. **The macro target AUC gain is marginal.** The bootstrap interval [-0.0065, +0.0567] includes zero.
4. **Section 02 training reached the epoch budget.** The best section 02 checkpoint is epoch 29 of 30 and may benefit from retraining, but no retraining is performed in this review.
5. **Small test strata.** Each section/domain stratum contains 100 normal and 100 anomalous recordings. Bootstrap intervals do not capture machine, session, seed, or independent dataset replication uncertainty.
6. **Threshold discreteness.** The empirical 95th percentile creates a coarse target FPR/recall operating point and should not be assumed to preserve the nominal 5% rate on every section or domain.
7. **No source/target calibration comparison.** Target section 02 has a 0.0000 FPR but misses every anomaly, illustrating the risk of interpreting low FPR alone as good performance.
8. **Interim model status.** Experiments B and C have subsequent repository artifacts, but the audited recommendation remains interim and Experiment D or scoring variants may still alter the best-model conclusion.

## Recommended disposition

Experiment A is the best source/target macro-performing MFCC CNN baseline variant currently reviewed, but the evidence is not sufficient for a production replacement in isolation:

- Keep Experiment A as the current best model and reference result.
- Do not deploy with the current section 02 threshold behavior without a dedicated review or retraining.
- Do not claim a statistically significant target macro AUC improvement.
- Preserve all existing checkpoints and reports; no further experiment or implementation is authorized by this Phase 1 review.
