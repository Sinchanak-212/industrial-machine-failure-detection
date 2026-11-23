# MODEL_AUDIT.md

Audit date: 2026-11-15  
Auditor: Kiro  
Scope: AURALIS industrial machine failure detection — MIMII DUE fan subset

---

## 1. Pipeline consistency

### 1.1 Audio loading and resampling

| Stage | File | Sample rate | Mono conversion | Resampling |
|---|---|---|---|---|
| Cache build | `src/process_mfcc_dataset.py` | 16 000 Hz | channel mean | librosa.resample |
| CNN training | `src/train_mfcc_sections.py` | reads cache | — | — |
| CNN evaluation | `src/evaluate_mfcc_sections.py` | 16 000 Hz | channel mean | librosa.resample |
| Isolation Forest eval | `src/evaluate_isolation_forest.py` | 16 000 Hz | channel mean | librosa.resample |
| Temporal tail | `src/experimental_temporal_tail.py` | 16 000 Hz | channel mean | librosa.resample |
| App inference | `app/inference.py` | 16 000 Hz | channel mean | librosa.resample |
| Final evaluation | `src/evaluate_final.py` | imports from preprocessing.py | — | — |

**Result: consistent.** All stages agree on 16 kHz, mono, same resampling library.

### 1.2 MFCC parameters

| Parameter | Value | Consistent? |
|---|---|---|
| n_mfcc | 40 | Yes — all stages |
| n_fft | 1024 | Yes — all stages |
| hop_length | 256 | Yes — all stages |
| Feature shape | (40, 626) | Yes — verified at runtime |

**Result: consistent.** Live-extracted MFCC shape (40, 626) matches cache shape exactly for training, source-test, and target-test files (all files are 10 s at 16 kHz already; no resampling required in practice).

### 1.3 Normalization

**Current scheme:** a single scalar `mean` and scalar `std` computed over all coefficients and all frames of the training split for that section. The checkpoint stores these two scalars. Training, evaluation, and inference all apply `(x - mean) / (std + 1e-8)` identically.

**Result: consistent.** No mismatch between training, evaluation, and inference stages.

---

## 2. Issues found

### Issue 1 (CRITICAL): Global scalar normalization mis-scales MFCC coefficients

**What is happening.** MFCC coefficient 0 (C0) is the log-energy term. Its mean for section 00 is approximately −318 and its standard deviation across training is ≈ 23.7. By contrast C39 (the highest cepstral coefficient) has a mean near 0 and a std of ≈ 4.2. After global scalar normalization the energy-weighted C0 drives the reconstruction loss, while the higher cepstral coefficients — which carry fine spectral shape information used to distinguish operating conditions — are compressed into a narrow range near zero.

**Measured values (section 00 training data):**

| Statistic | C0 | C1 | Mean of C1–C39 |
|---|---|---|---|
| Mean | −317.7 | ≈ −80 | varies widely |
| Std | 23.7 | 22.4 | 7.4 |
| Std ratio vs global std (52.5) | 0.45 | 0.43 | 0.14 |

The per-coefficient mean range is [−318, +85] — a spread of 403 units — while the global std is only 52.5. This means low-index coefficients are nowhere near zero-mean after the shared-scalar normalization, putting them at different absolute scales than the higher coefficients.

**Why this hurts anomaly detection.** The MSE reconstruction loss is summed over all 40 × 626 = 25 040 elements. Coefficients with higher absolute values contribute more to the loss whether or not they carry anomaly-relevant information. A per-coefficient (or per-coefficient-per-frame) normalization would equalize each coefficient's contribution and force the autoencoder to reconstruct fine spectral structure, not just the dominant energy coefficient.

**What per-coefficient normalization looks like.** For section 00:

| | Per-coeff mean range | Per-coeff std range |
|---|---|---|
| Before norm | [−318, +85] | [4.2, 23.7] |
| After per-coeff norm | [0, 0] for each | [1, 1] for each |

**Recommendation.** Replace the global scalar with a per-coefficient mean and std (shape (40, 1)) computed on the training split. Store these arrays in the checkpoint in place of the two scalars. This is the normalization used in MIMII DUE baseline implementations.

---

### Issue 2 (SIGNIFICANT): Architecture is too shallow for the input resolution

**Current architecture.** The encoder applies three Conv2d layers with stride 2, reducing a (1, 40, 626) input to a bottleneck of shape (64, 5, 79). The decoder mirrors this with three ConvTranspose2d layers. Total trainable parameters: ≈ 198 K.

**Problem.** The bottleneck is very large relative to the input: 64 × 5 × 79 = 25 280 elements, almost exactly equal to the 40 × 626 = 25 040 input elements. An autoencoder with a bottleneck of the same size as the input can memorize training recordings without learning a compact representation of normality, which is what anomaly detection requires. With a small bottleneck the autoencoder is forced to encode only the most regular patterns in normal data; anomalous recordings are then reconstructed poorly because the learned representation does not cover them.

**Evidence.** Section 02's training curve reaches epoch 30 without converging (best epoch = 30), suggesting the model has not fully saturated its capacity. Section 00 and 01 converge at epochs 27 and 28. All have very small validation losses (≈ 0.003), which is consistent with near-perfect memorization of normal training recordings rather than a compact normal-only representation.

**Recommendation.** Add a fourth encoder layer to reach a bottleneck of (128, 3, 40) = 15 360 elements, or use a fully connected bottleneck of fixed dimension (e.g., 128 or 256 units) after the convolutional stack. This forces the model to compress more aggressively.

---

### Issue 3 (MODERATE): Reconstruction loss is mean over all elements

**Current scheme.** `torch.mean((reconstructed - x) ** 2)` averages over all 40 × 626 elements. This reduces the anomaly score to a single scalar and is dominated by the high-energy low-index coefficients (see Issue 1). Even after fixing normalization, a mean score dilutes brief or spatially localized anomalies.

**Evidence.** The existing EXPERIMENT_SUMMARY.md records that the temporal-tail score (mean of the highest-error 10% of frames) increases target recall from 5.67 % to 9.33 % at the same FPR, which confirms that frame-level aggregation captures anomaly signal that the global mean discards. Its lower ROC-AUC (0.5603 vs 0.6091) is because it scores anomalies well in the right tail but ranks them inconsistently versus normals across the whole score range, suggesting the base representation is still too weak.

**Recommendation.** After fixing normalization and representation, re-evaluate both mean and frame-level aggregation strategies.

---

### Issue 4 (MODERATE): No delta or delta-delta MFCC features

**Current scheme.** Only static MFCC coefficients. Fan anomalies in MIMII DUE include speed variation, bearing wear, and imbalance — phenomena that show up as changes over time (temporal dynamics) rather than as a shifted static spectrum.

**Recommendation.** Append delta (velocity) and delta-delta (acceleration) MFCC features, expanding the feature map from (40, 626) to (120, 626). This is a standard extension and directly addresses temporal anomalies without changing the architecture class.

---

### Issue 5 (LOW): Hardcoded thresholds in `app/inference.py`

**Current state.** `THRESHOLDS` is a dict of three hardcoded float literals in `app/inference.py`. These were calibrated on a previous run and do not update when new models are saved.

**Risk.** If the model is retrained, inference silently uses stale thresholds.

**Recommendation.** Load the threshold from each checkpoint or from a separate `thresholds.json` written alongside the checkpoint. This requires no architecture change.

---

### Issue 6 (LOW): Section 02 model did not converge within epoch budget

**Evidence.** Best epoch for section 02 is 30 out of 30 — the last epoch — meaning training was still improving when it stopped. Section 00 and 01 converged at epochs 27 and 28. Section 02 has the lowest target ROC-AUC among the three (0.5824).

**Recommendation.** Train section 02 for more epochs (e.g., 60) with early stopping on validation loss.

---

## 3. What is working correctly

- Audio loading, resampling, and MFCC extraction are identical across all pipeline stages (training, evaluation, inference). No mismatch exists here.
- The train/validation/test split is seeded and reproducible. Validation indices are correctly derived from normal training recordings only.
- Thresholds are calibrated on the normal validation split, not on test labels.
- Checkpoint normalization values are stored with the model and loaded consistently in all evaluation and inference scripts.
- The Isolation Forest pipeline (feature extraction, scaling, threshold saving/loading) is internally consistent.
- The Streamlit dashboard is decoupled from training and reads only from `app/inference.py`. It does not need to change to support new models.

---

## 4. Root cause summary

The weak anomaly detection (target ROC-AUC ≈ 0.61, recall ≈ 5.7 % at 95th-percentile threshold) has three likely contributing causes, in order of estimated impact:

1. **Global scalar normalization** (Issue 1): the autoencoder is dominated by MFCC C0 and does not learn fine spectral structure. Fixing this alone may meaningfully shift AUC.
2. **Insufficient bottleneck compression** (Issue 2): the latent representation is as large as the input, reducing pressure to generalize normality.
3. **No temporal dynamics** (Issue 4): static MFCC misses velocity-type anomalies.

Issues 3, 5, and 6 are secondary and addressable in the same experimental pass.

---

## 5. Experiment plan (proposed sequence)

Each experiment builds on the previous and is isolated in its own directory. No existing checkpoints or reports are modified.

### Experiment A — Per-coefficient normalization (the right fix first)

**Change:** Replace the global scalar with per-coefficient mean and std (shape `(40, 1)`). Keep the existing CNN architecture and all other hyperparameters. Retrain from scratch. Evaluate against the existing baseline.

**Hypothesis:** Equalizing coefficient scales will improve the autoencoder's reconstruction of higher cepstral coefficients and increase anomaly separation.

**Expected effort:** one training run × 3 sections × 30 epochs ≈ same wall time as the existing training.

**Directory:** `models/exp_a_per_coeff_norm/`, `reports/exp_a/`

---

### Experiment B — Deeper bottleneck (after A)

**Change:** Add a fourth encoder/decoder stage and a linear bottleneck of 128 or 256 dimensions. Keep per-coefficient normalization from Experiment A.

**Hypothesis:** A smaller bottleneck forces the model to encode only the most consistent normal patterns, increasing reconstruction error on anomalies.

**Expected effort:** slightly longer training due to deeper architecture; still fits in 4 GB VRAM at batch size 8.

**Directory:** `models/exp_b_deep_bottleneck/`, `reports/exp_b/`

---

### Experiment C — Delta + delta-delta MFCC features (after A or B)

**Change:** Stack static, delta, and delta-delta MFCC into (120, 626) features. Adjust the first Conv2d input channels if needed. Use per-coefficient normalization over all 120 feature rows.

**Hypothesis:** Temporal dynamics will improve detection of speed-related anomalies.

**Expected effort:** reprocess feature cache; retrain; same training duration.

**Directory:** `models/exp_c_delta_mfcc/`, `reports/exp_c/`

---

### Experiment D — Log-Mel Spectrogram Autoencoder (independent path)

**Change:** Use `preprocessing.py`'s existing `extract_mel_spectrogram()` (128 Mel bins, dB scale) with per-frequency-bin normalization. Train the same (or deeper) CNN autoencoder architecture.

**Rationale:** Mel spectrograms preserve fine temporal structure that MFCC discards via the DCT. MIMII DUE DCASE 2021 baselines use Mel spectrograms as the primary feature.

**Directory:** `models/exp_d_logmel/`, `reports/exp_d/`

---

### Experiment E — Alternative scoring (after best representation is chosen)

**Change:** Compare mean, frame-P95, high-percentile, and feature-space scoring using whichever representation experiment scored best.

**Rationale:** Even a good representation benefits from a scoring strategy that localizes the anomaly signal.

---

**Stop condition.** If Experiment A raises target macro ROC-AUC to ≥ 0.70, Experiments B and C are still run for completeness but the bar for replacing the production model rises. If AUC remains below 0.65 after A and B, Experiment D is prioritized over C.

---

## 6. Preservation checklist

All new work goes into separate directories. The following are read-only inputs:

- `models/best_autoencoder.pth`
- `models/normalization.npz`
- `models/mfcc_section_models/`
- `models/section_models/`
- `models/isolation_forest/`
- `reports/` (all existing CSVs and PNGs)
- `app/inference.py` (unchanged until new model is validated)

New checkpoints: `models/exp_a_*/`, `models/exp_b_*/`, etc.  
New reports: `reports/exp_a/`, `reports/exp_b/`, etc.
