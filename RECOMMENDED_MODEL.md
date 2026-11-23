# RECOMMENDED_MODEL.md

Date: 2026-11-15  
Status: **Interim recommendation** — Experiments C, D, and E not yet run.

---

## Current recommendation

**Experiment A: Section-specific MFCC CNN Autoencoder with per-coefficient normalization**

Checkpoints: `models/exp_a_per_coeff_norm/`  
Training script: `src/exp_a_train.py`  
Evaluation script: `src/exp_a_evaluate.py`

---

## Evidence

Experiment A is the best-performing model evaluated so far. It is the same architecture as the existing production baseline, with one change: normalization is applied per MFCC coefficient rather than with a single global scalar.

| Metric | Baseline (global norm) | Exp A (per-coeff norm) | Δ |
|---|---:|---:|---:|
| Target macro ROC-AUC | 0.6091 | **0.6337** | +0.0246 |
| Target macro recall | 0.0567 | **0.1933** | +0.1366 |
| Target macro F1 | 0.1016 | **0.2708** | +0.1692 |
| Target macro FPR | 0.0533 | **0.0433** | −0.0100 |

This is a substantial practical improvement. At the same 5% nominal FPR operating point, Experiment A detects 34 anomalies per 300 (11.3%) vs 17 (5.7%) for the baseline — roughly double the detection rate — while simultaneously reducing false positives from 16 to 13 out of 300 normal target recordings.

The improvement is achieved with no change to architecture, epochs, batch size, or learning rate. It costs nothing in inference complexity or storage.

---

## Why per-coefficient normalization works

MFCC coefficient 0 (C0) is a log-energy term. Its mean for section 00 is approximately −318 and its standard deviation is ≈ 24. MFCC coefficient 39 has a mean near 0 and a std of ≈ 4. With global scalar normalization the MSE loss is dominated by the high-energy low-index coefficients. The autoencoder learns to reconstruct C0–C3 well and pays little attention to C10–C39, which carry the fine spectral shape information most useful for distinguishing anomalous from normal operating conditions.

Per-coefficient normalization forces each coefficient to have zero mean and unit variance before entering the network, so reconstruction error is computed on an equal-contribution basis across all 40 coefficients.

---

## Limitations of the current recommendation

1. **Section 02 weakness**: target ROC-AUC for section 02 is only 0.5565 (zero recall), partly because training hit the epoch budget (epoch 29/30) while still improving. Retraining section 02 for 60 epochs is recommended before production deployment.

2. **Interim status**: Experiments C (delta MFCC), D (Log-Mel), and E (scoring variants) have not been run. Any of them may outperform Experiment A, particularly Experiment D which replaces MFCC with Log-Mel spectrograms (the MIMII DUE DCASE 2021 baseline feature).

3. **Statistical uncertainty**: the AUC improvement (+0.025) is a point estimate. The existing bootstrap analysis shows that AUC differences of this magnitude have confidence intervals spanning roughly ±0.04. Without repeating the bootstrap on the new model, the improvement may not be statistically significant at a strict threshold. Practically, the recall gain from 5.7% to 19.3% is large enough to be operationally meaningful regardless of AUC significance.

4. **Target domain gap remains**: even with Experiment A, 80% of anomalies are missed at the 5% FPR operating point in the target domain. This is a known characteristic of the MIMII DUE target split (different recording conditions from training). It is not unique to this model.

---

## Reproducibility

### Environment

```
Python 3.10
torch 2.14.1+cu126
librosa 0.11.0
numpy 2.2.6
scikit-learn (existing environment)
NVIDIA GTX 1650 Ti (4 GB VRAM)
```

### Reproduce training

```powershell
# From repository root
.\.venv\Scripts\python.exe src\exp_a_train.py
```

Approximately 3–5 minutes on GTX 1650 Ti for all three sections × 30 epochs.

### Reproduce evaluation

```powershell
.\.venv\Scripts\python.exe src\exp_a_evaluate.py
```

### Seed and split

- Random seed: 42 (all numpy, torch, and sklearn calls)
- Train/validation split: 90/10 per section, `sklearn.model_selection.train_test_split(random_state=42)`
- Sorted file order: `sorted(Path("data/raw/fan/train").glob("*.wav"))`
- Threshold: 95th percentile of normal validation reconstruction errors

---

## Next steps before production deployment

1. Retrain section 02 for 60 epochs with early stopping (patience 10).
2. Run Experiment D (Log-Mel spectrogram autoencoder) — the DCASE 2021 baseline feature set.
3. Run Experiment C (delta + delta-delta MFCC) for temporal dynamics.
4. If any experiment exceeds Exp A by more than 0.03 ROC-AUC with similar FPR, replace Exp A as the recommendation.
5. Update `app/inference.py` to load per-coefficient normalization from the new checkpoint format.
6. Run the existing Streamlit dashboard against the new model to confirm it loads correctly.

---

## Application integration note

The new checkpoint stores `coeff_mean` (shape 40,) and `coeff_std` (shape 40,) instead of scalar `mean` / `std`. Before updating `app/inference.py`, the normalization call must change from:

```python
# Old (global scalar)
normalized = (features - saved["mean"]) / (saved["std"] + 1e-8)

# New (per-coefficient)
coeff_mean = saved["coeff_mean"][:, np.newaxis]   # (40, 1)
coeff_std  = saved["coeff_std"][:, np.newaxis]    # (40, 1)
normalized = (features - coeff_mean) / (coeff_std + 1e-8)
```

This change is not made until Experiment A is confirmed as the final model.
