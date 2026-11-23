"""
Experiment A evaluation: per-coefficient MFCC normalization.

Evaluates the three section-specific autoencoders trained in exp_a_train.py
against:
  - source_test  (600 recordings)
  - target_test  (600 recordings)

For each section the threshold is the 95th percentile of validation-normal
reconstruction errors, identical to the baseline protocol.

Outputs (reports/exp_a/):
  predictions_source.csv  — per-recording scores and predictions, source test
  predictions_target.csv  — per-recording scores and predictions, target test
  metrics.csv             — per-section and macro metrics for both test sets
  confusion_matrices.png
  roc_curves.png
  score_distributions.png

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_a_evaluate.py
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CNN_Autoencoder


ROOT         = Path(__file__).resolve().parents[1]
TRAIN_DIR    = ROOT / "data" / "raw" / "fan" / "train"
SOURCE_DIR   = ROOT / "data" / "raw" / "fan" / "source_test"
TARGET_DIR   = ROOT / "data" / "raw" / "fan" / "target_test"
FEATURE_PATH = ROOT / "data" / "processed" / "fan_train_mfcc.npy"
MODEL_DIR    = ROOT / "models" / "exp_a_per_coeff_norm"
OUTPUT_DIR   = ROOT / "reports" / "exp_a"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE  = 16000
N_MFCC       = 40
N_FFT        = 1024
HOP_LENGTH   = 256
SECTIONS     = ["section_00", "section_01", "section_02"]
SEED         = 42
THRESHOLD_PERCENTILE = 95

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def extract_mfcc(path):
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
    return librosa.feature.mfcc(
        y=audio.astype(np.float32),
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )


def normalize(mfcc, coeff_mean, coeff_std):
    """Per-coefficient normalization, coeff_mean/coeff_std shape (40,)."""
    m = coeff_mean[:, np.newaxis].astype(np.float32)  # (40, 1)
    s = coeff_std[:, np.newaxis].astype(np.float32)   # (40, 1)
    return (mfcc.astype(np.float32) - m) / (s + 1e-8)


def reconstruction_error(model, normalized_mfcc):
    x = torch.from_numpy(normalized_mfcc).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        r = model(x)
        return torch.mean((r - x) ** 2).item()


def metrics_row(y_true, scores, threshold, dataset, section):
    y_pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "dataset": dataset,
        "section": section,
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, scores),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "n": len(y_true),
    }


# ---------------------------------------------------------------------------
# load training features and file list (for split reconstruction)
# ---------------------------------------------------------------------------
features   = np.load(FEATURE_PATH, mmap_mode="r")
train_files = sorted(TRAIN_DIR.glob("*.wav"))
assert len(features) == len(train_files), "Feature/file count mismatch!"

all_source_rows = []
all_target_rows = []
metrics_rows    = []

# ---------------------------------------------------------------------------
# per-section evaluation
# ---------------------------------------------------------------------------
for section in SECTIONS:

    print(f"\n{'='*50}")
    print(f"Evaluating Experiment A: {section}")
    print("="*50)

    # --- load checkpoint ---
    ckpt_path = MODEL_DIR / f"{section}_autoencoder.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run exp_a_train.py first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Verify this is a per-coefficient checkpoint
    if "coeff_mean" not in ckpt:
        raise ValueError(f"{ckpt_path} does not contain per-coefficient normalization. Re-run exp_a_train.py.")

    coeff_mean = ckpt["coeff_mean"]   # (40,)
    coeff_std  = ckpt["coeff_std"]    # (40,)
    best_epoch = ckpt["epoch"]
    val_loss   = ckpt["val_loss"]

    model = CNN_Autoencoder().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"  Checkpoint: epoch {best_epoch}, val_loss {val_loss:.6f}")
    print(f"  Coeff mean range: [{coeff_mean.min():.3f}, {coeff_mean.max():.3f}]")
    print(f"  Coeff std  range: [{coeff_std.min():.3f},  {coeff_std.max():.3f}]")

    # --- validation threshold (normal-only) ---
    sec_indices = [i for i, f in enumerate(train_files) if section in f.name]
    _, val_indices = train_test_split(sec_indices, test_size=0.10, random_state=SEED)

    val_errors = []
    with torch.no_grad():
        for idx in val_indices:
            norm = normalize(features[idx], coeff_mean, coeff_std)
            val_errors.append(reconstruction_error(model, norm))

    threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))
    val_fp = int(np.sum(np.array(val_errors) > threshold))
    print(f"  Validation threshold ({THRESHOLD_PERCENTILE}th pct): {threshold:.7f}")
    print(f"  Validation FP: {val_fp}/{len(val_indices)} ({val_fp/len(val_indices)*100:.1f}%)")

    # --- score both test sets ---
    for dataset, test_dir in [("source_test", SOURCE_DIR), ("target_test", TARGET_DIR)]:

        test_files = sorted(f for f in test_dir.glob("*.wav") if section in f.name)

        if len(test_files) != 200:
            raise ValueError(f"Expected 200 {dataset} files for {section}, got {len(test_files)}")
        n_anom = sum(1 for f in test_files if "anomaly" in f.name)
        if n_anom != 100:
            raise ValueError(f"Expected 100 anomalous files for {section}/{dataset}, got {n_anom}")

        rows = []
        with torch.no_grad():
            for f in test_files:
                mfcc_live = extract_mfcc(f)
                norm = normalize(mfcc_live, coeff_mean, coeff_std)
                score = reconstruction_error(model, norm)
                actual = 1 if "anomaly" in f.name else 0
                rows.append({
                    "experiment": "exp_a_per_coeff_norm",
                    "dataset": dataset,
                    "section": section,
                    "filename": f.name,
                    "actual": actual,
                    "score": score,
                    "threshold": threshold,
                    "predicted": int(score > threshold),
                })

        df = pd.DataFrame(rows)
        y_true = df["actual"].to_numpy()
        scores = df["score"].to_numpy()

        row = metrics_row(y_true, scores, threshold, dataset, section)
        metrics_rows.append(row)

        print(f"  {dataset} | ROC-AUC {row['roc_auc']:.4f} | "
              f"Recall {row['recall']:.4f} | FPR {row['fpr']:.4f} | "
              f"F1 {row['f1']:.4f}")

        if dataset == "source_test":
            all_source_rows.extend(rows)
        else:
            all_target_rows.extend(rows)


# ---------------------------------------------------------------------------
# macro averages
# ---------------------------------------------------------------------------
metrics_df = pd.DataFrame(metrics_rows)

for dataset in ["source_test", "target_test"]:
    sub = metrics_df[metrics_df["dataset"] == dataset]
    macro_scalars = {
        "roc_auc": sub["roc_auc"].mean(),
        "accuracy": sub["accuracy"].mean(),
        "precision": sub["precision"].mean(),
        "recall": sub["recall"].mean(),
        "f1": sub["f1"].mean(),
        "fpr": sub["fpr"].mean(),
        "tp": sub["tp"].sum(),
        "tn": sub["tn"].sum(),
        "fp": sub["fp"].sum(),
        "fn": sub["fn"].sum(),
        "n": sub["n"].sum(),
        "threshold": float("nan"),
    }
    metrics_rows.append({
        "dataset": dataset,
        "section": "macro",
        **macro_scalars,
    })

metrics_df = pd.DataFrame(metrics_rows)

# ---------------------------------------------------------------------------
# save CSVs
# ---------------------------------------------------------------------------
pd.DataFrame(all_source_rows).to_csv(OUTPUT_DIR / "predictions_source.csv", index=False)
pd.DataFrame(all_target_rows).to_csv(OUTPUT_DIR / "predictions_target.csv", index=False)
metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
print("\nCSVs saved to", OUTPUT_DIR)

# ---------------------------------------------------------------------------
# print summary table
# ---------------------------------------------------------------------------
macro = metrics_df[metrics_df["section"] == "macro"]
print("\n========== Experiment A macro results ==========")
print(macro[["dataset", "roc_auc", "accuracy", "precision", "recall", "f1", "fpr"]].round(4).to_string(index=False))

per_sec = metrics_df[metrics_df["section"] != "macro"]
print("\n========== Per-section target-test ==========")
print(per_sec[per_sec["dataset"] == "target_test"][
    ["section", "roc_auc", "precision", "recall", "f1", "fpr"]
].round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# baseline comparison (from existing reports)
# ---------------------------------------------------------------------------
baseline_path = ROOT / "reports" / "FINAL_RESULTS.csv"
if baseline_path.exists():
    baseline = pd.read_csv(baseline_path)
    mfcc_baseline = baseline[
        (baseline["experiment"] == "Section-specific MFCC CNN") &
        (baseline["section"] == "macro")
    ][["dataset", "roc_auc", "accuracy", "precision", "recall", "f1"]].copy()
    mfcc_baseline.insert(0, "model", "baseline_mfcc_cnn")
    exp_a_macro = macro[["dataset", "roc_auc", "accuracy", "precision", "recall", "f1"]].copy()
    exp_a_macro.insert(0, "model", "exp_a_per_coeff_norm")
    comparison = pd.concat([mfcc_baseline, exp_a_macro], ignore_index=True)
    comparison.to_csv(OUTPUT_DIR / "baseline_comparison.csv", index=False)
    print("\n========== Baseline vs Experiment A ==========")
    print(comparison.round(4).to_string(index=False))
else:
    print(f"\nBaseline FINAL_RESULTS.csv not found at {baseline_path}; skipping comparison.")

# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
target_preds = pd.DataFrame(all_target_rows)

# --- confusion matrices ---
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, section in zip(axes[:3], SECTIONS):
    sub = target_preds[target_preds["section"] == section]
    cm = confusion_matrix(sub["actual"], sub["predicted"], labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{section}\n(Exp A per-coeff norm)")
    ax.set_xticks([0, 1], ["Normal", "Anomaly"], rotation=30, ha="right")
    ax.set_yticks([0, 1], ["Normal", "Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black")

cm_all = confusion_matrix(target_preds["actual"], target_preds["predicted"], labels=[0, 1])
axes[3].imshow(cm_all, cmap="Blues")
axes[3].set_title("All sections\n(Exp A per-coeff norm)")
axes[3].set_xticks([0, 1], ["Normal", "Anomaly"], rotation=30, ha="right")
axes[3].set_yticks([0, 1], ["Normal", "Anomaly"])
axes[3].set_xlabel("Predicted"); axes[3].set_ylabel("Actual")
for r in range(2):
    for c in range(2):
        axes[3].text(c, r, str(cm_all[r, c]), ha="center", va="center", color="black")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=180)
plt.close(fig)

# --- ROC curves (source and target) ---
source_preds = pd.DataFrame(all_source_rows)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (preds, dset) in zip(axes, [(source_preds, "source_test"), (target_preds, "target_test")]):
    for section in SECTIONS:
        sub = preds[preds["section"] == section]
        fpr_arr, tpr_arr, _ = roc_curve(sub["actual"], sub["score"])
        auc = roc_auc_score(sub["actual"], sub["score"])
        ax.plot(fpr_arr, tpr_arr, label=f"{section} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1], "--", color="gray", linewidth=1)
    ax.set_title(dset.replace("_", " ").title())
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
fig.suptitle("Experiment A: Per-coefficient MFCC norm — ROC curves")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "roc_curves.png", dpi=180)
plt.close(fig)

# --- score distributions (target test per section) ---
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, section in zip(axes, SECTIONS):
    sub = target_preds[target_preds["section"] == section]
    normal_scores  = sub.loc[sub["actual"] == 0, "score"].to_numpy()
    anomaly_scores = sub.loc[sub["actual"] == 1, "score"].to_numpy()
    boxes = ax.boxplot(
        [normal_scores, anomaly_scores],
        tick_labels=["Normal", "Anomaly"],
        patch_artist=True,
        showfliers=False,
    )
    for box, color in zip(boxes["boxes"], ["#54A24B", "#E45756"]):
        box.set_facecolor(color); box.set_alpha(0.65)
    threshold_val = target_preds[target_preds["section"] == section]["threshold"].iloc[0]
    ax.axhline(threshold_val, color="black", linestyle="--", linewidth=1, label=f"Threshold={threshold_val:.5f}")
    ax.set_title(section); ax.set_ylabel("Reconstruction error"); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
fig.suptitle("Experiment A: Target-test score distributions (per-coeff norm)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "score_distributions.png", dpi=180)
plt.close(fig)

print(f"\nPlots saved to {OUTPUT_DIR}")
print("\nExperiment A evaluation complete.")
