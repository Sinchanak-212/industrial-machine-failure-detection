"""
Experiment C evaluation: delta + delta-delta MFCC with per-row normalization.

Compares against Experiment A (the current best) and the original baseline.
Outputs: reports/exp_c/

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_c_evaluate.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_curve,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CNN_Autoencoder


ROOT         = Path(__file__).resolve().parents[1]
TRAIN_DIR    = ROOT / "data" / "raw" / "fan" / "train"
SOURCE_DIR   = ROOT / "data" / "raw" / "fan" / "source_test"
TARGET_DIR   = ROOT / "data" / "raw" / "fan" / "target_test"
FEATURE_PATH = ROOT / "data" / "processed" / "fan_train_mfcc_delta.npy"
MODEL_DIR    = ROOT / "models" / "exp_c_delta_mfcc"
OUTPUT_DIR   = ROOT / "reports" / "exp_c"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
N_MFCC = 40; N_FFT = 1024; HOP_LENGTH = 256
SECTIONS = ["section_00", "section_01", "section_02"]
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)


def extract_delta_mfcc(path):
    """Extract stacked [MFCC | delta | delta-delta] -> (120, 626)."""
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
    mfcc   = librosa.feature.mfcc(y=audio.astype(np.float32), sr=SAMPLE_RATE,
                                    n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta  = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    return np.vstack([mfcc, delta, delta2])


def normalize(feat, row_mean, row_std):
    m = row_mean[:, np.newaxis].astype(np.float32)
    s = row_std[:, np.newaxis].astype(np.float32)
    return (feat.astype(np.float32) - m) / (s + 1e-8)


def reconstruction_error(model, norm_feat):
    x = torch.from_numpy(norm_feat).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        r = model(x)
        return torch.mean((r - x) ** 2).item()


def metrics_row(y_true, scores, threshold, dataset, section):
    y_pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "dataset": dataset, "section": section, "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, scores),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn), "n": len(y_true),
    }


features    = np.load(FEATURE_PATH, mmap_mode="r")
train_files = sorted(TRAIN_DIR.glob("*.wav"))
assert len(features) == len(train_files)

all_source_rows, all_target_rows, metrics_rows = [], [], []

for section in SECTIONS:
    print(f"\n{'='*50}\nEvaluating Exp C: {section}")

    ckpt_path = MODEL_DIR / f"{section}_autoencoder.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}. Run exp_c_train.py first.")

    ckpt     = torch.load(ckpt_path, map_location=device, weights_only=False)
    row_mean = ckpt["row_mean"]
    row_std  = ckpt["row_std"]
    n_feat   = ckpt.get("n_features", 120)

    if n_feat != 120:
        raise ValueError(f"Expected 120-row features, checkpoint says {n_feat}")

    model = CNN_Autoencoder().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"  Checkpoint: epoch {ckpt['epoch']}, val_loss {ckpt['val_loss']:.6f}")
    print(f"  Feature: {ckpt.get('feature','?')}, norm: {ckpt.get('normalization','?')}")

    # Validation threshold (normal-only)
    sec_idx = [i for i, f in enumerate(train_files) if section in f.name]
    _, val_idx = train_test_split(sec_idx, test_size=0.10, random_state=SEED)

    val_errors = [
        reconstruction_error(model, normalize(features[i], row_mean, row_std))
        for i in val_idx
    ]
    threshold = float(np.percentile(val_errors, 95))
    val_fp = int(np.sum(np.array(val_errors) > threshold))
    print(f"  Val threshold (95th pct): {threshold:.7f} | FP: {val_fp}/{len(val_idx)}")

    for dataset, test_dir in [("source_test", SOURCE_DIR), ("target_test", TARGET_DIR)]:
        test_files = sorted(f for f in test_dir.glob("*.wav") if section in f.name)
        assert len(test_files) == 200

        rows = []
        with torch.no_grad():
            for f in test_files:
                feat  = extract_delta_mfcc(f)
                norm  = normalize(feat, row_mean, row_std)
                score = reconstruction_error(model, norm)
                actual = 1 if "anomaly" in f.name else 0
                rows.append({
                    "experiment": "exp_c_delta_mfcc",
                    "dataset": dataset, "section": section,
                    "filename": f.name, "actual": actual,
                    "score": score, "threshold": threshold,
                    "predicted": int(score > threshold),
                })

        df  = pd.DataFrame(rows)
        row = metrics_row(df["actual"].to_numpy(), df["score"].to_numpy(), threshold, dataset, section)
        metrics_rows.append(row)
        print(f"  {dataset} | ROC-AUC {row['roc_auc']:.4f} | Recall {row['recall']:.4f} | F1 {row['f1']:.4f} | FPR {row['fpr']:.4f}")
        (all_source_rows if dataset == "source_test" else all_target_rows).extend(rows)

# Macro averages
metrics_df = pd.DataFrame(metrics_rows)
for dataset in ["source_test", "target_test"]:
    sub = metrics_df[metrics_df["dataset"] == dataset]
    metrics_rows.append({
        "dataset": dataset, "section": "macro",
        **{k: sub[k].mean() for k in ["roc_auc","accuracy","precision","recall","f1","fpr"]},
        **{k: int(sub[k].sum()) for k in ["tp","tn","fp","fn","n"]},
        "threshold": float("nan"),
    })

metrics_df = pd.DataFrame(metrics_rows)

# Save CSVs
pd.DataFrame(all_source_rows).to_csv(OUTPUT_DIR / "predictions_source.csv", index=False)
pd.DataFrame(all_target_rows).to_csv(OUTPUT_DIR / "predictions_target.csv", index=False)
metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

# Full comparison: baseline + Exp A + Exp C
baseline_path = ROOT / "reports" / "FINAL_RESULTS.csv"
exp_a_path    = ROOT / "reports" / "exp_a" / "metrics.csv"

rows_comp = []
if baseline_path.exists():
    bl = pd.read_csv(baseline_path)
    for ds in ["source_test","target_test"]:
        r = bl[(bl["experiment"]=="Section-specific MFCC CNN") & (bl["section"]=="macro") & (bl["dataset"]==ds)]
        if not r.empty:
            rows_comp.append({"model":"baseline_mfcc_cnn","dataset":ds,
                              **r[["roc_auc","accuracy","precision","recall","f1"]].iloc[0].to_dict()})

if exp_a_path.exists():
    ea = pd.read_csv(exp_a_path)
    for ds in ["source_test","target_test"]:
        r = ea[(ea["section"]=="macro") & (ea["dataset"]==ds)]
        if not r.empty:
            rows_comp.append({"model":"exp_a_per_coeff_norm","dataset":ds,
                              **r[["roc_auc","accuracy","precision","recall","f1"]].iloc[0].to_dict()})

macro = metrics_df[metrics_df["section"]=="macro"]
for _, r in macro.iterrows():
    rows_comp.append({"model":"exp_c_delta_mfcc","dataset":r["dataset"],
                     **{k: r[k] for k in ["roc_auc","accuracy","precision","recall","f1"]}})

comp_df = pd.DataFrame(rows_comp)
comp_df.to_csv(OUTPUT_DIR / "three_model_comparison.csv", index=False)

print("\n========== Three-model comparison (macro) ==========")
print(comp_df.round(4).to_string(index=False))

# Plots -----------------------------------------------------------------

target_preds = pd.DataFrame(all_target_rows)
source_preds = pd.DataFrame(all_source_rows)

# Confusion matrices
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, s in zip(axes[:3], SECTIONS):
    sub = target_preds[target_preds["section"]==s]
    cm  = confusion_matrix(sub["actual"], sub["predicted"], labels=[0,1])
    ax.imshow(cm, cmap="Blues"); ax.set_title(f"{s}\n(Exp C delta-MFCC)")
    ax.set_xticks([0,1],["Normal","Anomaly"],rotation=30,ha="right")
    ax.set_yticks([0,1],["Normal","Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for r2 in range(2):
        for c2 in range(2): ax.text(c2,r2,str(cm[r2,c2]),ha="center",va="center",color="black")
cm_all = confusion_matrix(target_preds["actual"],target_preds["predicted"],labels=[0,1])
axes[3].imshow(cm_all,cmap="Blues"); axes[3].set_title("All sections\n(Exp C)")
axes[3].set_xticks([0,1],["Normal","Anomaly"],rotation=30,ha="right")
axes[3].set_yticks([0,1],["Normal","Anomaly"])
axes[3].set_xlabel("Predicted"); axes[3].set_ylabel("Actual")
for r2 in range(2):
    for c2 in range(2): axes[3].text(c2,r2,str(cm_all[r2,c2]),ha="center",va="center",color="black")
fig.tight_layout(); fig.savefig(OUTPUT_DIR/"confusion_matrices.png",dpi=180); plt.close(fig)

# ROC curves
fig, axes = plt.subplots(1,2,figsize=(12,5),sharey=True)
for ax,(preds,dset) in zip(axes,[(source_preds,"source_test"),(target_preds,"target_test")]):
    for s in SECTIONS:
        sub = preds[preds["section"]==s]
        fp_arr,tp_arr,_ = roc_curve(sub["actual"],sub["score"])
        auc = roc_auc_score(sub["actual"],sub["score"])
        ax.plot(fp_arr,tp_arr,label=f"{s} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],"--",color="gray",linewidth=1)
    ax.set_title(dset.replace("_"," ").title())
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=9); ax.grid(alpha=0.25)
fig.suptitle("Experiment C: Delta-MFCC CNN — ROC curves")
fig.tight_layout(); fig.savefig(OUTPUT_DIR/"roc_curves.png",dpi=180); plt.close(fig)

# Score distributions target
fig, axes = plt.subplots(1,3,figsize=(14,5))
for ax,s in zip(axes,SECTIONS):
    sub = target_preds[target_preds["section"]==s]
    ns  = sub.loc[sub["actual"]==0,"score"].to_numpy()
    an  = sub.loc[sub["actual"]==1,"score"].to_numpy()
    bx  = ax.boxplot([ns,an],tick_labels=["Normal","Anomaly"],patch_artist=True,showfliers=False)
    for b,c in zip(bx["boxes"],["#54A24B","#E45756"]): b.set_facecolor(c); b.set_alpha(0.65)
    thr_v = sub["threshold"].iloc[0]
    ax.axhline(thr_v,color="black",linestyle="--",linewidth=1,label=f"Thr={thr_v:.5f}")
    ax.set_title(s); ax.set_ylabel("Reconstruction error"); ax.grid(axis="y",alpha=0.25); ax.legend(fontsize=8)
fig.suptitle("Experiment C: Target-test score distributions (delta-MFCC)")
fig.tight_layout(); fig.savefig(OUTPUT_DIR/"score_distributions.png",dpi=180); plt.close(fig)

print(f"\nPlots saved to {OUTPUT_DIR}")
print("Experiment C evaluation complete.")
