"""
Experiment B evaluation: deep bottleneck autoencoder with per-coefficient norm.

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_b_evaluate.py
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
from exp_b_model import DeepBottleneckAutoencoder


ROOT         = Path(__file__).resolve().parents[1]
TRAIN_DIR    = ROOT / "data" / "raw" / "fan" / "train"
SOURCE_DIR   = ROOT / "data" / "raw" / "fan" / "source_test"
TARGET_DIR   = ROOT / "data" / "raw" / "fan" / "target_test"
FEATURE_PATH = ROOT / "data" / "processed" / "fan_train_mfcc.npy"
MODEL_DIR    = ROOT / "models" / "exp_b_deep_bottleneck"
OUTPUT_DIR   = ROOT / "reports" / "exp_b"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
N_MFCC = 40; N_FFT = 1024; HOP_LENGTH = 256
SECTIONS = ["section_00", "section_01", "section_02"]
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)


def extract_mfcc(path):
    audio, sr = sf.read(path)
    if audio.ndim > 1: audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
    return librosa.feature.mfcc(y=audio.astype(np.float32), sr=SAMPLE_RATE,
                                  n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)


def normalize(mfcc, coeff_mean, coeff_std):
    m = coeff_mean[:, np.newaxis].astype(np.float32)
    s = coeff_std[:, np.newaxis].astype(np.float32)
    return (mfcc.astype(np.float32) - m) / (s + 1e-8)


def reconstruction_error(model, norm_mfcc):
    x = torch.from_numpy(norm_mfcc).unsqueeze(0).unsqueeze(0).to(device)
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


features = np.load(FEATURE_PATH, mmap_mode="r")
train_files = sorted(TRAIN_DIR.glob("*.wav"))

all_source_rows, all_target_rows, metrics_rows = [], [], []

for section in SECTIONS:
    print(f"\n{'='*50}\nEvaluating Exp B: {section}")

    ckpt = torch.load(MODEL_DIR / f"{section}_autoencoder.pth", map_location=device, weights_only=False)
    coeff_mean = ckpt["coeff_mean"]
    coeff_std  = ckpt["coeff_std"]

    model = DeepBottleneckAutoencoder().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sec_idx = [i for i, f in enumerate(train_files) if section in f.name]
    _, val_idx = train_test_split(sec_idx, test_size=0.10, random_state=SEED)

    val_errors = [reconstruction_error(model, normalize(features[i], coeff_mean, coeff_std)) for i in val_idx]
    threshold = float(np.percentile(val_errors, 95))
    print(f"  Val threshold: {threshold:.7f} | FP: {sum(e>threshold for e in val_errors)}/{len(val_idx)}")

    for dataset, test_dir in [("source_test", SOURCE_DIR), ("target_test", TARGET_DIR)]:
        test_files = sorted(f for f in test_dir.glob("*.wav") if section in f.name)
        rows = []
        with torch.no_grad():
            for f in test_files:
                score = reconstruction_error(model, normalize(extract_mfcc(f), coeff_mean, coeff_std))
                actual = 1 if "anomaly" in f.name else 0
                rows.append({"experiment": "exp_b_deep_bottleneck", "dataset": dataset,
                              "section": section, "filename": f.name, "actual": actual,
                              "score": score, "threshold": threshold, "predicted": int(score > threshold)})
        df = pd.DataFrame(rows)
        row = metrics_row(df["actual"].to_numpy(), df["score"].to_numpy(), threshold, dataset, section)
        metrics_rows.append(row)
        print(f"  {dataset} | ROC-AUC {row['roc_auc']:.4f} | Recall {row['recall']:.4f} | F1 {row['f1']:.4f}")
        (all_source_rows if dataset == "source_test" else all_target_rows).extend(rows)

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
pd.DataFrame(all_source_rows).to_csv(OUTPUT_DIR / "predictions_source.csv", index=False)
pd.DataFrame(all_target_rows).to_csv(OUTPUT_DIR / "predictions_target.csv", index=False)
metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

macro = metrics_df[metrics_df["section"] == "macro"]
print("\n========== Experiment B macro results ==========")
print(macro[["dataset","roc_auc","accuracy","precision","recall","f1","fpr"]].round(4).to_string(index=False))

baseline_path = ROOT / "reports" / "FINAL_RESULTS.csv"
if baseline_path.exists():
    bl = pd.read_csv(baseline_path)
    bl_mfcc = bl[(bl["experiment"] == "Section-specific MFCC CNN") & (bl["section"] == "macro")][
        ["dataset","roc_auc","accuracy","precision","recall","f1"]].copy()
    bl_mfcc.insert(0, "model", "baseline_mfcc_cnn")
    exp_b = macro[["dataset","roc_auc","accuracy","precision","recall","f1"]].copy()
    exp_b.insert(0, "model", "exp_b_deep_bottleneck")
    comp = pd.concat([bl_mfcc, exp_b], ignore_index=True)
    comp.to_csv(OUTPUT_DIR / "baseline_comparison.csv", index=False)
    print("\n========== Baseline vs Experiment B ==========")
    print(comp.round(4).to_string(index=False))

print("\nExperiment B evaluation complete. Reports saved to", OUTPUT_DIR)
