"""
Fair evaluation for temporal MFCC experiments.

Evaluates static, static+delta, and static+delta+delta-delta variants against
Experiment A using validation-normal 95th-percentile thresholds.
"""

from pathlib import Path
import json
import sys

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from exp_temporal_train import TemporalCNN

SAMPLE_RATE = 16000
N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 256
SEED = 42
SECTIONS = ["section_00", "section_01", "section_02"]
VARIANTS = ["static", "static_delta", "static_delta_delta2"]

TRAIN_DIR = ROOT / "data" / "raw" / "fan" / "train"
SOURCE_DIR = ROOT / "data" / "raw" / "fan" / "source_test"
TARGET_DIR = ROOT / "data" / "raw" / "fan" / "target_test"
STATIC_CACHE = ROOT / "data" / "processed" / "fan_train_mfcc.npy"
MODEL_ROOT = ROOT / "models" / "exp_temporal_mfcc"
REPORT_ROOT = ROOT / "reports" / "exp_temporal_mfcc"


def extract_mfcc(path):
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE
        )
    return librosa.feature.mfcc(
        y=audio.astype(np.float32),
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )


def add_temporal_features(static_mfcc, variant):
    if variant == "static":
        return static_mfcc
    delta = librosa.feature.delta(static_mfcc, order=1)
    if variant == "static_delta":
        return np.vstack([static_mfcc, delta])
    delta2 = librosa.feature.delta(static_mfcc, order=2)
    return np.vstack([static_mfcc, delta, delta2])


def normalize(feature, row_mean, row_std):
    mean = row_mean[:, np.newaxis].astype(np.float32)
    std = row_std[:, np.newaxis].astype(np.float32)
    return (feature.astype(np.float32) - mean) / (std + 1e-8)


def reconstruction_error(model, normalized, device):
    x = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        reconstructed = model(x)
        return torch.mean((reconstructed - x) ** 2).item()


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
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "n": len(y_true),
    }


def auc_from_scores(y, scores):
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return (np.sum(pos[:, None] > neg[None, :]) +
            0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))


def paired_bootstrap(exp_predictions, exp_a_predictions, dataset, seed=20261123, replicates=2000):
    exp_a = exp_a_predictions[exp_a_predictions["dataset"] == dataset]
    current = exp_predictions[exp_predictions["dataset"] == dataset]
    rng = np.random.default_rng(seed)
    differences = []
    section_diffs = {section: [] for section in SECTIONS}

    for section in SECTIONS:
        ea = exp_a[exp_a["section"] == section]
        cur = current[current["section"] == section]
        ea = ea[["filename", "actual", "score"]].rename(columns={"score": "score_a"})
        cur = cur[["filename", "actual", "score"]].rename(columns={"score": "score_exp"})
        merged = cur.merge(ea, on=["filename", "actual"], validate="one_to_one")
        section_diffs[section] = {"merged": merged}

    for _ in range(replicates):
        macro_a = []
        macro_exp = []
        for section in SECTIONS:
            merged = section_diffs[section]["merged"]
            y = merged["actual"].to_numpy()
            score_a = merged["score_a"].to_numpy()
            score_exp = merged["score_exp"].to_numpy()
            indices = []
            for label in [0, 1]:
                label_indices = np.flatnonzero(y == label)
                indices.extend(rng.choice(label_indices, size=len(label_indices), replace=True))
            indices = np.asarray(indices)
            auc_a = auc_from_scores(y[indices], score_a[indices])
            auc_exp = auc_from_scores(y[indices], score_exp[indices])
            macro_a.append(auc_a)
            macro_exp.append(auc_exp)
            section_diffs[section].setdefault("differences", []).append(auc_exp - auc_a)
        differences.append(np.mean(macro_exp) - np.mean(macro_a))

    ci = np.percentile(differences, [2.5, 97.5])
    result = {
        "dataset": dataset,
        "point_difference": float(np.mean(differences)),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
    }
    for section in SECTIONS:
        vals = np.asarray(section_diffs[section]["differences"])
        section_ci = np.percentile(vals, [2.5, 97.5])
        result[f"{section}_point_difference"] = float(np.mean(vals))
        result[f"{section}_ci_low"] = float(section_ci[0])
        result[f"{section}_ci_high"] = float(section_ci[1])
    return result


def plot_variant(output_dir, variant, source_preds, target_preds):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (predictions, dataset) in zip(
        axes, [(source_preds, "source_test"), (target_preds, "target_test")]
    ):
        for section in SECTIONS:
            sub = predictions[predictions["section"] == section]
            fpr, tpr, _ = roc_curve(sub["actual"], sub["score"])
            auc = roc_auc_score(sub["actual"], sub["score"])
            ax.plot(fpr, tpr, label=f"{section} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{variant}: temporal MFCC ROC curves")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (predictions, dataset) in zip(
        axes, [(source_preds, "source_test"), (target_preds, "target_test")]
    ):
        precision, recall, _ = precision_recall_curve(
            predictions["actual"], predictions["score"]
        )
        ax.plot(recall, precision)
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.grid(alpha=0.25)
    fig.suptitle(f"{variant}: temporal MFCC precision-recall curves")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, section in zip(axes[:3], SECTIONS):
        sub = target_preds[target_preds["section"] == section]
        cm = confusion_matrix(sub["actual"], sub["predicted"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{section}")
        ax.set_xticks([0, 1], ["Normal", "Anomaly"], rotation=30, ha="right")
        ax.set_yticks([0, 1], ["Normal", "Anomaly"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                ax.text(column, row, str(cm[row, column]), ha="center", va="center")
    cm_all = confusion_matrix(
        target_preds["actual"], target_preds["predicted"], labels=[0, 1]
    )
    axes[3].imshow(cm_all, cmap="Blues")
    axes[3].set_title("All sections")
    axes[3].set_xticks([0, 1], ["Normal", "Anomaly"], rotation=30, ha="right")
    axes[3].set_yticks([0, 1], ["Normal", "Anomaly"])
    axes[3].set_xlabel("Predicted")
    axes[3].set_ylabel("Actual")
    for row in range(2):
        for column in range(2):
            axes[3].text(column, row, str(cm_all[row, column]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    static_cache = np.load(STATIC_CACHE, mmap_mode="r")
    train_files = sorted(TRAIN_DIR.glob("*.wav"))
    if len(static_cache) != len(train_files):
        raise RuntimeError("Training static feature/file counts differ")

    exp_a_source = pd.read_csv(ROOT / "reports" / "exp_a" / "predictions_source.csv")
    exp_a_target = pd.read_csv(ROOT / "reports" / "exp_a" / "predictions_target.csv")
    exp_a = pd.concat([exp_a_source, exp_a_target], ignore_index=True)

    comparison_rows = []

    for variant in VARIANTS:
        REPORT_ROOT.mkdir(parents=True, exist_ok=True)
        variant_dir = REPORT_ROOT / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        model_dir = MODEL_ROOT / variant

        all_source = []
        all_target = []
        metrics_rows = []

        for section in SECTIONS:
            checkpoint_path = model_dir / f"{section}_autoencoder.pth"
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Missing checkpoint {checkpoint_path}. Run exp_temporal_train.py --variant {variant}"
                )
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            row_mean = checkpoint["row_mean"]
            row_std = checkpoint["row_std"]

            model = TemporalCNN().to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            section_indices = [
                i for i, file in enumerate(train_files) if section in file.name
            ]
            _, val_indices = train_test_split(
                section_indices, test_size=0.10, random_state=SEED
            )
            val_errors = []
            for i in val_indices:
                feature = add_temporal_features(static_cache[i], variant)
                norm = normalize(feature, row_mean, row_std)
                val_errors.append(reconstruction_error(model, norm, device))
            threshold = float(np.percentile(val_errors, 95))

            for dataset, test_dir in [
                ("source_test", SOURCE_DIR),
                ("target_test", TARGET_DIR),
            ]:
                test_files = sorted(
                    file for file in test_dir.glob("*.wav") if section in file.name
                )
                if len(test_files) != 200:
                    raise RuntimeError(
                        f"Expected 200 {dataset} files for {section}, got {len(test_files)}"
                    )
                rows = []
                for file in test_files:
                    feature = add_temporal_features(extract_mfcc(file), variant)
                    norm = normalize(feature, row_mean, row_std)
                    score = reconstruction_error(model, norm, device)
                    actual = 1 if "anomaly" in file.name else 0
                    rows.append({
                        "experiment": f"exp_temporal_{variant}",
                        "dataset": dataset,
                        "section": section,
                        "filename": file.name,
                        "actual": actual,
                        "score": score,
                        "threshold": threshold,
                        "predicted": int(score > threshold),
                    })

                frame = pd.DataFrame(rows)
                row = metrics_row(
                    frame["actual"].to_numpy(),
                    frame["score"].to_numpy(),
                    threshold,
                    dataset,
                    section,
                )
                metrics_rows.append(row)
                if dataset == "source_test":
                    all_source.extend(rows)
                else:
                    all_target.extend(rows)

        source_frame = pd.DataFrame(all_source)
        target_frame = pd.DataFrame(all_target)
        source_frame.to_csv(variant_dir / "predictions_source.csv", index=False)
        target_frame.to_csv(variant_dir / "predictions_target.csv", index=False)

        metrics = pd.DataFrame(metrics_rows)
        for dataset in ["source_test", "target_test"]:
            sub = metrics[metrics["dataset"] == dataset]
            metrics_rows.append({
                "dataset": dataset,
                "section": "macro",
                "threshold": float("nan"),
                "roc_auc": sub["roc_auc"].mean(),
                "accuracy": sub["accuracy"].mean(),
                "precision": sub["precision"].mean(),
                "recall": sub["recall"].mean(),
                "f1": sub["f1"].mean(),
                "fpr": sub["fpr"].mean(),
                "tp": int(sub["tp"].sum()),
                "tn": int(sub["tn"].sum()),
                "fp": int(sub["fp"].sum()),
                "fn": int(sub["fn"].sum()),
                "n": int(sub["n"].sum()),
            })
        metrics = pd.DataFrame(metrics_rows)
        metrics.to_csv(variant_dir / "metrics.csv", index=False)

        plot_variant(variant_dir, variant, source_frame, target_frame)

        for dataset in ["source_test", "target_test"]:
            current = pd.concat([source_frame, target_frame], ignore_index=True)
            bootstrap = paired_bootstrap(
                current, exp_a, dataset, seed=20261123, replicates=2000
            )
            bootstrap["variant"] = variant
            comparison_rows.append(bootstrap)

        print("\nVariant:", variant)
        print(metrics.round(6).to_string(index=False))

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(REPORT_ROOT / "paired_bootstrap.csv", index=False)

    all_metrics = []
    for variant in VARIANTS:
        metrics = pd.read_csv(REPORT_ROOT / variant / "metrics.csv")
        macro = metrics[metrics["section"] == "macro"].copy()
        macro.insert(0, "variant", variant)
        all_metrics.append(macro)
    pd.concat(all_metrics, ignore_index=True).to_csv(
        REPORT_ROOT / "temporal_variants_comparison.csv", index=False
    )
    print("\nPaired bootstrap:")
    print(comparison.round(6).to_string(index=False))
    print("Evaluation complete:", REPORT_ROOT)


if __name__ == "__main__":
    main()
