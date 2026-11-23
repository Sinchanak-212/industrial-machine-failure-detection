from pathlib import Path
import math

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from model import CNN_Autoencoder


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "raw" / "fan" / "train"
SPLITS = {
    "source_test": ROOT / "data" / "raw" / "fan" / "source_test",
    "target_test": ROOT / "data" / "raw" / "fan" / "target_test",
}
FEATURE_PATH = ROOT / "data" / "processed" / "fan_train_mfcc.npy"
MODEL_DIR = ROOT / "models" / "mfcc_section_models"
EXISTING_REPORT = ROOT / "reports" / "FINAL_TEST_PREDICTIONS.csv"
OUTPUT_DIR = ROOT / "reports" / "improvement_experiments"
SECTIONS = ("section_00", "section_01", "section_02")
SEED = 42
BOOTSTRAP_SEED = 20261109
BOOTSTRAP_REPETITIONS = 2000
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MFCC = 40
TAIL_FRACTION = 0.10
THRESHOLD_PERCENTILE = 95
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_mfcc(path):
    audio, sample_rate = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
        )
    return librosa.feature.mfcc(
        y=audio.astype(np.float32),
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )


def temporal_tail_score(model, mfcc, mean, std):
    normalized = (mfcc.astype(np.float32) - mean) / (std + 1e-8)
    x = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    x = x.to(device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        reconstructed = model(x)
        frame_errors = torch.mean((reconstructed - x) ** 2, dim=(0, 1, 2))
    errors = frame_errors.cpu().numpy()
    tail_count = max(1, math.ceil(len(errors) * TAIL_FRACTION))
    return float(np.mean(np.partition(errors, len(errors) - tail_count)[-tail_count:]))


def metrics_for_group(group, threshold):
    y_true = group["actual"].to_numpy(dtype=int)
    scores = group["score"].to_numpy(dtype=float)
    y_pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "ROC_AUC": roc_auc_score(y_true, scores),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "FPR": fp / (fp + tn) if fp + tn else float("nan"),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "threshold": float(threshold),
        "recordings": len(group),
    }


def summarize_predictions(predictions, thresholds):
    rows = []
    for dataset in ("source_test", "target_test"):
        split = predictions[predictions["dataset"] == dataset]
        section_rows = []
        for section in SECTIONS:
            group = split[split["section"] == section]
            row = {
                "experiment": "MFCC CNN temporal-tail 10%",
                "dataset": dataset,
                "section": section,
                **metrics_for_group(group, thresholds[section]),
            }
            rows.append(row)
            section_rows.append(row)

        matrix = np.array(
            [[row[key] for key in ("TP", "TN", "FP", "FN")] for row in section_rows]
        ).sum(axis=0)
        macro = {
            metric: float(np.mean([row[metric] for row in section_rows]))
            for metric in ("ROC_AUC", "Precision", "Recall", "F1")
        }
        tp, tn, fp, fn = (int(value) for value in matrix)
        rows.append({
            "experiment": "MFCC CNN temporal-tail 10%",
            "dataset": dataset,
            "section": "macro",
            **macro,
            "Accuracy": (tp + tn) / (tp + tn + fp + fn),
            "FPR": fp / (fp + tn),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "threshold": np.nan,
            "recordings": int(len(split)),
        })
    return pd.DataFrame(rows)


def paired_auc_bootstrap(predictions, baseline_predictions):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for dataset in ("source_test", "target_test"):
        current = predictions[predictions["dataset"] == dataset]
        base = baseline_predictions[baseline_predictions["dataset"] == dataset]
        for name in (
            "Section-specific MFCC CNN",
            "MFCC + Isolation Forest",
        ):
            base_model = base[base["experiment"] == name]
            joined = current.merge(
                base_model[["section", "filename", "actual", "score"]],
                on=["section", "filename", "actual"],
                suffixes=("_candidate", "_baseline"),
                validate="one_to_one",
            )
            group_indices = [
                joined.index[
                    (joined["section"] == section)
                    & (joined["actual"] == label)
                ].to_numpy()
                for section in SECTIONS
                for label in (0, 1)
            ]
            differences = np.empty(BOOTSTRAP_REPETITIONS)
            for replicate in range(BOOTSTRAP_REPETITIONS):
                sampled = np.concatenate([
                    rng.choice(indices, size=len(indices), replace=True)
                    for indices in group_indices
                ])
                sample = joined.loc[sampled]
                section_differences = []
                for section in SECTIONS:
                    section_sample = sample[sample["section"] == section]
                    labels = section_sample["actual"].to_numpy(dtype=int)
                    candidate_auc = roc_auc_score(
                        labels, section_sample["score_candidate"]
                    )
                    baseline_auc = roc_auc_score(
                        labels, section_sample["score_baseline"]
                    )
                    section_differences.append(candidate_auc - baseline_auc)
                differences[replicate] = np.mean(section_differences)
            point_differences = []
            for section in SECTIONS:
                candidate_section = current[current["section"] == section]
                baseline_section = base_model[base_model["section"] == section]
                point_differences.append(
                    roc_auc_score(
                        candidate_section["actual"], candidate_section["score"]
                    )
                    - roc_auc_score(
                        baseline_section["actual"], baseline_section["score"]
                    )
                )
            rows.append({
                "dataset": dataset,
                "comparison": f"temporal-tail 10% minus {name}",
                "macro_auc_difference": float(np.mean(point_differences)),
                "ci_95_lower": float(np.percentile(differences, 2.5)),
                "ci_95_upper": float(np.percentile(differences, 97.5)),
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "bootstrap_seed": BOOTSTRAP_SEED,
            })
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = [
        OUTPUT_DIR / "temporal_tail_predictions.csv",
        OUTPUT_DIR / "temporal_tail_metrics.csv",
        OUTPUT_DIR / "paired_auc_bootstrap.csv",
        OUTPUT_DIR / "validation_thresholds.csv",
        OUTPUT_DIR / "baseline_comparison_metrics.csv",
    ]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite experiment outputs: " + ", ".join(existing)
        )

    features = np.load(FEATURE_PATH, mmap_mode="r")
    train_files = sorted(TRAIN_DIR.glob("*.wav"))
    if len(features) != len(train_files):
        raise ValueError("Training MFCC and filename counts do not match.")

    thresholds = {}
    models = {}
    validation_rows = []
    for section in SECTIONS:
        indices = [i for i, path in enumerate(train_files) if section in path.name]
        _, val_indices = train_test_split(
            indices, test_size=0.10, random_state=SEED
        )
        checkpoint = torch.load(
            MODEL_DIR / f"{section}_autoencoder.pth",
            map_location=DEVICE,
            weights_only=False,
        )
        model = CNN_Autoencoder().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        models[section] = (
            model,
            float(checkpoint["mean"]),
            float(checkpoint["std"]),
        )

        validation_scores = [
            temporal_tail_score(
                model,
                features[index],
                float(checkpoint["mean"]),
                float(checkpoint["std"]),
            )
            for index in val_indices
        ]
        threshold = float(np.percentile(validation_scores, THRESHOLD_PERCENTILE))
        thresholds[section] = threshold
        validation_rows.append({
            "section": section,
            "normal_validation_count": len(val_indices),
            "score": "mean of highest-error 10% of frames",
            "threshold_percentile": THRESHOLD_PERCENTILE,
            "threshold": threshold,
            "validation_false_positives": int(
                np.sum(np.asarray(validation_scores) > threshold)
            ),
            "validation_observed_fpr": float(
                np.mean(np.asarray(validation_scores) > threshold)
            ),
        })

    prediction_rows = []
    for dataset, directory in SPLITS.items():
        for section in SECTIONS:
            files = sorted(path for path in directory.glob("*.wav") if section in path.name)
            if len(files) != 200 or sum("anomaly" in path.name for path in files) != 100:
                raise ValueError(
                    f"Unexpected {dataset} split for {section}: {len(files)} recordings."
                )
            model, mean, std = models[section]
            for path in files:
                prediction_rows.append({
                    "experiment": "MFCC CNN temporal-tail 10%",
                    "dataset": dataset,
                    "section": section,
                    "filename": path.name,
                    "actual": int("anomaly" in path.name),
                    "score": temporal_tail_score(model, extract_mfcc(path), mean, std),
                    "threshold": thresholds[section],
                })

    predictions = pd.DataFrame(prediction_rows)
    metrics = summarize_predictions(predictions, thresholds)
    baseline_all = pd.read_csv(EXISTING_REPORT)
    selected_baselines = baseline_all[
        baseline_all["experiment"].isin([
            "Section-specific MFCC CNN",
            "MFCC + Isolation Forest",
        ])
    ].copy()
    baseline_rows = []
    for (experiment, dataset, section), group in selected_baselines.groupby(
        ["experiment", "dataset", "section"], sort=True
    ):
        threshold = float(group["threshold"].iloc[0])
        row = {
            "experiment": experiment,
            "dataset": dataset,
            "section": section,
            **metrics_for_group(group, threshold),
        }
        baseline_rows.append(row)
    baseline_metrics = pd.DataFrame(baseline_rows)
    all_metrics = pd.concat([baseline_metrics, metrics], ignore_index=True)
    macro_rows = []
    for (experiment, dataset), group in all_metrics.groupby(
        ["experiment", "dataset"], sort=True
    ):
        sections = group[group["section"].isin(SECTIONS)]
        if len(sections) != len(SECTIONS):
            raise ValueError(f"Missing section results for {experiment}/{dataset}.")
        tp, tn, fp, fn = (
            int(sections[key].sum()) for key in ("TP", "TN", "FP", "FN")
        )
        macro_rows.append({
            "experiment": experiment,
            "dataset": dataset,
            "section": "macro",
            **{
                metric: float(sections[metric].mean())
                for metric in ("ROC_AUC", "Precision", "Recall", "F1")
            },
            "Accuracy": (tp + tn) / (tp + tn + fp + fn),
            "FPR": fp / (fp + tn),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "threshold": np.nan,
            "recordings": int(sections["recordings"].sum()),
        })
    all_metrics = pd.concat([all_metrics, pd.DataFrame(macro_rows)], ignore_index=True)

    bootstrap_results = paired_auc_bootstrap(predictions, baseline_all)
    predictions.to_csv(output_paths[0], index=False)
    all_metrics.to_csv(output_paths[1], index=False)
    bootstrap_results.to_csv(output_paths[2], index=False)
    pd.DataFrame(validation_rows).to_csv(output_paths[3], index=False)
    baseline_metrics.to_csv(output_paths[4], index=False)
    print(f"Device: {DEVICE}")
    print(f"Scored recordings: {len(predictions)} (source and target test; labels used only for evaluation)")
    print("Validation-only thresholds:")
    print(pd.DataFrame(validation_rows).to_string(index=False))
    print("\nMacro metrics:")
    print(all_metrics[all_metrics["section"] == "macro"].to_string(index=False))
    print(f"\nResults saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
