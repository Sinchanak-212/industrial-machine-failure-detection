import json
import math
from pathlib import Path
import sys

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model import CNN_Autoencoder


SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MFCC = 40

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models" / "exp_a_per_coeff_norm"
THRESHOLD_PATH = MODEL_DIR / "thresholds.json"
SECTIONS = ("section_00", "section_01", "section_02")


def _load_thresholds():
    with THRESHOLD_PATH.open("r", encoding="utf-8") as threshold_file:
        thresholds = json.load(threshold_file)

    if not isinstance(thresholds, dict):
        raise ValueError(f"Threshold configuration must be a JSON object: {THRESHOLD_PATH}")

    missing = set(SECTIONS) - set(thresholds)
    if missing:
        raise ValueError(f"Missing section thresholds {sorted(missing)} in {THRESHOLD_PATH}")

    validated = {}
    for section in SECTIONS:
        value = thresholds[section]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid threshold for {section} in {THRESHOLD_PATH}: {value!r}")
        validated[section] = float(value)
    return validated


THRESHOLDS = _load_thresholds()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_models = {}


def extract_mfcc(audio_path):
    audio, sr = sf.read(audio_path)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    return librosa.feature.mfcc(
        y=audio.astype(np.float32),
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )


def load_model(section):
    if section not in THRESHOLDS:
        raise ValueError(f"Invalid machine section: {section}")

    if section not in _models:
        checkpoint_path = MODEL_DIR / f"{section}_autoencoder.pth"

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        if not isinstance(checkpoint, dict):
            raise ValueError(f"Invalid checkpoint structure: {checkpoint_path}")
        if checkpoint.get("section") != section:
            raise ValueError(
                f"Checkpoint section mismatch in {checkpoint_path}: "
                f"expected {section}, got {checkpoint.get('section')!r}"
            )
        if checkpoint.get("normalization") != "per_coefficient":
            raise ValueError(
                f"Checkpoint does not use per-coefficient normalization: {checkpoint_path}"
            )
        if "model_state_dict" not in checkpoint:
            raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")

        coeff_mean = np.asarray(checkpoint.get("coeff_mean"), dtype=np.float32)
        coeff_std = np.asarray(checkpoint.get("coeff_std"), dtype=np.float32)
        if coeff_mean.shape != (N_MFCC,) or coeff_std.shape != (N_MFCC,):
            raise ValueError(
                f"Expected coefficient statistics with shape ({N_MFCC},) in {checkpoint_path}; "
                f"got mean {coeff_mean.shape}, std {coeff_std.shape}"
            )
        if not np.isfinite(coeff_mean).all() or not np.isfinite(coeff_std).all():
            raise ValueError(f"Non-finite coefficient statistics in {checkpoint_path}")
        if np.any(coeff_std <= 0):
            raise ValueError(f"Non-positive coefficient standard deviation in {checkpoint_path}")

        model = CNN_Autoencoder().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        _models[section] = {
            "model": model,
            "coeff_mean": coeff_mean,
            "coeff_std": coeff_std,
            "threshold": THRESHOLDS[section]
        }

    return _models[section]


def predict_audio(audio_path, section):
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    features = extract_mfcc(audio_path)

    if features.ndim != 2 or features.shape[0] != N_MFCC:
        raise ValueError(
            f"Expected MFCC features with shape ({N_MFCC}, frames), got {features.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError("Audio features contain invalid values.")

    saved = load_model(section)

    mean = saved["coeff_mean"][:, np.newaxis].astype(np.float32)
    std = saved["coeff_std"][:, np.newaxis].astype(np.float32)
    normalized = (features.astype(np.float32) - mean) / (std + 1e-8)

    x = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    x = x.to(device=DEVICE, dtype=torch.float32)

    with torch.no_grad():
        reconstructed = saved["model"](x)
        score = torch.mean((reconstructed - x) ** 2).item()

    threshold = saved["threshold"]

    return {
        "filename": audio_path.name,
        "section": section,
        "anomaly_score": score,
        "threshold": threshold,
        "prediction": "Anomalous" if score > threshold else "Normal",
        "is_anomaly": score > threshold,
        "device": str(DEVICE)
    }
