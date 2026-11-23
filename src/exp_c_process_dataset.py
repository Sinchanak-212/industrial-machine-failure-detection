"""
Experiment C: Build the delta + delta-delta MFCC cache.

Feature: stacked [MFCC | delta | delta-delta] -> shape (120, 626)
  - MFCC: 40 coefficients, same parameters as baseline
  - delta: librosa.feature.delta(mfcc, order=1)
  - delta-delta: librosa.feature.delta(mfcc, order=2)

Output: data/processed/fan_train_mfcc_delta.npy  shape (3009, 120, 626)

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_c_process_dataset.py
"""

from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

SAMPLE_RATE = 16000
N_FFT       = 1024
HOP_LENGTH  = 256
N_MFCC      = 40
N_FEATURES  = 120   # 40 static + 40 delta + 40 delta-delta
N_FRAMES    = 626
TRAIN_DIR   = Path("data/raw/fan/train")
OUTPUT_PATH = Path("data/processed/fan_train_mfcc_delta.npy")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

files = sorted(TRAIN_DIR.glob("*.wav"))
print(f"Building delta-MFCC cache: {len(files)} recordings -> shape ({len(files)}, {N_FEATURES}, {N_FRAMES})")

features = np.lib.format.open_memmap(
    OUTPUT_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(len(files), N_FEATURES, N_FRAMES),
)

for i, path in enumerate(files):
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)

    mfcc  = librosa.feature.mfcc(
        y=audio.astype(np.float32),
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )                              # (40, 626)
    delta  = librosa.feature.delta(mfcc, order=1)   # (40, 626)
    delta2 = librosa.feature.delta(mfcc, order=2)   # (40, 626)

    stacked = np.vstack([mfcc, delta, delta2])       # (120, 626)

    if stacked.shape != (N_FEATURES, N_FRAMES):
        raise ValueError(f"Unexpected shape {stacked.shape} for {path.name}")

    features[i] = stacked

    if (i + 1) % 300 == 0:
        print(f"  {i+1}/{len(files)}")

features.flush()
print(f"Saved: {OUTPUT_PATH}  shape {features.shape}")
