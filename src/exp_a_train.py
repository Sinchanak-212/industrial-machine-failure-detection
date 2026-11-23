"""
Experiment A: Per-coefficient MFCC normalization.

Change vs baseline:
  - Normalization is per-coefficient: mean and std each have shape (40, 1).
    This ensures every MFCC coefficient contributes equally to the MSE loss,
    instead of being dominated by the high-energy C0 term.

Everything else is identical to the baseline (train_mfcc_sections.py):
  - Same CNN architecture (CNN_Autoencoder)
  - Same 40 MFCC / n_fft=1024 / hop_length=256 / 16 kHz
  - Same 90/10 split, seed 42
  - Same epochs (30), batch size (8), Adam lr=0.001
  - Same 95th-percentile validation threshold

New checkpoints: models/exp_a_per_coeff_norm/<section>_autoencoder.pth
  Each checkpoint stores:
    model_state_dict, epoch, val_loss,
    coeff_mean (shape 40,), coeff_std (shape 40,)

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_a_train.py
"""

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CNN_Autoencoder


DATA_PATH = Path("data/processed/fan_train_mfcc.npy")
TRAIN_DIR = Path("data/raw/fan/train")
MODEL_DIR = Path("models/exp_a_per_coeff_norm")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

features = np.load(DATA_PATH, mmap_mode="r")
files = sorted(TRAIN_DIR.glob("*.wav"))

assert len(features) == len(files), "Feature and filename counts differ!"
assert features.shape[1] == 40, "Expected 40 MFCC coefficients!"

print("Device:", device)
print("Total recordings:", len(files))
print("MFCC feature shape:", features.shape)
print()


class FanDataset(Dataset):
    """Normalizes each coefficient independently (per-coefficient norm)."""

    def __init__(self, indices, coeff_mean, coeff_std):
        self.indices = indices
        # coeff_mean / coeff_std: shape (40, 1) for broadcasting
        self.mean = coeff_mean[:, np.newaxis]   # (40, 1)
        self.std  = coeff_std[:, np.newaxis]    # (40, 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        sample = features[self.indices[position]].astype(np.float32)   # (40, 626)
        sample = (sample - self.mean) / (self.std + 1e-8)
        return torch.from_numpy(sample).unsqueeze(0)   # (1, 40, 626)


for section in ["section_00", "section_01", "section_02"]:

    print("=" * 50)
    print("Experiment A | Training:", section)
    print("=" * 50)

    indices = [i for i, f in enumerate(files) if section in f.name]

    train_indices, val_indices = train_test_split(
        indices, test_size=0.10, random_state=SEED
    )

    print("Training recordings:", len(train_indices))
    print("Validation recordings:", len(val_indices))

    # Per-coefficient mean and std from training data only
    # train_data shape: (N_train, 40, 626)
    train_data = features[train_indices].astype(np.float64)
    # mean over samples AND frames -> shape (40,)
    coeff_mean = train_data.mean(axis=(0, 2))
    # std over samples AND frames -> shape (40,)
    coeff_std  = np.sqrt(train_data.var(axis=(0, 2)))

    print("Coeff mean range: [%.3f, %.3f]" % (coeff_mean.min(), coeff_mean.max()))
    print("Coeff std range:  [%.3f, %.3f]" % (coeff_std.min(), coeff_std.max()))

    train_loader = DataLoader(
        FanDataset(train_indices, coeff_mean, coeff_std),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        FanDataset(val_indices, coeff_mean, coeff_std),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = CNN_Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device=device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device=device, dtype=torch.float32, non_blocking=True)
                reconstructed = model(batch)
                loss = criterion(reconstructed, batch)
                val_loss += loss.item() * batch.size(0)

        val_loss /= len(val_loader.dataset)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"{section} | Epoch {epoch+1}/{EPOCHS}"
            f" | Train: {train_loss:.6f}"
            f" | Val: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    # per-coefficient arrays stored as float32 for portability
                    "coeff_mean": coeff_mean.astype(np.float32),
                    "coeff_std":  coeff_std.astype(np.float32),
                    # keep scalar versions too for compatibility checking
                    "mean": float(coeff_mean.mean()),
                    "std":  float(coeff_std.mean()),
                    "normalization": "per_coefficient",
                    "section": section,
                },
                MODEL_DIR / f"{section}_autoencoder.pth",
            )
            print(f"  Best checkpoint saved (epoch {epoch+1}, val_loss={val_loss:.6f})")

    with open(MODEL_DIR / f"{section}_history.json", "w") as fh:
        json.dump(history, fh, indent=4)

    print(f"{section} done. Best val loss: {best_val_loss:.6f}")
    print()

print("All three Experiment A section models trained.")
print("Checkpoints saved in:", MODEL_DIR)
