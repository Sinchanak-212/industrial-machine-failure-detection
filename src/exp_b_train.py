"""
Experiment B: Deeper bottleneck autoencoder with per-coefficient normalization.

Changes vs baseline:
  - Per-coefficient normalization (from Experiment A)
  - 4-stage encoder/decoder instead of 3
  - 128-dim linear bottleneck (vs ≈25280-element convolutional bottleneck)

Same data, split, and hyperparameters as Experiment A.

New checkpoints: models/exp_b_deep_bottleneck/<section>_autoencoder.pth

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_b_train.py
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
from exp_b_model import DeepBottleneckAutoencoder


DATA_PATH = Path("data/processed/fan_train_mfcc.npy")
TRAIN_DIR = Path("data/raw/fan/train")
MODEL_DIR = Path("models/exp_b_deep_bottleneck")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 50          # more epochs: deeper model needs longer to converge
LEARNING_RATE = 0.001
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

features = np.load(DATA_PATH, mmap_mode="r")
files = sorted(TRAIN_DIR.glob("*.wav"))

assert len(features) == len(files)
assert features.shape[1] == 40

print("Device:", device)
print("Total recordings:", len(files))
print("MFCC feature shape:", features.shape)

total_params = sum(p.numel() for p in DeepBottleneckAutoencoder().parameters())
print("Model parameters:", total_params)
print()


class FanDataset(Dataset):
    def __init__(self, indices, coeff_mean, coeff_std):
        self.indices = indices
        self.mean = coeff_mean[:, np.newaxis].astype(np.float32)
        self.std  = coeff_std[:, np.newaxis].astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        sample = features[self.indices[pos]].astype(np.float32)
        sample = (sample - self.mean) / (self.std + 1e-8)
        return torch.from_numpy(sample).unsqueeze(0)


for section in ["section_00", "section_01", "section_02"]:

    print("=" * 55)
    print("Experiment B | Training:", section)
    print("=" * 55)

    indices = [i for i, f in enumerate(files) if section in f.name]
    train_indices, val_indices = train_test_split(indices, test_size=0.10, random_state=SEED)

    print("Training recordings:", len(train_indices))
    print("Validation recordings:", len(val_indices))

    train_data = features[train_indices].astype(np.float64)
    coeff_mean = train_data.mean(axis=(0, 2))
    coeff_std  = np.sqrt(train_data.var(axis=(0, 2)))

    train_loader = DataLoader(
        FanDataset(train_indices, coeff_mean, coeff_std),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        FanDataset(val_indices, coeff_mean, coeff_std),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = DeepBottleneckAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Reduce LR when val loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5
    )

    best_val_loss = float("inf")
    patience_counter = 0
    EARLY_STOP_PATIENCE = 15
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

        scheduler.step(val_loss)

        history.append({"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss})

        print(f"{section} | Epoch {epoch+1}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "coeff_mean": coeff_mean.astype(np.float32),
                    "coeff_std":  coeff_std.astype(np.float32),
                    "normalization": "per_coefficient",
                    "architecture": "deep_bottleneck_128",
                    "section": section,
                },
                MODEL_DIR / f"{section}_autoencoder.pth",
            )
            print(f"  Best checkpoint saved (epoch {epoch+1}, val_loss={val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch+1} (patience={EARLY_STOP_PATIENCE})")
                break

    with open(MODEL_DIR / f"{section}_history.json", "w") as fh:
        json.dump(history, fh, indent=4)

    print(f"{section} done. Best val loss: {best_val_loss:.6f}")
    print()

print("All three Experiment B section models trained.")
print("Checkpoints saved in:", MODEL_DIR)
