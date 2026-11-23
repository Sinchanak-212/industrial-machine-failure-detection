"""
Experiment C: CNN autoencoder on stacked MFCC + delta + delta-delta features.

Feature map: (1, 120, 626) — same spatial structure as Exp A but 3× the rows.
Normalization: per-row (per feature-row), identical in spirit to Exp A's
  per-coefficient normalization.  Each of the 120 rows is zero-meaned and
  unit-scaled using training-split statistics.

Architecture: same 3-stage CNN as baseline (1→16→32→64, stride 2), which now
  processes a taller input.  No architecture change needed; the Conv2d kernels
  are agnostic to input height.

Checkpoint stores:
  model_state_dict, epoch, val_loss,
  row_mean (shape 120,), row_std (shape 120,),
  normalization='per_row', feature='mfcc_delta_delta2'

New checkpoints: models/exp_c_delta_mfcc/<section>_autoencoder.pth

Run from repository root:
    .\.venv\Scripts\python.exe src\exp_c_train.py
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
from model import CNN_Autoencoder   # same architecture, works on any (1,H,W) input


DATA_PATH = Path("data/processed/fan_train_mfcc_delta.npy")
TRAIN_DIR = Path("data/raw/fan/train")
MODEL_DIR = Path("models/exp_c_delta_mfcc")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE    = 8
EPOCHS        = 50
LEARNING_RATE = 0.001
SEED          = 42
N_FEATURES    = 120   # 40 static + 40 delta + 40 delta-delta

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Delta-MFCC cache not found. Run exp_c_process_dataset.py first.\n{DATA_PATH}")

features = np.load(DATA_PATH, mmap_mode="r")
files    = sorted(TRAIN_DIR.glob("*.wav"))

assert len(features) == len(files), "Feature and filename counts differ!"
assert features.shape[1] == N_FEATURES, f"Expected {N_FEATURES} feature rows, got {features.shape[1]}"

print("Device:", device)
print("Total recordings:", len(files))
print("Feature shape:", features.shape)
print()


class FanDataset(Dataset):
    """Per-row normalization over 120 feature rows."""

    def __init__(self, indices, row_mean, row_std):
        self.indices  = indices
        self.mean = row_mean[:, np.newaxis].astype(np.float32)   # (120, 1)
        self.std  = row_std[:, np.newaxis].astype(np.float32)    # (120, 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        sample = features[self.indices[pos]].astype(np.float32)   # (120, 626)
        sample = (sample - self.mean) / (self.std + 1e-8)
        return torch.from_numpy(sample).unsqueeze(0)              # (1, 120, 626)


for section in ["section_00", "section_01", "section_02"]:

    print("=" * 55)
    print(f"Experiment C | Training: {section}")
    print("=" * 55)

    indices = [i for i, f in enumerate(files) if section in f.name]
    train_indices, val_indices = train_test_split(indices, test_size=0.10, random_state=SEED)

    print("Training recordings:", len(train_indices))
    print("Validation recordings:", len(val_indices))

    # Per-row statistics from training split only
    train_data = features[train_indices].astype(np.float64)   # (N_train, 120, 626)
    row_mean = train_data.mean(axis=(0, 2))                    # (120,)
    row_std  = np.sqrt(train_data.var(axis=(0, 2)))            # (120,)

    print("Row mean range: [%.3f, %.3f]" % (row_mean.min(), row_mean.max()))
    print("Row std  range: [%.3f, %.3f]" % (row_std.min(),  row_std.max()))

    # Delta and delta-delta rows should have means near 0 (differences)
    static_std  = row_std[:40].mean()
    delta_std   = row_std[40:80].mean()
    delta2_std  = row_std[80:].mean()
    print(f"Mean std: static={static_std:.4f} | delta={delta_std:.4f} | delta2={delta2_std:.4f}")

    train_loader = DataLoader(
        FanDataset(train_indices, row_mean, row_std),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        FanDataset(val_indices, row_mean, row_std),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model     = CNN_Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5
    )

    best_val_loss      = float("inf")
    patience_counter   = 0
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
            best_val_loss   = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "row_mean": row_mean.astype(np.float32),
                    "row_std":  row_std.astype(np.float32),
                    "normalization": "per_row",
                    "feature": "mfcc_delta_delta2",
                    "n_features": N_FEATURES,
                    "section": section,
                },
                MODEL_DIR / f"{section}_autoencoder.pth",
            )
            print(f"  Best checkpoint saved (epoch {epoch+1}, val_loss={val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch+1} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    with open(MODEL_DIR / f"{section}_history.json", "w") as fh:
        json.dump(history, fh, indent=4)

    print(f"{section} done. Best val loss: {best_val_loss:.6f}")
    print()

print("All three Experiment C section models trained.")
print("Checkpoints saved in:", MODEL_DIR)
