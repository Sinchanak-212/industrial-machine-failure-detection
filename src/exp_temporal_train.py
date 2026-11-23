"""
Temporal MFCC experiment.

Variants:
  static: MFCC only (40 rows)
  static_delta: MFCC + delta (80 rows)
  static_delta_delta2: MFCC + delta + delta-delta (120 rows)

Per-row normalization is calculated from each section's training-normal split only.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        decoded = self.decoder(self.encoder(x))
        return decoded[:, :, :x.shape[2], :x.shape[3]]


STATIC_PATH = ROOT / "data" / "processed" / "fan_train_mfcc.npy"
TRAIN_DIR = ROOT / "data" / "raw" / "fan" / "train"
MODEL_ROOT = ROOT / "models" / "exp_temporal_mfcc"
SECTIONS = ["section_00", "section_01", "section_02"]
BATCH_SIZE = 8
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 15
LEARNING_RATE = 0.001
SEED = 42


def add_temporal_features(static_mfcc, variant):
    if variant == "static":
        return static_mfcc
    delta = librosa.feature.delta(static_mfcc, order=1)
    if variant == "static_delta":
        return np.vstack([static_mfcc, delta])
    delta2 = librosa.feature.delta(static_mfcc, order=2)
    return np.vstack([static_mfcc, delta, delta2])


class TemporalDataset(Dataset):
    def __init__(self, static_features, indices, row_mean, row_std, variant):
        self.static_features = static_features
        self.indices = indices
        self.row_mean = row_mean[:, np.newaxis].astype(np.float32)
        self.row_std = row_std[:, np.newaxis].astype(np.float32)
        self.variant = variant

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        static = self.static_features[self.indices[position]]
        feature = add_temporal_features(static, self.variant).astype(np.float32)
        normalized = (feature - self.row_mean) / (self.row_std + 1e-8)
        return torch.from_numpy(normalized).unsqueeze(0)


def expected_rows(variant):
    return {"static": 40, "static_delta": 80, "static_delta_delta2": 120}[variant]


def main():
    parser = ArgumentParser()
    parser.add_argument("--variant", choices=["static", "static_delta", "static_delta_delta2"], required=True)
    args = parser.parse_args()
    variant = args.variant

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    static_features = np.load(STATIC_PATH, mmap_mode="r")
    train_files = sorted(TRAIN_DIR.glob("*.wav"))
    if len(static_features) != len(train_files):
        raise RuntimeError("Static MFCC feature/file counts differ")
    if static_features.shape[1] != 40:
        raise RuntimeError(f"Expected 40 MFCC rows, got {static_features.shape[1]}")

    model_dir = MODEL_ROOT / variant
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Variant:", variant)
    print("Static feature shape:", static_features.shape)

    for section in SECTIONS:
        section_indices = [i for i, f in enumerate(train_files) if section in f.name]
        train_indices, val_indices = train_test_split(
            section_indices, test_size=0.10, random_state=SEED
        )

        train_temporal = np.stack([
            add_temporal_features(static_features[i], variant)
            for i in train_indices
        ]).astype(np.float64)
        row_mean = train_temporal.mean(axis=(0, 2))
        row_std = np.sqrt(train_temporal.var(axis=(0, 2)))
        if row_mean.shape[0] != expected_rows(variant):
            raise RuntimeError(f"Unexpected feature rows: {row_mean.shape[0]}")

        train_loader = DataLoader(
            TemporalDataset(static_features, train_indices, row_mean, row_std, variant),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            TemporalDataset(static_features, val_indices, row_mean, row_std, variant),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        model = TemporalCNN().to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5
        )

        best_val_loss = float("inf")
        patience_counter = 0
        history = []

        print("=" * 55)
        print(f"Training {variant}: {section}")
        print("Training recordings:", len(train_indices))
        print("Validation recordings:", len(val_indices))

        for epoch in range(1, MAX_EPOCHS + 1):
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

            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            print(
                f"{section} | Epoch {epoch}/{MAX_EPOCHS}"
                f" | Train: {train_loss:.6f} | Val: {val_loss:.6f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "row_mean": row_mean.astype(np.float32),
                    "row_std": row_std.astype(np.float32),
                    "normalization": "per_row",
                    "feature_variant": variant,
                    "n_features": expected_rows(variant),
                    "section": section,
                    "seed": SEED,
                }, model_dir / f"{section}_autoencoder.pth")
                print(f"  Saved best checkpoint at epoch {epoch}")
            else:
                patience_counter += 1
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print(f"  Early stopping at epoch {epoch}")
                    break

        with open(model_dir / f"{section}_history.json", "w") as fh:
            json.dump(history, fh, indent=4)

    print("Training complete:", model_dir)


if __name__ == "__main__":
    main()
