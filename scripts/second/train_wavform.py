import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# Configuration
CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/cv/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/train/clean",
    "sample_rate": 16000,
    "batch_size": 32,
    "num_epochs": 50,
    "lr": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "model_save_dir": "/home/users0/haquefa/thesis/models/waveform",
    "results_dir": "/home/users0/haquefa/data/cv/waveform_results",
    "max_length": 16000 * 5  # 5 seconds
}


# Simple U-Net for waveform processing
class WaveformUNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, kernel_size=15, stride=2, padding=7),
            nn.InstanceNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 256, kernel_size=15, stride=2, padding=7),
            nn.InstanceNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Conv1d(256, 512, kernel_size=15, stride=2, padding=7),
            nn.InstanceNorm1d(512),
            nn.LeakyReLU(0.2))

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(512, 256, kernel_size=15, stride=2, padding=7, output_padding=1),
            nn.InstanceNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(256, 128, kernel_size=15, stride=2, padding=7, output_padding=1),
            nn.InstanceNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(128, 64, kernel_size=15, stride=2, padding=7, output_padding=1),
            nn.InstanceNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(64, 1, kernel_size=15, stride=2, padding=7, output_padding=1),
            nn.Tanh())

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


# Dataset class
class WaveformDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, max_length, sample_rate=16000):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.max_length = max_length
        self.sample_rate = sample_rate
        self.files = [f for f in os.listdir(noisy_dir) if f.endswith('.wav')]

    def __len__(self):
        return len(self.files)

    def pad_or_truncate(self, waveform):
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        pad_size = self.max_length - waveform.size(1)
        return torch.nn.functional.pad(waveform, (0, pad_size))

    def __getitem__(self, idx):
        filename = self.files[idx]

        # Load noisy audio
        noisy_path = os.path.join(self.noisy_dir, filename)
        noisy_waveform, sr = torchaudio.load(noisy_path)
        if sr != self.sample_rate:
            noisy_waveform = torchaudio.functional.resample(noisy_waveform, sr, self.sample_rate)
        noisy_waveform = self.pad_or_truncate(noisy_waveform)

        # Load clean audio
        clean_path = os.path.join(self.clean_dir, filename)
        clean_waveform, sr = torchaudio.load(clean_path)
        if sr != self.sample_rate:
            clean_waveform = torchaudio.functional.resample(clean_waveform, sr, self.sample_rate)
        clean_waveform = self.pad_or_truncate(clean_waveform)

        # Corrected normalization
        noisy_waveform = noisy_waveform / (torch.max(torch.abs(noisy_waveform)) + 1e-7)
        clean_waveform = clean_waveform / (torch.max(torch.abs(clean_waveform)) + 1e-7)

        return noisy_waveform, clean_waveform


# Training function
def train():
    # Create directories
    os.makedirs(CONFIG["model_save_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)

    # Initialize
    device = torch.device(CONFIG["device"])
    model = WaveformUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    criterion = nn.L1Loss()
    scaler = GradScaler()

    # Dataset and loader
    dataset = WaveformDataset(
        CONFIG["noisy_dir"],
        CONFIG["clean_dir"],
        CONFIG["max_length"],
        CONFIG["sample_rate"]
    )

    # Split into train and validation
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(CONFIG["num_epochs"]):
        model.train()
        epoch_train_loss = 0.0

        # Training
        for noisy, clean in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{CONFIG['num_epochs']}"):
            noisy = noisy.to(device)
            clean = clean.to(device)

            optimizer.zero_grad()

            with autocast():
                enhanced = model(noisy)
                loss = criterion(enhanced, clean)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_train_loss += loss.item()

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy = noisy.to(device)
                clean = clean.to(device)

                enhanced = model(noisy)
                loss = criterion(enhanced, clean)
                epoch_val_loss += loss.item()

        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(CONFIG["model_save_dir"], "best_model.pth"))
            print(f"Saved new best model with val loss: {best_val_loss:.4f}")

        print(f"Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # Save training results
    results = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "config": CONFIG,
        "timestamp": datetime.now().isoformat()
    }

    torch.save(results, os.path.join(CONFIG["results_dir"], "training_results.pt"))

    # Plot losses
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(CONFIG["results_dir"], "loss_plot.png"))
    plt.close()

    print("Training complete!")


if __name__ == "__main__":
    train()