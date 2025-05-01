import os

from scripts.utils import print_system_time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # Make both GPUs visible
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
import psutil
import time

# Configuration
CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/cv/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/train/clean",
    "sample_rate": 16000,
    "batch_size": 256,  # Increased batch size
    "num_epochs": 10,
    "lr": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",  # Let DataParallel handle assignment
    "model_save_dir": "/home/users0/haquefa/thesis/models/waveform",
    "results_dir": "/home/users0/haquefa/data/cv/waveform_results",
    "max_length": 16000 * 5,
    "num_workers": 8,  # Reduced workers for stability
    "checkpoint_interval": 1000,  # Save checkpoint every N batches
    "grad_accumulation": 2,  # Gradient accumulation steps
    "mixed_precision": True
}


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


class WaveformDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, max_length, sample_rate=16000):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.max_length = max_length
        self.sample_rate = sample_rate
        self.files = [f for f in os.listdir(noisy_dir) if f.endswith('.wav')]

        # Verify first few files
        for f in self.files[:5]:
            noisy_path = os.path.realpath(os.path.join(noisy_dir, f))
            if not os.path.exists(noisy_path):
                raise FileNotFoundError(f"File not found: {noisy_path}")

    def __len__(self):
        return len(self.files)

    def pad_or_truncate(self, waveform):
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        pad_size = self.max_length - waveform.size(1)
        return torch.nn.functional.pad(waveform, (0, pad_size))

    def __getitem__(self, idx):
        filename = self.files[idx]
        try:
            noisy_path = os.path.realpath(os.path.join(self.noisy_dir, filename))
            clean_path = os.path.realpath(os.path.join(self.clean_dir, filename))

            noisy_waveform, sr_n = torchaudio.load(noisy_path)
            clean_waveform, sr_c = torchaudio.load(clean_path)

            # Resample if needed
            if sr_n != self.sample_rate:
                noisy_waveform = torchaudio.functional.resample(noisy_waveform, sr_n, self.sample_rate)
            if sr_c != self.sample_rate:
                clean_waveform = torchaudio.functional.resample(clean_waveform, sr_c, self.sample_rate)

            # Process waveforms
            noisy_waveform = self.pad_or_truncate(noisy_waveform)
            clean_waveform = self.pad_or_truncate(clean_waveform)

            # Normalize
            noisy_max = torch.max(torch.abs(noisy_waveform))
            clean_max = torch.max(torch.abs(clean_waveform))

            noisy_waveform = noisy_waveform / (noisy_max + 1e-7)
            clean_waveform = clean_waveform / (clean_max + 1e-7)

            return noisy_waveform, clean_waveform

        except Exception as e:
            print(f"Error loading {filename}: {str(e)}")
            # Return silent audio
            return torch.zeros(1, self.max_length), torch.zeros(1, self.max_length)


def log_system_stats():
    mem = psutil.virtual_memory()
    stats = f"""
    System Stats:
    CPU: {psutil.cpu_percent()}% | Cores: {psutil.cpu_count()}
    Memory: {mem.used / 1e9:.1f}GB/{mem.total / 1e9:.1f}GB ({mem.percent}%)
    Disk Free: {psutil.disk_usage('/').free / 1e9:.1f}GB
    """
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            stats += f"GPU {i}: {torch.cuda.memory_allocated(i) / 1e9:.2f}GB/{torch.cuda.get_device_properties(i).total_memory / 1e9:.2f}GB\n"
    print(stats)


def train():
    # System checks
    print("\n=== System Check ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device count: {torch.cuda.device_count()}")
    log_system_stats()

    # Create directories
    os.makedirs(CONFIG["model_save_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)

    # Initialize model
    model = WaveformUNet()
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    model.to(CONFIG["device"])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    criterion = nn.L1Loss()
    scaler = GradScaler(enabled=CONFIG["mixed_precision"])

    # Dataset and DataLoader
    dataset = WaveformDataset(
        CONFIG["noisy_dir"],
        CONFIG["clean_dir"],
        CONFIG["max_length"],
        CONFIG["sample_rate"]
    )

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    loader_settings = {
        "batch_size": CONFIG["batch_size"],
        "num_workers": CONFIG["num_workers"],
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 1,
        "multiprocessing_context": 'spawn'
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_settings)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_settings)

    # Training variables
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    global_step = 0

    print("\n=== Starting Training ===")
    for epoch in range(CONFIG["num_epochs"]):
        print_system_time()
        model.train()
        epoch_train_loss = 0.0
        optimizer.zero_grad()

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{CONFIG['num_epochs']}")
        for batch_idx, (noisy, clean) in enumerate(progress_bar):
            noisy = noisy.to(CONFIG["device"], non_blocking=True)
            clean = clean.to(CONFIG["device"], non_blocking=True)

            with autocast(enabled=CONFIG["mixed_precision"]):
                enhanced = model(noisy)
                loss = criterion(enhanced, clean) / CONFIG["grad_accumulation"]

            scaler.scale(loss).backward()

            if (batch_idx + 1) % CONFIG["grad_accumulation"] == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                global_step += 1

            epoch_train_loss += loss.item() * CONFIG["grad_accumulation"]

            # Logging and checkpointing
            if batch_idx % 100 == 0:
                progress_bar.set_postfix({
                    'loss': loss.item() * CONFIG["grad_accumulation"],
                    'gpu_mem': f"{torch.cuda.memory_allocated() / 1e9:.1f}GB"
                })
                torch.cuda.empty_cache()

            if global_step % CONFIG["checkpoint_interval"] == 0:
                checkpoint_path = os.path.join(CONFIG["model_save_dir"], f"checkpoint_ep{epoch}_step{global_step}.pt")
                torch.save({
                    'epoch': epoch,
                    'step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                }, checkpoint_path)
                print(f"\nSaved checkpoint to {checkpoint_path}")

        # Validation
        if epoch > 0:  # Skip validation for first epoch
            model.eval()
            epoch_val_loss = 0.0
            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy = noisy.to(CONFIG["device"], non_blocking=True)
                    clean = clean.to(CONFIG["device"], non_blocking=True)

                    enhanced = model(noisy)
                    loss = criterion(enhanced, clean)
                    epoch_val_loss += loss.item()

            avg_train_loss = epoch_train_loss / len(train_loader)
            avg_val_loss = epoch_val_loss / len(val_loader)
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)

            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                model_path = os.path.join(CONFIG["model_save_dir"], "best_model.pth")
                torch.save(model.state_dict(), model_path)
                print(f"Saved new best model with val loss: {best_val_loss:.4f}")

            print(f"Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        log_system_stats()

    # Save final results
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

    print("\nTraining complete!")


if __name__ == "__main__":
    train()