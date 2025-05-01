import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # Ensure consistent device ordering
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # This must come BEFORE torch imports
# IMPORTANT: Set this BEFORE torch imports
os.environ["OMP_NUM_THREADS"] = "1"  # Critical for multiprocessing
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
from torch.cuda import device_count, set_device
import torch.multiprocessing as mp

# Force single GPU usage
set_device(0)  # Explicitly set before any CUDA operations
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
mp.set_start_method('spawn', force=True)  # Essential for CUDA + multiprocessing
print(f"PyTorch sees {device_count()} GPU(s)")
print(f"Using GPU: {torch.cuda.get_device_name(0)}")

# Configuration
CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/cv/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/train/clean",
    "sample_rate": 16000,
    "batch_size": 128,
    "num_epochs": 10,
    "lr": 1e-4,
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "model_save_dir": "/home/users0/haquefa/thesis/models/waveform",
    "results_dir": "/home/users0/haquefa/data/cv/waveform_results",
    "max_length": 16000 * 5,  # 5 seconds
    "num_workers": 16,  # For your 64-core system
    "debug_mode": True  # Added for troubleshooting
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
        if CONFIG["debug_mode"]:
            print("\n[DEBUG] Initializing dataset...")

        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.max_length = max_length
        self.sample_rate = sample_rate

        # Verify directories
        if not os.path.exists(noisy_dir):
            raise FileNotFoundError(f"Noisy directory not found: {noisy_dir}")
        if not os.path.exists(clean_dir):
            raise FileNotFoundError(f"Clean directory not found: {clean_dir}")

        # List files
        self.files = [f for f in os.listdir(noisy_dir) if f.endswith('.wav')]
        if CONFIG["debug_mode"]:
            print(f"Found {len(self.files)} files in noisy directory")
            if len(self.files) > 0:
                print(f"First file: {self.files[0]}")
            else:
                print("Warning: No WAV files found!")

    def __len__(self):
        return len(self.files)

    def pad_or_truncate(self, waveform):
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        pad_size = self.max_length - waveform.size(1)
        return torch.nn.functional.pad(waveform, (0, pad_size))

    def __getitem__(self, idx):
        filename = self.files[idx]
        if CONFIG["debug_mode"] and idx < 3:  # Only print first few samples
            print(f"\n[DEBUG] Loading {filename} (index {idx})")

        try:
            # Load through symlinks
            noisy_path = os.path.join(self.noisy_dir, filename)
            clean_path = os.path.join(self.clean_dir, filename)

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

            # Normalize with stability checks
            noisy_max = torch.max(torch.abs(noisy_waveform))
            clean_max = torch.max(torch.abs(clean_waveform))

            if noisy_max < 1e-5:  # Nearly silent
                noisy_waveform = torch.randn_like(noisy_waveform) * 1e-3
            else:
                noisy_waveform = noisy_waveform / (noisy_max + 1e-7)

            if clean_max < 1e-5:
                clean_waveform = torch.randn_like(clean_waveform) * 1e-3
            else:
                clean_waveform = clean_waveform / (clean_max + 1e-7)

            return noisy_waveform, clean_waveform

        except Exception as e:
            print(f"\n[ERROR] Failed to load {filename}: {str(e)}")
            # Return silent audio with correct shape
            dummy = torch.zeros(1, self.max_length)
            return dummy, dummy


def train():
    # System checks
    print("\n=== System Check ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Using device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    torch.cuda.empty_cache()

    # Create directories
    os.makedirs(CONFIG["model_save_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)

    # Initialize model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = WaveformUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    criterion = nn.L1Loss()
    scaler = GradScaler()

    # Dataset initialization
    print("\n=== Dataset Initialization ===")
    try:
        dataset = WaveformDataset(
            CONFIG["noisy_dir"],
            CONFIG["clean_dir"],
            CONFIG["max_length"],
            CONFIG["sample_rate"]
        )
        print(f"Dataset initialized with {len(dataset)} samples")

        # Test single sample
        test_sample = dataset[0]
        print(f"Test sample shapes - noisy: {test_sample[0].shape}, clean: {test_sample[1].shape}")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Dataset failed: {str(e)}")
        return

    # Split dataset
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    # DataLoader settings
    loader_settings = {
        "batch_size": CONFIG["batch_size"],
        "num_workers": CONFIG["num_workers"],
        "pin_memory": True,
        "persistent_workers": CONFIG["num_workers"] > 0,
        "multiprocessing_context": 'spawn'
    }

    # Initialize DataLoaders
    try:
        train_loader = DataLoader(train_dataset, shuffle=True, **loader_settings)
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_settings)

        # Test batch loading
        test_batch = next(iter(train_loader))
        print(f"\nFirst training batch - noisy: {test_batch[0].shape}, clean: {test_batch[1].shape}")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] DataLoader failed: {str(e)}")
        return

    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    print("\n=== Starting Training ===")
    for epoch in range(CONFIG["num_epochs"]):
        model.train()
        epoch_train_loss = 0.0

        # Training
        for noisy, clean in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{CONFIG['num_epochs']}"):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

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
                noisy = noisy.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)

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

    # Save results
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