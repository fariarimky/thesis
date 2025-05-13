# train.py
import os
import random
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import GradScaler, autocast
import torchaudio

from dataset import MelDataset
from model import Generator, Discriminator

# ------------------- Configurable Parameters -------------------
clean_dir = "/home/users0/haquefa/data/cv/mel/clean"
noisy_dir = "/home/users0/haquefa/data/cv/mel/noisy"
sample_rate = 16000
epochs = 100
batch_size = 8            # batch size per GPU
learning_rate = 1e-4
lambda_l1 = 100.0         # weight for L1 loss
lambda_adv = 1.0          # weight for adversarial loss
lambda_stft = 5.0         # weight for STFT magnitude loss
use_stft_loss = True      # whether to include STFT loss
fixed_length = None       # set to an integer (number of frames) for fixed-length spectrograms
# ---------------------------------------------------------------

# Initialize DistributedDataParallel (DDP)
rank = int(os.environ.get("RANK", 0))
world_size = int(os.environ.get("WORLD_SIZE", 1))
local_rank = int(os.environ.get("LOCAL_RANK", 0))
if world_size > 1:
    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Logging (only rank 0 prints)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("train")
if rank != 0:
    logger.setLevel(logging.ERROR)

# Reproducibility
random.seed(42)
torch.manual_seed(42)

# Create dataset and split into train/test
full_dataset = MelDataset(clean_dir, noisy_dir, fixed_length=fixed_length)
dataset_size = len(full_dataset)
indices = list(range(dataset_size))
random.shuffle(indices)
split_idx = int(0.1 * dataset_size)  # 10% for test
test_indices = indices[:split_idx]
train_indices = indices[split_idx:]
train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
# Save test file names for later inference/evaluation
if rank == 0:
    with open("test_files.txt", "w") as f:
        for idx in test_indices:
            f.write(full_dataset.file_list[idx] + "\n")

# Data loaders
if world_size > 1:
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
else:
    train_sampler = None
    test_sampler = None
train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler,
                          shuffle=(train_sampler is None), num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler,
                         shuffle=False, num_workers=2, pin_memory=True)

# Initialize models
generator = Generator().to(device)
discriminator = Discriminator().to(device)
if world_size > 1:
    generator = nn.parallel.DistributedDataParallel(generator, device_ids=[local_rank], output_device=local_rank)
    discriminator = nn.parallel.DistributedDataParallel(discriminator, device_ids=[local_rank], output_device=local_rank)

# Optimizers
optimizer_G = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

# Loss criteria
criterion_adv = nn.BCEWithLogitsLoss().to(device)
criterion_L1 = nn.L1Loss().to(device)

# Prepare filter for STFT loss if used (pseudo-inverse mel filter)
if use_stft_loss:
    n_fft = 512
    n_mels = 80
    mel_fb = torchaudio.functional.create_fb_matrix(n_fft//2 + 1, f_min=0.0, f_max=sample_rate/2,
                                                    n_mels=n_mels, sample_rate=sample_rate)
    mel_pinv = torch.pinverse(mel_fb).to(device)  # pseudo-inverse of mel filter bank
    eps = 1e-9

scaler = GradScaler()
best_val_l1 = float("inf")

for epoch in range(1, epochs + 1):
    if train_sampler:
        train_sampler.set_epoch(epoch)
    generator.train()
    discriminator.train()
    running_loss_G = 0.0
    running_loss_D = 0.0
    for noisy_mel, clean_mel in train_loader:
        noisy_mel = noisy_mel.to(device, non_blocking=True)
        clean_mel = clean_mel.to(device, non_blocking=True)
        bs = noisy_mel.size(0)

        # Train Discriminator
        optimizer_D.zero_grad(set_to_none=True)
        with autocast():
            fake_mel = generator(noisy_mel)
            real_logits = discriminator(clean_mel)
            fake_logits = discriminator(fake_mel.detach())
            loss_D_real = criterion_adv(real_logits, torch.ones_like(real_logits))
            loss_D_fake = criterion_adv(fake_logits, torch.zeros_like(fake_logits))
            loss_D = loss_D_real + loss_D_fake
        scaler.scale(loss_D).backward()
        scaler.step(optimizer_D)

        # Train Generator
        optimizer_G.zero_grad(set_to_none=True)
        with autocast():
            fake_mel = generator(noisy_mel)
            fake_logits_G = discriminator(fake_mel)
            adv_loss_G = criterion_adv(fake_logits_G, torch.ones_like(fake_logits_G))
            l1_loss = criterion_L1(fake_mel, clean_mel)
            stft_loss = 0.0
            if use_stft_loss:
                # Convert log-mel (dB) to linear power for spectral loss
                clean_power = (10.0 ** (clean_mel.squeeze(1) / 10.0)).clamp(min=eps)   # [B, 80, T]
                fake_power = (10.0 ** (fake_mel.squeeze(1) / 10.0)).clamp(min=eps)
                # Compute average L1 loss on linear magnitude spectrograms
                lin_loss = 0.0
                for b in range(bs):
                    lin_power_clean = torch.matmul(mel_pinv, clean_power[b])  # [n_freq, T]
                    lin_power_fake = torch.matmul(mel_pinv, fake_power[b])
                    lin_power_clean = lin_power_clean.clamp(min=0.0)
                    lin_power_fake = lin_power_fake.clamp(min=0.0)
                    lin_mag_clean = torch.sqrt(lin_power_clean + eps)
                    lin_mag_fake = torch.sqrt(lin_power_fake + eps)
                    lin_loss += torch.mean(torch.abs(lin_mag_fake - lin_mag_clean))
                stft_loss = lin_loss / bs
            loss_G = lambda_l1 * l1_loss + lambda_adv * adv_loss_G + lambda_stft * stft_loss
        scaler.scale(loss_G).backward()
        scaler.step(optimizer_G)
        scaler.update()

        running_loss_D += loss_D.item() * bs
        running_loss_G += loss_G.item() * bs

    # Compute average losses for the epoch
    epoch_loss_D = running_loss_D / len(train_dataset)
    epoch_loss_G = running_loss_G / len(train_dataset)

    # Validation (only on rank 0)
    if rank == 0:
        generator.eval()
        val_l1 = 0.0
        with torch.no_grad():
            for noisy_mel, clean_mel in test_loader:
                noisy_mel = noisy_mel.to(device, non_blocking=True)
                clean_mel = clean_mel.to(device, non_blocking=True)
                enhanced_mel = generator(noisy_mel)
                val_l1 += criterion_L1(enhanced_mel, clean_mel).item() * noisy_mel.size(0)
        val_l1 = val_l1 / len(test_dataset)
        logger.info(f"Epoch {epoch}: G_loss={epoch_loss_G:.4f}, D_loss={epoch_loss_D:.4f}, Val_L1={val_l1:.4f}")
        # Save checkpoint for this epoch
        os.makedirs("checkpoints", exist_ok=True)
        gen_state = generator.module.state_dict() if hasattr(generator, "module") else generator.state_dict()
        disc_state = discriminator.module.state_dict() if hasattr(discriminator, "module") else discriminator.state_dict()
        torch.save({
            "epoch": epoch,
            "generator": gen_state,
            "discriminator": disc_state,
            "optimizer_G": optimizer_G.state_dict(),
            "optimizer_D": optimizer_D.state_dict()
        }, f"checkpoints/checkpoint_epoch_{epoch}.pth")
        # Save best generator model
        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            torch.save({"epoch": epoch, "generator": gen_state}, "checkpoints/best_generator.pth")
    if world_size > 1:
        dist.barrier()

if world_size > 1:
    dist.destroy_process_group()

