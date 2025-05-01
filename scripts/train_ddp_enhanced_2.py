import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from scripts.dataset import WaveformDataset
from scripts.model_enhanced import UNetGenerator, Discriminator
from scripts.utils import print_system_time

# Configuration
CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/cv/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/train/clean",
    "sample_rate": 16000,
    "max_length": 16000 * 5  # 5 seconds of audio
}

# --------------------------
# TRAINING UTILITIES
# --------------------------
def extract_features(waveform, device='cuda'):
    """Convert waveform to Mel-spectrogram"""
    waveform = waveform.to(device)
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        hop_length=160,
        n_mels=64,
        power=1.0
    ).to(device)

    return torch.log(mel_transform(waveform) + 1e-7)


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    print(f"Rank {rank}: Initializing NCCL...")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    print(f"Rank {rank}: NCCL initialized")


def cleanup():
    dist.destroy_process_group()


# --------------------------
# MAIN TRAINING LOOP
# --------------------------
def train(rank, world_size):
    print(f"[Rank {rank}] Starting training on GPU {rank} with world size {world_size}")
    setup(rank, world_size)
    torch.cuda.set_device(rank)

    print(f"[Rank {rank}] Initializing models")
    generator = DDP(UNetGenerator().to(rank), device_ids=[rank])
    discriminator = DDP(Discriminator().to(rank), device_ids=[rank])

    optimizer_G = torch.optim.RAdam(generator.parameters(), lr=3e-5)
    optimizer_D = torch.optim.RAdam(discriminator.parameters(), lr=1e-4)
    scaler = GradScaler()

    print(f"[Rank {rank}] Loading dataset from {CONFIG['noisy_dir']} and {CONFIG['clean_dir']}")
    full_dataset = WaveformDataset(
        noisy_dir=CONFIG["noisy_dir"],
        clean_dir=CONFIG["clean_dir"],
        max_length=CONFIG["max_length"],
        sample_rate=CONFIG["sample_rate"]
    )
    val_ratio = 0.1
    val_len = int(len(full_dataset) * val_ratio)
    train_len = len(full_dataset) - val_len
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_len, val_len])
    print(f"[Rank {rank}] Dataset split: {train_len} training samples, {val_len} validation samples")

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=128, sampler=train_sampler,
                              num_workers=4, pin_memory=True, persistent_workers=True, timeout=120)
    val_loader = DataLoader(val_dataset, batch_size=128, sampler=val_sampler,
                            num_workers=4, pin_memory=True, persistent_workers=True, timeout=120)

    best_val_loss = float('inf')

    print(f"[Rank {rank}] Starting training loop")
    for epoch in range(20):
        print_system_time()
        print(f"[Rank {rank}] Epoch {epoch} started")
        train_sampler.set_epoch(epoch)

        generator.train()
        discriminator.train()

        for i, (noisy, clean) in enumerate(train_loader):
            noisy, clean = noisy.to(rank), clean.to(rank)

            with autocast():
                noisy_feats = extract_features(noisy, device=rank)
                clean_feats = extract_features(clean, device=rank)

                # Discriminator step
                optimizer_D.zero_grad()
                fake = generator(noisy_feats)
                real_pred = discriminator(clean_feats)
                fake_pred = discriminator(fake.detach())
                d_loss = (F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred)) +
                          F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))) / 2
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_D)

                # Generator step
                optimizer_G.zero_grad()
                fake = generator(noisy_feats)
                g_loss = F.binary_cross_entropy_with_logits(discriminator(fake), torch.ones_like(fake_pred)) + \
                         F.l1_loss(fake, clean_feats) * 150
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)
                scaler.update()

            if i % 10 == 0 and rank == 0:
                print(f"[Rank {rank}] Epoch {epoch} | Batch {i}/{len(train_loader)} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

        # Validation
        print(f"[Rank {rank}] Running validation at epoch {epoch}")
        generator.eval()
        val_loss = 0.0
        with torch.no_grad():
            for j, (noisy, clean) in enumerate(val_loader):
                noisy, clean = noisy.to(rank), clean.to(rank)
                noisy_feats = extract_features(noisy, device=rank)
                clean_feats = extract_features(clean, device=rank)
                fake = generator(noisy_feats)
                loss = F.l1_loss(fake, clean_feats, reduction='sum').item()
                val_loss += loss

                if j == 0 and rank == 0:
                    print(f"[Rank {rank}] Validation sample loss: {loss:.4f}")

        val_loss /= len(val_dataset)

        if rank == 0:
            print(f"[Rank {rank}] Epoch {epoch} complete | Avg Validation L1 Loss: {val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = f"best_generator_epoch_{epoch}.pth"
                torch.save(generator.module.state_dict(), model_path)
                print(f"[Rank {rank}] ✅ New best model saved to {model_path}")

    print(f"[Rank {rank}] Training complete. Cleaning up...")
    cleanup()


if __name__ == "__main__":
    print_system_time()
    world_size = torch.cuda.device_count()
    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size, join=True)