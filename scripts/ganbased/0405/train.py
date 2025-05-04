import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from dataset import WaveformDataset
from model import UNetGenerator, Discriminator

# Configuration
CONFIG = {
    "noisy_dir": "/path/to/noisy/train",
    "clean_dir": "/path/to/clean/train",
    "val_noisy_dir": "/path/to/noisy/val",
    "val_clean_dir": "/path/to/clean/val",
    "sample_rate": 16000,
    "max_length": 16000 * 5,  # 5 seconds
    "batch_size": 32,
    "num_epochs": 100,
    "log_dir": "./logs",
    "checkpoint_dir": "./checkpoints",
    "resume": True,
    "mixed_precision": True
}


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def extract_features(waveform, device='cuda'):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=80,
        power=1.0
    ).to(device)

    # Convert to log scale with clipping
    mel = mel_transform(waveform)
    return torch.log(torch.clamp(mel, min=1e-5))


def train(rank, world_size):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Initialize models
    generator = DDP(UNetGenerator().to(device), device_ids=[rank])
    discriminator = DDP(Discriminator().to(device), device_ids=[rank])

    # Optimizers and scaler
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))
    scaler = GradScaler(enabled=CONFIG["mixed_precision"])

    # Load checkpoint if resuming
    start_epoch = 0
    if CONFIG["resume"] and os.path.exists(f"{CONFIG['checkpoint_dir']}/latest.pt"):
        checkpoint = torch.load(f"{CONFIG['checkpoint_dir']}/latest.pt", map_location=device)
        generator.module.load_state_dict(checkpoint["generator"])
        discriminator.module.load_state_dict(checkpoint["discriminator"])
        optimizer_G.load_state_dict(checkpoint["optimizer_G"])
        optimizer_D.load_state_dict(checkpoint["optimizer_D"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1

    # Datasets and loaders
    train_dataset = WaveformDataset(
        CONFIG["noisy_dir"], CONFIG["clean_dir"],
        CONFIG["max_length"], CONFIG["sample_rate"]
    )
    val_dataset = WaveformDataset(
        CONFIG["val_noisy_dir"], CONFIG["val_clean_dir"],
        CONFIG["max_length"], CONFIG["sample_rate"]
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"],
        sampler=train_sampler, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG["batch_size"],
        sampler=val_sampler, num_workers=4, pin_memory=True
    )

    # Training loop
    for epoch in range(start_epoch, CONFIG["num_epochs"]):
        train_sampler.set_epoch(epoch)

        for i, (noisy, clean) in enumerate(train_loader):
            noisy, clean = noisy.to(device), clean.to(device)

            with autocast(enabled=CONFIG["mixed_precision"]):
                # Feature extraction
                noisy_feats = extract_features(noisy, device)
                clean_feats = extract_features(clean, device)

                # Train discriminator
                optimizer_D.zero_grad()
                fake_feats = generator(noisy_feats)

                real_pred = discriminator(clean_feats)
                fake_pred = discriminator(fake_feats.detach())

                d_loss_real = F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred))
                d_loss_fake = F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))
                d_loss = (d_loss_real + d_loss_fake) / 2

                scaler.scale(d_loss).backward()
                scaler.step(optimizer_D)

                # Train generator
                optimizer_G.zero_grad()
                fake_feats = generator(noisy_feats)
                fake_pred = discriminator(fake_feats)

                g_loss_adv = F.binary_cross_entropy_with_logits(fake_pred, torch.ones_like(fake_pred))
                g_loss_l1 = F.l1_loss(fake_feats, clean_feats)
                g_loss = g_loss_adv + 100 * g_loss_l1

                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)
                scaler.update()

            if rank == 0 and i % 10 == 0:
                print(f"Epoch {epoch} | Batch {i} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

        # Validation
        if rank == 0:
            generator.eval()
            val_loss = 0.0
            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy, clean = noisy.to(device), clean.to(device)
                    noisy_feats = extract_features(noisy, device)
                    clean_feats = extract_features(clean, device)

                    fake_feats = generator(noisy_feats)
                    val_loss += F.l1_loss(fake_feats, clean_feats).item()

            val_loss /= len(val_loader)
            print(f"Validation L1 Loss: {val_loss:.4f}")

            # Save checkpoint
            torch.save({
                "epoch": epoch,
                "generator": generator.module.state_dict(),
                "discriminator": discriminator.module.state_dict(),
                "optimizer_G": optimizer_G.state_dict(),
                "optimizer_D": optimizer_D.state_dict(),
                "scaler": scaler.state_dict(),
                "val_loss": val_loss
            }, f"{CONFIG['checkpoint_dir']}/latest.pt")

    cleanup()


if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size, join=True)