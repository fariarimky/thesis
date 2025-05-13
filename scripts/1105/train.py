import os
import random
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, DistributedSampler
from torch.cuda.amp import GradScaler, autocast
import torchaudio
from dataset import MelDataset
from model import Generator, Discriminator
from typing import Optional

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7,8"
# ========== CONFIG ==========
CLEAN_DIR = "/home/users0/haquefa/data/cv/mel/clean"
NOISY_DIR = "/home/users0/haquefa/data/cv/mel/noisy"
BATCH_SIZE = 64
EPOCHS = 100
PATIENCE = 10
LR = 1e-4
FIXED_LENGTH = 256
SAMPLE_RATE = 16000
SAVE_DIR = "/home/users0/haquefa/data/cv/checkpoints"
LAMBDA_L1 = 100.0
LAMBDA_ADV = 1.0
LAMBDA_STFT = 5.0

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def train_worker(rank, world_size):

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    setup(rank, world_size)


    os.makedirs(SAVE_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(SAVE_DIR, f"train_rank{rank}.log")),
            logging.StreamHandler()
        ]
    )

    # ========== DATASET ==========
    full_dataset = MelDataset(CLEAN_DIR, NOISY_DIR, fixed_length=FIXED_LENGTH)
    total_size = len(full_dataset)
    indices = list(range(total_size))
    random.seed(42)
    random.shuffle(indices)
    val_split = int(0.1 * total_size)
    test_split = int(0.2 * total_size)
    val_indices = indices[:val_split]
    test_indices = indices[val_split:test_split]
    train_indices = indices[test_split:]

    if rank == 0:
        with open("test_files.txt", "w") as f:
            for idx in test_indices:
                f.write(full_dataset.file_list[idx] + "\n")

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
                              shuffle=False, num_workers=16, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
                            shuffle=False, num_workers=8, persistent_workers=True)

    # ========== MODEL ==========
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    generator = DDP(generator, device_ids=[rank])
    discriminator = DDP(discriminator, device_ids=[rank])

    optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))
    criterion_L1 = nn.L1Loss()
    criterion_adv = nn.BCEWithLogitsLoss()
    scaler = GradScaler()

    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=256,
        n_mels=80,
        power=1.0
    ).to(device)
    mel_fb = mel_spectrogram.mel_scale.fb.to(device)
    mel_pinv = torch.pinverse(mel_fb).to(device)
    eps = 1e-9

    best_val_loss = float("inf")
    no_improve_epochs = 0

    logging.info(f"🚀 Starting training | Rank: {rank} | World Size: {world_size} | Device: {device}")
    logging.info(f"🔢 Total samples: {total_size} | Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        generator.train(); discriminator.train()
        total_G, total_D = 0.0, 0.0

        for batch_idx, (noisy, clean) in enumerate(train_loader):
            if batch_idx == 0 and rank == 0:
                logging.info(f"📦 Input shape: {noisy.shape}, Target shape: {clean.shape}")
            noisy, clean = noisy.to(device).unsqueeze(1), clean.to(device).unsqueeze(1)
            bs = noisy.size(0)

            # === Train Discriminator ===
            optimizer_D.zero_grad()
            with autocast():
                fake = generator(noisy)
                pred_real = discriminator(clean)
                pred_fake = discriminator(fake.detach())
                loss_D = criterion_adv(pred_real, torch.ones_like(pred_real)) + \
                         criterion_adv(pred_fake, torch.zeros_like(pred_fake))
            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)

            # === Train Generator ===
            optimizer_G.zero_grad()
            with autocast():
                fake = generator(noisy)
                pred = discriminator(fake)
                l1_loss = criterion_L1(fake, clean)
                adv_loss = criterion_adv(pred, torch.ones_like(pred))

                def logmel_to_linear_db(mel_db):
                    power = (10.0 ** (mel_db.squeeze(1) / 10.0)).clamp(min=eps)
                    power = power.permute(0, 2, 1)
                    lin_power = torch.matmul(power, mel_pinv)
                    lin_mag = torch.sqrt(lin_power.clamp(min=0.0)).permute(0, 2, 1)
                    return lin_mag

                stft_loss = 0.0
                for i in range(bs):
                    lin_fake = logmel_to_linear_db(fake[i:i+1])
                    lin_clean = logmel_to_linear_db(clean[i:i+1])
                    stft_loss += torch.mean(torch.abs(lin_fake - lin_clean))
                stft_loss /= bs

                loss_G = LAMBDA_L1 * l1_loss + LAMBDA_ADV * adv_loss + LAMBDA_STFT * stft_loss

            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)
            scaler.update()

            total_D += loss_D.item() * bs
            total_G += loss_G.item() * bs

        generator.eval()
        val_loss = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device).unsqueeze(1), clean.to(device).unsqueeze(1)
                fake = generator(noisy)
                val_loss += criterion_L1(fake, clean).item() * noisy.size(0)
        val_loss /= len(val_dataset)

        if rank == 0:
            logging.info(f"Epoch {epoch} | G: {total_G/len(train_dataset):.4f} | D: {total_D/len(train_dataset):.4f} | Val L1: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve_epochs = 0
                torch.save(generator.module.state_dict(), os.path.join(SAVE_DIR, "best_generator.pth"))
                logging.info("✅ Saved best model")
            else:
                no_improve_epochs += 1
                logging.info(f"⚠️ No improvement for {no_improve_epochs} epoch(s)")
                if no_improve_epochs >= PATIENCE:
                    logging.info("⏹ Early stopping triggered")
                    break

    cleanup()

if __name__ == '__main__':
    from torch.multiprocessing import spawn
    available_gpus = list(range(torch.cuda.device_count()))
    world_size = len(available_gpus)
    if world_size < 1:
        raise RuntimeError("No available GPUs found.")
    spawn(train_worker, args=(world_size,), nprocs=world_size, join=True)
