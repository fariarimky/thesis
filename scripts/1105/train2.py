import os
import random
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, DistributedSampler
from torch.cuda.amp import GradScaler, autocast
import torchaudio
from dataset import MelDataset
from model import Generator, Discriminator
import datetime

# ========== NCCL AND TRAINING CONFIG ==========
os.environ['NCCL_BLOCKING_WAIT'] = '1'
os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'
os.environ['NCCL_DEBUG'] = 'INFO'

CLEAN_DIR = "/home/users0/haquefa/data/cv/mel/clean"
NOISY_DIR = "/home/users0/haquefa/data/cv/mel/noisy"
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10
BASE_LR = 1e-4
FIXED_LENGTH = 256
SAMPLE_RATE = 16000
SAVE_DIR = "/home/users0/haquefa/data/cv/checkpoints"

# Loss coefficients with dynamic scaling
BASE_LAMBDA_L1 = 15.0
BASE_LAMBDA_ADV = 1.5
BASE_LAMBDA_STFT = 3.0


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=3600)
    )


def cleanup():
    dist.destroy_process_group()


# Custom weight initialization
def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class EnhancedMelDataset(MelDataset):
    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        noisy_path = os.path.join(self.noisy_dir, file_name)
        clean_path = os.path.join(self.clean_dir, file_name)

        # Load and normalize mel spectrograms
        noisy_mel = torch.load(noisy_path).to(torch.float32)
        clean_mel = torch.load(clean_path).to(torch.float32)

        # Normalize to 0-1 range (assuming original range is -10dB to +10dB)
        noisy_mel = (noisy_mel + 10.0) / 10.0
        clean_mel = (clean_mel + 10.0) / 10.0

        if self.fixed_length is not None:
            T = noisy_mel.shape[-1]
            if T < self.fixed_length:
                pad_length = self.fixed_length - T
                noisy_mel = torch.nn.functional.pad(noisy_mel, (0, pad_length))
                clean_mel = torch.nn.functional.pad(clean_mel, (0, pad_length))
            elif T > self.fixed_length:
                noisy_mel = noisy_mel[..., :self.fixed_length]
                clean_mel = clean_mel[..., :self.fixed_length]

        return noisy_mel, clean_mel


def train_worker(rank, world_size):
    try:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        setup(rank, world_size)

        # ========== INITIALIZATION ==========
        os.makedirs(SAVE_DIR, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format=f'[%(asctime)s] [Rank {rank}] %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(SAVE_DIR, f"train_rank{rank}.log")),
                logging.StreamHandler()
            ]
        )

        # ========== DATASET & MODEL ==========
        full_dataset = EnhancedMelDataset(CLEAN_DIR, NOISY_DIR, FIXED_LENGTH)
        total_size = len(full_dataset)

        # Dataset splitting
        indices = list(range(total_size))
        random.shuffle(indices)
        val_split = int(0.1 * total_size)
        test_split = int(0.2 * total_size)
        train_indices = indices[test_split:]

        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, indices[:val_split])

        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            sampler=val_sampler,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        # Initialize models
        generator = Generator().to(device)
        discriminator = Discriminator().to(device)
        generator.apply(init_weights)
        discriminator.apply(init_weights)

        # Wrap with DDP
        generator = DDP(generator, device_ids=[rank], find_unused_parameters=True)
        discriminator = DDP(discriminator, device_ids=[rank], find_unused_parameters=True)

        # ========== OPTIMIZATION ==========
        optimizer_G = optim.Adam(
            generator.parameters(),
            lr=BASE_LR,
            betas=(0.5, 0.999),
            weight_decay=1e-5
        )
        optimizer_D = optim.Adam(
            discriminator.parameters(),
            lr=BASE_LR,
            betas=(0.5, 0.999),
            weight_decay=1e-5
        )

        # Learning rate schedulers
        scheduler_G = optim.lr_scheduler.ReduceLROnPlateau(optimizer_G, 'min', patience=5, factor=0.5)
        scheduler_D = optim.lr_scheduler.ReduceLROnPlateau(optimizer_D, 'min', patience=5, factor=0.5)

        criterion_L1 = nn.L1Loss()
        criterion_adv = nn.BCEWithLogitsLoss()
        scaler = GradScaler()

        # Mel configuration
        mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=1024,
            hop_length=256,
            n_mels=80,
            power=1.0
        ).to(device)
        mel_fb = mel_spectrogram.mel_scale.fb.to(device)
        mel_pinv = torch.pinverse(mel_fb).to(device)

        # ========== TRAINING LOOP ==========
        best_val_loss = float("inf")
        no_improve_epochs = 0

        logging.info(f"🚀 Starting training | World Size: {world_size} | Device: {device}")
        logging.info(f"🔢 Total samples: {total_size} | Train: {len(train_dataset)} | Val: {len(val_dataset)}")

        for epoch in range(1, EPOCHS + 1):
            train_sampler.set_epoch(epoch)
            generator.train()
            discriminator.train()

            # Dynamic loss scaling
            current_lambda_l1 = BASE_LAMBDA_L1 * (0.5 + 0.5 * min(1.0, epoch / 20))  # Ramp up over 20 epochs
            current_lambda_adv = BASE_LAMBDA_ADV * min(1.0, epoch / 10)  # Ramp up over 10 epochs

            total_G, total_D = 0.0, 0.0
            total_l1, total_adv, total_stft = 0.0, 0.0, 0.0

            for batch_idx, (noisy, clean) in enumerate(train_loader):
                try:
                    noisy = noisy.to(device, non_blocking=True)
                    clean = clean.to(device, non_blocking=True)
                    bs = noisy.size(0)

                    # === Discriminator Update ===
                    optimizer_D.zero_grad(set_to_none=True)

                    with autocast():
                        fake = generator(noisy)
                        fake = torch.clamp(fake, 0.0, 1.0)

                        # Real/Fake discrimination
                        pred_real = discriminator(clean)
                        pred_fake = discriminator(fake.detach())

                        # Adversarial loss
                        loss_D = criterion_adv(pred_real, torch.ones_like(pred_real)) + \
                                 criterion_adv(pred_fake, torch.zeros_like(pred_fake))

                        # Gradient penalty
                        alpha = torch.rand(bs, 1, 1, 1, device=device)
                        interpolates = (alpha * clean + (1 - alpha) * fake.detach()).requires_grad_(True)
                        disc_interpolates = discriminator(interpolates)
                        gradients = torch.autograd.grad(
                            outputs=disc_interpolates,
                            inputs=interpolates,
                            grad_outputs=torch.ones_like(disc_interpolates),
                            create_graph=True,
                            retain_graph=True,
                            only_inputs=True
                        )[0]
                        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
                        loss_D += 10.0 * gradient_penalty

                    if torch.isnan(loss_D).any():
                        raise RuntimeError("NaN in D loss")

                    scaler.scale(loss_D).backward()
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
                    scaler.step(optimizer_D)

                    # === Generator Update ===
                    optimizer_G.zero_grad(set_to_none=True)

                    with autocast():
                        fake = generator(noisy)
                        fake = torch.clamp(fake, 0.0, 1.0)

                        # Loss components
                        l1_loss = criterion_L1(fake, clean)
                        pred = discriminator(fake)
                        adv_loss = criterion_adv(pred, torch.ones_like(pred))

                        # STFT Loss
                        def logmel_to_linear(mel):
                            power = (10.0 * mel) - 10.0  # Reverse normalization
                            power = 10.0 ** (power.squeeze(1) / 10.0)
                            power = power.permute(0, 2, 1)
                            lin_power = torch.matmul(power, mel_pinv)
                            return torch.sqrt(lin_power.clamp(min=1e-5)).permute(0, 2, 1)

                        stft_loss = torch.mean(
                            torch.stack([torch.mean(torch.abs(logmel_to_linear(fake[i]) - logmel_to_linear(clean[i])))
                                         for i in range(bs)])
                        )

                        # Combined loss with dynamic weights
                        loss_G = (current_lambda_l1 * l1_loss +
                                  current_lambda_adv * adv_loss +
                                  BASE_LAMBDA_STFT * stft_loss)

                    if torch.isnan(loss_G).any():
                        raise RuntimeError("NaN in G loss")

                    scaler.scale(loss_G).backward()
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
                    scaler.step(optimizer_G)
                    scaler.update()

                    # Update totals
                    total_D += loss_D.item() * bs
                    total_G += loss_G.item() * bs
                    total_l1 += l1_loss.item() * bs
                    total_adv += adv_loss.item() * bs
                    total_stft += stft_loss.item() * bs

                    # Logging
                    if batch_idx % 50 == 0 and rank == 0:
                        avg_l1 = total_l1 / (batch_idx + 1) / BATCH_SIZE
                        avg_adv = total_adv / (batch_idx + 1) / BATCH_SIZE
                        avg_stft = total_stft / (batch_idx + 1) / BATCH_SIZE

                        logging.info(
                            f"Epoch {epoch} | Batch {batch_idx}\n"
                            f"  L1: {avg_l1:.4f} (λ={current_lambda_l1:.1f})\n"
                            f"  Adv: {avg_adv:.4f} (λ={current_lambda_adv:.1f})\n"
                            f"  STFT: {avg_stft:.4f} (λ={BASE_LAMBDA_STFT:.1f})\n"
                            f"  LR: {optimizer_G.param_groups[0]['lr']:.2e}"
                        )

                except Exception as e:
                    logging.error(f"Batch {batch_idx} error: {str(e)}")
                    continue

            # ========== VALIDATION ==========
            generator.eval()
            val_loss = 0.0
            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy = noisy.to(device, non_blocking=True)
                    clean = clean.to(device, non_blocking=True)
                    fake = generator(noisy)
                    val_loss += criterion_L1(fake, clean).item() * noisy.size(0)

            val_loss /= len(val_dataset)
            scheduler_G.step(val_loss)
            scheduler_D.step(val_loss)

            # Rank 0 logging and checkpointing
            if rank == 0:
                avg_G = total_G / len(train_dataset)
                avg_D = total_D / len(train_dataset)
                avg_l1 = total_l1 / len(train_dataset)
                avg_adv = total_adv / len(train_dataset)
                avg_stft = total_stft / len(train_dataset)

                logging.info(
                    f"\nEpoch {epoch} Summary:\n"
                    f"  Generator Loss: {avg_G:.4f}\n"
                    f"  - L1: {avg_l1:.4f}\n"
                    f"  - Adv: {avg_adv:.4f}\n"
                    f"  - STFT: {avg_stft:.4f}\n"
                    f"  Discriminator Loss: {avg_D:.4f}\n"
                    f"  Validation L1: {val_loss:.4f}\n"
                    f"  Learning Rate: {optimizer_G.param_groups[0]['lr']:.2e}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    no_improve_epochs = 0
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': generator.module.state_dict(),
                        'optimizer_state_dict': optimizer_G.state_dict(),
                        'loss': val_loss,
                        'lambdas': {
                            'l1': current_lambda_l1,
                            'adv': current_lambda_adv,
                            'stft': BASE_LAMBDA_STFT
                        }
                    }, os.path.join(SAVE_DIR, "best_generator.pth"))
                    logging.info("✅ Saved best model")
                else:
                    no_improve_epochs += 1
                    if no_improve_epochs >= PATIENCE:
                        logging.info("⏹ Early stopping triggered")
                        break

    except Exception as e:
        logging.error(f"Fatal error: {str(e)}")
        raise
    finally:
        cleanup()


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn', force=True)
    world_size = torch.cuda.device_count()

    try:
        spawn(
            train_worker,
            args=(world_size,),
            nprocs=world_size,
            join=True
        )
    except KeyboardInterrupt:
        print("Training interrupted by user")
    except Exception as e:
        print(f"Training failed: {str(e)}")