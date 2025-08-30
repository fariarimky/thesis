#!/usr/bin/env python3
import os
import logging
import random

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, DistributedSampler
from dataset import CombinedMelDataset, create_splits
from model import Generator, Discriminator
from tqdm import tqdm
import sys
sys.stdout.reconfigure(line_buffering=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
# ======== CONFIG ========
COMBINED_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/train/mel_pairs"
BATCH_SIZE = 512
FIXED_LENGTH = 176
EPOCHS = 100
PATIENCE = 10
BASE_LR_G = 1e-4
BASE_LR_D = 4e-4
SAVE_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/checkpoints"
LAMBDA_L1 = 10  # Weight for L1 loss
LAMBDA_ADV = 5  # Weight for adversarial loss
R1_GAMMA = 10.0  # Coefficient for R1 gradient penalty
DEBUG = True
os.makedirs(f"{SAVE_DIR}", exist_ok=True)
# Initialize logging
logging.basicConfig(
                filename=os.path.join(SAVE_DIR, "training.log"),
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )

def debug_print(*args):
    if DEBUG:
        logging.info(*args)

# ======== INITIALIZATION ========
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    debug_print(f"[Rank {rank}] Initializing process group")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    debug_print(f"Cleaning up process group")
    dist.destroy_process_group()


# ======== TRAINING WORKER ========
class Trainer:
    def __init__(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")

        # Initialize dataset and splits
        debug_print(f"[Rank {self.rank}] Initialize dataset and splits")
        full_dataset = CombinedMelDataset(COMBINED_DIR)
        total_size = len(full_dataset)

        # Dataset splitting
        indices = list(range(total_size))
        random.shuffle(indices)
        val_split = int(0.1 * total_size)
        self.train_indices = indices[val_split:]
        self.val_indices = indices[:val_split]

        train_dataset = Subset(full_dataset, self.train_indices)
        val_dataset = Subset(full_dataset, self.val_indices)

        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

        # Data loaders
        debug_print(f"[Rank {self.rank}] create DataLoaders")
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            num_workers=16,  # reduce from 8 to 2 for stability
            pin_memory=True,
            persistent_workers=True
        )
        debug_print(f"[Rank {self.rank}] train_loader created")
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            sampler=val_sampler,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True
        )
        debug_print(f"[Rank {self.rank}] val_loader created")

        # Models
        self.G = Generator().to(self.device)
        self.D = Discriminator().to(self.device)
        self.G = DDP(self.G, device_ids=[rank])
        self.D = DDP(self.D, device_ids=[rank])
        debug_print(f"[Rank {self.rank}] Models created")

        # Optimization
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=BASE_LR_G, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=BASE_LR_D, betas=(0.5, 0.999))
        self.criterion_L1 = nn.L1Loss()
        self.criterion_adv = nn.BCEWithLogitsLoss()
        debug_print(f"[Rank {self.rank}] Optimization done")

        self.start_epoch = 1
        self.best_loss = float('inf')
        self.no_improve = 0

        if rank == 0:
            os.makedirs(SAVE_DIR, exist_ok=True)
            logging.basicConfig(
                filename=os.path.join(SAVE_DIR, "training.log"),
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
            self._log_dataset_stats(full_dataset)
            self._maybe_resume()

    def _maybe_resume(self):
        latest_ckpt = sorted(
            [f for f in os.listdir(SAVE_DIR) if f.startswith("denoiser_epoch")],
            key=lambda x: int(x.split("epoch")[1].split(".")[0]),
            reverse=True
        )
        if latest_ckpt:
            path = os.path.join(SAVE_DIR, latest_ckpt[0])
            checkpoint = torch.load(path, map_location=self.device)
            self.G.module.load_state_dict(checkpoint['G'])
            self.D.module.load_state_dict(checkpoint['D'])
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_loss = checkpoint.get('val_loss', float('inf'))
            print(f"[Rank {self.rank}] Resumed from {latest_ckpt[0]}")

    def _log_dataset_stats(self, dataset):
        logging.info(f"=== Dataset Summary ===")
        logging.info(f"Total files: {len(dataset.files)}")
        logging.info(f"Train files: {len(self.train_indices)}")
        logging.info(f"Val files: {len(self.val_indices)}")

        sample_noisy, sample_clean = dataset[0]
        logging.info(f"\nSample shape: {sample_noisy.shape}")
        logging.info(f"Noisy range: [{sample_noisy.min():.2f}, {sample_noisy.max():.2f}]")
        logging.info(f"Clean range: [{sample_clean.min():.2f}, {sample_clean.max():.2f}]")

    def _save_checkpoint(self, epoch, val_loss):
        if self.rank == 0:
            state = {
                'epoch': epoch,
                'G': self.G.module.state_dict(),
                'D': self.D.module.state_dict(),
                'val_loss': val_loss,
            }
            torch.save(state, os.path.join(SAVE_DIR, f"denoiser_epoch{epoch}.pt"))
            logging.info(f"Saved checkpoint for epoch {epoch}")

    def _train_step(self, noisy, clean, epoch):

        noise_level = 0.1 * max(0, 1 - epoch / 10)  # Linearly decay from 0.1 to 0
        apply_instance_noise = noise_level > 0
        warmup = epoch <= 0
        # Discriminator step
        self.opt_D.zero_grad()
        fake = self.G(noisy)
        real_input = clean.detach().requires_grad_(not warmup)
        fake_input = fake.detach()

        # === Instance Noise (optional stabilization) ===
        if apply_instance_noise:
            real_input = real_input + noise_level * torch.randn_like(real_input)
            fake_input = fake_input + noise_level * torch.randn_like(fake_input)

        pred_real = self.D(real_input)
        pred_fake = self.D(fake_input)

        if warmup:
            loss_D = torch.tensor(0.0, device=self.device)
        else:
            adv_loss = 0.5 * (
                    self.criterion_adv(pred_real, torch.ones_like(pred_real)) +
                    self.criterion_adv(pred_fake, torch.zeros_like(pred_fake))
            )

            # === R1 Gradient Penalty ===
            grad_real = torch.autograd.grad(
                outputs=pred_real.sum(), inputs=real_input,
                create_graph=True, retain_graph=True, only_inputs=True
            )[0]
            r1_penalty = grad_real.pow(2).view(grad_real.size(0), -1).sum(1).mean()
            r1_loss = (R1_GAMMA / 2) * r1_penalty

            loss_D = adv_loss + r1_loss
            loss_D.backward()
            self.opt_D.step()

        # Generator step
        self.opt_G.zero_grad()
        fake = self.G(noisy)
        pred = self.D(fake)

        loss_G_adv = self.criterion_adv(pred, torch.ones_like(pred))
        loss_G_L1 = self.criterion_L1(fake, clean) * LAMBDA_L1
        loss_G = loss_G_adv * LAMBDA_ADV + loss_G_L1
        loss_G.backward()
        self.opt_G.step()

        return loss_D.item(), loss_G.item(), loss_G_L1.item(), loss_G_adv.item()

    def _validate(self):
        self.G.eval()
        total_loss = 0.0
        with torch.no_grad():
            for noisy, clean in self.val_loader:
                noisy = noisy.to(self.device)
                clean = clean.to(self.device)

                # Denormalize for accurate L1 calculation
                fake = self.G(noisy) * 105.0 - 80.0
                clean = clean * 105.0 - 80.0

                total_loss += self.criterion_L1(fake, clean).item() * noisy.size(0)
        return total_loss / len(self.val_loader.dataset)

    def train(self):
        for epoch in range(self.start_epoch, EPOCHS + 1):
            self.train_loader.sampler.set_epoch(epoch)
            self.G.train()
            self.D.train()

            total_D, total_G, total_L1, total_G_adv = 0.0, 0.0, 0.0, 0.0

            progress = tqdm(self.train_loader, desc=f"[Rank {self.rank}] Epoch {epoch}", disable=(self.rank != 0))
            for noisy, clean in progress:
                noisy = noisy.to(self.device, non_blocking=True)
                clean = clean.to(self.device, non_blocking=True)
                loss_D, loss_G, loss_L1, loss_G_adv = self._train_step(noisy, clean, epoch)
                total_D += loss_D
                total_G += loss_G
                total_L1 += loss_L1
                total_G_adv += loss_G_adv

                progress.set_postfix({
                    "D": f"{loss_D:.4f}",
                    "G": f"{loss_G:.4f}",
                    "L1": f"{loss_L1:.4f}",
                    "Gadv": f"{loss_G_adv:.4f}"
                })

            # Validation and checkpointing
            val_loss = self._validate()
            if self.rank == 0:
                avg_D = total_D / len(self.train_loader)
                avg_G = total_G / len(self.train_loader)
                avg_L1 = total_L1 / len(self.train_loader)
                avg_G_adv = total_G_adv / len(self.train_loader)

                logging.info(
                    f"\nEpoch {epoch} Summary:\n"
                    f"  Train Loss D: {avg_D:.4f}\n"
                    f"  Train Loss G: {avg_G:.4f}\n"
                    f"  Train L1: {avg_L1:.4f}\n"
                    f"  Train G_adv: {avg_G_adv:.4f}\n"
                    f"  Val Loss: {val_loss:.4f}"
                )

                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.no_improve = 0
                    self._save_checkpoint(epoch, val_loss)
                else:
                    self.no_improve += 1
                    if self.no_improve >= PATIENCE:
                        logging.info("Early stopping triggered")
                        return


def main(rank, world_size):
    setup(rank, world_size)
    trainer = Trainer(rank, world_size)
    try:
        trainer.train()
    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
    finally:
        cleanup()


if __name__ == "__main__":
    logging.info(f"Start")
    #world_size = torch.cuda.device_count()
    #mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)
    main(rank=0, world_size=1)