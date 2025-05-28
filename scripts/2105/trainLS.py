#!/usr/bin/env python3
import datetime
import os
import logging
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, DistributedSampler
from dataset import CombinedMelDataset, create_splits
from model import Generator, Discriminator

# ========== ENVIRONMENT FIXES ==========
# Reduce GPU fragmentation and prevent silent OOM
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"

# Optional: further restrict initial allocation size
# os.environ["TORCH_CUDA_ALLOC_RETRY"] = "0"

# For NCCL stability in NFS or slow interconnect environments
os.environ["NCCL_IB_DISABLE"] = "1"                      # Disable InfiniBand
os.environ["NCCL_P2P_DISABLE"] = "1"                     # Disable point-to-point
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"           # Enable async error handling
os.environ["NCCL_DEBUG"] = "INFO"

# Optional: Increase NCCL timeout (seconds)
os.environ["NCCL_TIMEOUT"] = "1200"  # 20 minutes

# Avoid running NCCL watchdog on slow disks
os.environ["NCCL_NET_GDR_LEVEL"] = "0"
os.environ["NCCL_IB_HCA"] = "mlx5"  # For Mellanox devices
os.environ["NCCL_SOCKET_NTHREADS"] = "4"
os.environ["NCCL_NSOCKS_PERTHREAD"] = "4"
os.environ["NCCL_BUFFSIZE"] = "524288"     # Larger buffer size
# Enable cudnn autotuner for optimized kernels
torch.backends.cudnn.benchmark = True

# Enable TF32 for better performance if model supports it
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ======== CONFIG ========
COMBINED_DIR = "/home/users0/haquefa/data/LibriSpeech/mel/combined"
BATCH_SIZE = 32
FIXED_LENGTH = 188  # 3s chunks: (16000 * 3) / 256 = 187.5 → 188 frames
EPOCHS = 100
PATIENCE = 10
BASE_LR = 2e-4
SAVE_DIR = "/home/users0/haquefa/data/LibriSpeech/checkpoints"
LAMBDA_L1 = 100  # Weight for L1 loss
LAMBDA_ADV = 1  # Weight for adversarial loss
DEBUG = True


def debug_print(*args):
    if DEBUG:
        print(*args)
# ======== INITIALIZATION ========
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    debug_print(f"[Rank {rank}] Initializing process group")
    # Add these timeout settings
    os.environ["NCCL_BLOCKING_WAIT"] = "1"
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

    # Initialize with timeout
    torch.distributed.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60)
    )
    torch.cuda.set_device(rank)

def cleanup():
    if dist.is_initialized():
        try:
            debug_print(f"Cleaning up process group")
            torch.cuda.empty_cache()
            dist.destroy_process_group()
        except Exception as e:
            print(f"Cleanup failed: {e}")


# ======== TRAINING WORKER ========
class Trainer:
    def __init__(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")

        # Initialize dataset and splits
        debug_print(f"[Rank {self.rank}] Initialize dataset and splits")
        full_dataset = CombinedMelDataset(COMBINED_DIR)
        train_files, val_files, _ = create_splits(COMBINED_DIR)

        # Create index-based subsets
        debug_print(f"[Rank {self.rank}] Create index-based subsets")
        self.train_indices = [
            idx for idx, (fname, _) in enumerate(full_dataset.index_map)
            if fname in train_files
        ]
        self.val_indices = [
            idx for idx, (fname, _) in enumerate(full_dataset.index_map)
            if fname in val_files
        ]

        # Data loaders
        debug_print(f"[Rank {self.rank}] create DataLoaders")
        self.train_loader = DataLoader(
            Subset(full_dataset, self.train_indices),
            batch_size=BATCH_SIZE,
            sampler=DistributedSampler(Subset(full_dataset, self.train_indices)),
            num_workers=2,
            pin_memory=True,
            persistent_workers=True
        )
        debug_print(f"[Rank {self.rank}] train_loader created")
        self.val_loader = DataLoader(
            Subset(full_dataset, self.val_indices),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        debug_print(f"[Rank {self.rank}] val_loader created")

        # Models
        self.G = Generator().to(self.device)
        self.D = Discriminator().to(self.device)
        self.G = DDP(self.G, device_ids=[rank])
        self.D = DDP(self.D, device_ids=[rank])
        debug_print(f"[Rank {self.rank}] Models created")

        # Optimization
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=BASE_LR, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=BASE_LR, betas=(0.5, 0.999))
        self.criterion_L1 = nn.L1Loss()
        self.criterion_adv = nn.BCEWithLogitsLoss()
        debug_print(f"[Rank {self.rank}] Optimization done")

        # Logging
        if rank == 0:
            os.makedirs(SAVE_DIR, exist_ok=True)
            logging.basicConfig(
                filename=os.path.join(SAVE_DIR, "training.log"),
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
            self._log_dataset_stats(full_dataset)

    def _log_dataset_stats(self, dataset):
        logging.info(f"=== Dataset Summary ===")
        logging.info(f"Total files: {len(dataset.file_chunks)}")
        logging.info(f"Total chunks: {len(dataset)}")
        logging.info(f"Train chunks: {len(self.train_indices)}")
        logging.info(f"Val chunks: {len(self.val_indices)}")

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

    def _train_step(self, noisy, clean):
        # Discriminator step
        debug_print(f"[Rank {self.rank}] Discriminator step")
        self.opt_D.zero_grad()
        with torch.enable_grad():
            fake = self.G(noisy)
            pred_real = self.D(clean)
            pred_fake = self.D(fake.detach())

            loss_real = self.criterion_adv(pred_real, torch.ones_like(pred_real))
            loss_fake = self.criterion_adv(pred_fake, torch.zeros_like(pred_fake))
            loss_D = (loss_real + loss_fake) * 0.5
            loss_D.backward()
        self.opt_D.step()

        # Generator step
        debug_print(f"[Rank {self.rank}] Generator step")
        self.opt_G.zero_grad()
        with torch.enable_grad():
            fake = self.G(noisy)
            pred = self.D(fake)

            loss_G_adv = self.criterion_adv(pred, torch.ones_like(pred))
            loss_G_L1 = self.criterion_L1(fake, clean) * LAMBDA_L1
            loss_G = loss_G_adv * LAMBDA_ADV + loss_G_L1
            loss_G.backward()
        self.opt_G.step()

        return loss_D.item(), loss_G.item(), loss_G_L1.item()

    def _validate(self):
        debug_print(f"[Rank {self.rank}] _validate")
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
        best_loss = float('inf')
        no_improve = 0

        for epoch in range(1, EPOCHS + 1):
            debug_print(f"[Rank {self.rank}] Starting epoch {epoch}")
            self.train_loader.sampler.set_epoch(epoch)
            self.G.train()
            self.D.train()

            total_D, total_G, total_L1 = 0.0, 0.0, 0.0

            for batch_idx, (noisy, clean) in enumerate(self.train_loader):
                debug_print(f"[Rank {self.rank}] Processing batch {batch_idx}")
                noisy = noisy.to(self.device, non_blocking=True)
                clean = clean.to(self.device, non_blocking=True)

                loss_D, loss_G, loss_L1 = self._train_step(noisy, clean)
                total_D += loss_D
                total_G += loss_G
                total_L1 += loss_L1

                if batch_idx % 50 == 0 and self.rank == 0:
                    logging.info(
                        f"Epoch {epoch:03d} | Batch {batch_idx:04d} | "
                        f"Loss D: {loss_D:.4f} | Loss G: {loss_G:.4f} | L1: {loss_L1:.4f}"
                    )

            # Validation and checkpointing
            val_loss = self._validate()
            if self.rank == 0:
                avg_D = total_D / len(self.train_loader)
                avg_G = total_G / len(self.train_loader)
                avg_L1 = total_L1 / len(self.train_loader)

                logging.info(
                    f"\nEpoch {epoch} Summary:\n"
                    f"  Train Loss D: {avg_D:.4f}\n"
                    f"  Train Loss G: {avg_G:.4f}\n"
                    f"  Train L1: {avg_L1:.4f}\n"
                    f"  Val Loss: {val_loss:.4f}"
                )

                if val_loss < best_loss:
                    best_loss = val_loss
                    no_improve = 0
                    self._save_checkpoint(epoch, val_loss)
                else:
                    no_improve += 1
                    if no_improve >= PATIENCE:
                        logging.info("Early stopping triggered")
                        return
            cleanup()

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
    world_size = torch.cuda.device_count()
    mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)
    # ========== OPTIONAL DEBUGGING ==========
    # Log memory
    debug_print(torch.cuda.memory_summary())