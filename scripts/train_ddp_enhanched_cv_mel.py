import os
import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from model_enhanced import UNetGenerator, Discriminator
from dataset import PrecomputedMelDataset
from utils import extract_features, print_system_time
from torch.cuda.amp import GradScaler, autocast
from sklearn.model_selection import KFold
import torch.nn.functional as F
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt


# Check for available GPUs
def check_gpu_availability():
    gpus = []
    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.set_device(i)
            torch.zeros(1).cuda()
            gpus.append(i)
            torch.cuda.empty_cache()
        except:
            print(f"GPU {i} unavailable")
    return gpus


# DDP Setup
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    torch.cuda.empty_cache()
    dist.destroy_process_group()


# Driver function to run cross-validation
# Run cross-validation
def run_cross_validation(world_size, num_folds=10):
    dataset = PrecomputedMelDataset(
        "/home/users0/haquefa/data/cv/mels/train/noisy",
        "/home/users0/haquefa/data/cv/mels/train/clean", max_length=512
    )
    indices = list(range(len(dataset)))
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)

    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\nStarting Fold {fold_idx + 1}/{num_folds}")
        torch.multiprocessing.spawn(
            train_fold,
            args=(world_size, dataset, train_idx, val_idx, fold_idx, fold_results),
            nprocs=world_size,
            join=True
        )

    # Save all fold results as CSV
    all_fold_train_losses = []
    all_fold_val_losses = []
    for fold_result in fold_results:
        all_fold_train_losses.extend(fold_result["train_losses"])
        all_fold_val_losses.extend(fold_result["val_losses"])

    cv_results_df = pd.DataFrame({
        "Epoch": range(1, len(all_fold_train_losses) + 1),
        "Train Loss": all_fold_train_losses,
        "Validation Loss": all_fold_val_losses
    })
    cv_results_df.to_csv("/home/users0/haquefa/data/cv/cv_results.csv", index=False)

    # Plot average results across folds
    avg_train_loss = np.mean([fold_result["train_losses"] for fold_result in fold_results], axis=0)
    avg_val_loss = np.mean([fold_result["val_losses"] for fold_result in fold_results], axis=0)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(avg_train_loss) + 1), avg_train_loss, label="Average Train Loss", color='blue')
    plt.plot(range(1, len(avg_val_loss) + 1), avg_val_loss, label="Average Validation Loss", color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Average Training & Validation Loss Across {num_folds} Folds')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("/home/users0/haquefa/data/cv/cv_results.png")
    plt.close()

    print("\n✅ Results saved to /home/users0/haquefa/data/cv/cv_results.csv and /home/users0/haquefa/data/cv/cv_results.png")



# Training per fold
def train_fold(rank, world_size, dataset, train_idx, val_idx, fold_idx, fold_results):
    setup(rank, world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')
    # Clear cache before model initialization
    torch.cuda.empty_cache()
    # Hyperparameters
    batch_size = 512
    num_epochs = 10
    lr_G = 3e-5
    lr_D = 1e-4
    l1_lambda = 150

    # Models
    generator = UNetGenerator().to(device)
    discriminator = Discriminator().to(device)

    # DDP
    generator = DDP(generator, device_ids=[rank])
    discriminator = DDP(discriminator, device_ids=[rank])

    # Optimizers
    optimizer_G = optim.RAdam(generator.parameters(), lr=lr_G)
    optimizer_D = optim.RAdam(discriminator.parameters(), lr=lr_D)
    scaler = GradScaler()

    # DataLoaders
    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    train_sampler = DistributedSampler(train_subset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_subset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, sampler=train_sampler,
        num_workers=16, pin_memory=True, persistent_workers=True, timeout=120
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, sampler=val_sampler,
        num_workers=16, pin_memory=True
    )

    best_val_loss = float("inf")
    fold_train_losses = []
    fold_val_losses = []

    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        generator.train()
        discriminator.train()

        epoch_train_loss = 0.0
        for noisy_mel, clean_mel in train_loader:
            # Verify shapes
            assert noisy_mel.shape == clean_mel.shape, \
                f"Shape mismatch: {noisy_mel.shape} vs {clean_mel.shape}"

            # Transfer to GPU
            noisy_mel = noisy_mel.to(device, non_blocking=True)
            clean_mel = clean_mel.to(device, non_blocking=True)

            with autocast():
                # Forward pass
                fake = generator(noisy_mel)

                # Synchronized truncation across all processes
                min_T = torch.tensor([
                    fake.size(3),
                    clean_mel.size(3)
                ], device=device).min()
                dist.all_reduce(min_T, op=dist.ReduceOp.MIN)
                min_T = min_T.item()

                # Apply identical truncation
                fake = fake[:, :, :, :min_T]
                clean_mel = clean_mel[:, :, :, :min_T]  # Apply same truncation!

                # Discriminator training
                optimizer_D.zero_grad(set_to_none=True)
                real_pred = discriminator(clean_mel)
                fake_pred = discriminator(fake.detach())
                d_loss = (F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred)) +
                          F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))) / 2
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_D)

                # Generator training
                optimizer_G.zero_grad(set_to_none=True)
                fake = generator(noisy_mel)
                fake = fake[:, :, :, :min_T]
                g_loss = (F.binary_cross_entropy_with_logits(discriminator(fake), torch.ones_like(fake_pred)) +
                          F.l1_loss(fake, clean_mel) * l1_lambda)
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)
                scaler.update()

            epoch_train_loss += g_loss.item()

        # Track training loss for the fold
        fold_train_losses.append(epoch_train_loss / len(train_loader))

        # Validation (on rank 0 only)
        if rank == 0:
            # Clear cache before validation
            torch.cuda.empty_cache()
            generator.eval()
            val_losses = []
            with torch.no_grad():
                for noisy_mel, clean_mel in val_loader:
                    noisy_mel = noisy_mel.to(device)
                    clean_mel = clean_mel.to(device)

                    fake = generator(noisy_mel)
                    clean_mel = clean_mel[:, :, :, :fake.size(3)]  # Match output length
                    val_loss = F.l1_loss(fake, clean_mel)
                    val_losses.append(val_loss.item())

            avg_val_loss = np.mean(val_losses)
            print(f"Fold {fold_idx+1} | Epoch {epoch+1} | Val Loss: {avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(generator.module.state_dict(),
                           f"/home/users0/haquefa/thesis/models/gan/fold_{fold_idx+1}_best_generator.pth")
                torch.save(discriminator.module.state_dict(),
                           f"/home/users0/haquefa/thesis/models/gan/fold_{fold_idx+1}_best_discriminator.pth")

            # Track validation loss for the fold
            fold_val_losses.append(avg_val_loss)
            # Clear cache after validation
            torch.cuda.empty_cache()

    # Save fold metrics after training
    if rank == 0:
        fold_results.append({
            "fold": fold_idx + 1,
            "train_losses": fold_train_losses,
            "val_losses": fold_val_losses,
        })

        # Save CSV
        fold_df = pd.DataFrame({
            'Epoch': range(1, num_epochs + 1),
            'Train Loss': fold_train_losses,
            'Validation Loss': fold_val_losses
        })
        fold_df.to_csv(f"/home/users0/haquefa/data/cv/cv_results_fold_{fold_idx + 1}.csv", index=False)

        # Plot results and save as PNG
        plt.figure(figsize=(10, 6))
        plt.plot(fold_df['Epoch'], fold_df['Train Loss'], label="Train Loss", color='blue')
        plt.plot(fold_df['Epoch'], fold_df['Validation Loss'], label="Validation Loss", color='red')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Fold {fold_idx + 1} Training & Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"/home/users0/haquefa/data/cv/cv_results_fold_{fold_idx + 1}.png")
        plt.close()

    cleanup()


if __name__ == "__main__":
    print_system_time()
    # Clear cache before anything else
    torch.cuda.empty_cache()
    # Step 1: Check available GPUs
    available_gpus = check_gpu_availability()
    world_size = len(available_gpus)
    if world_size < 1:
        raise RuntimeError("No available GPUs found.")

    # Step 2: Run cross-validation
    run_cross_validation(world_size, num_folds=10)

    print("\nCross-validation complete.")
