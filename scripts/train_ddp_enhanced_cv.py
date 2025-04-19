import os
import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from model_enhanced import UNetGenerator, Discriminator
from dataset import SpeechDataset
from utils import extract_features
from torch.cuda.amp import GradScaler, autocast
from sklearn.model_selection import KFold
import torch.nn.functional as F
import pandas as pd
import numpy as np
from datetime import datetime

# Check for GPUs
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
    dist.destroy_process_group()

# Driver function
def run_cross_validation(world_size, num_folds=10):
    dataset = SpeechDataset(
        "/home/users0/haquefa/data/cv/links/train/noisy",
        "/home/users0/haquefa/data/cv/links/train/clean"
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

    # Save results
    df = pd.DataFrame(fold_results)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = f"/home/users0/haquefa/thesis/results/cv_metrics_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Results saved to {csv_path}")
def train_fold(rank, world_size, dataset, train_idx, val_idx, fold_idx, fold_results):
    setup(rank, world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # Hyperparameters
    batch_size = 768
    num_epochs = 100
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
        num_workers=32, pin_memory=True, persistent_workers=True, timeout=120
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, sampler=val_sampler,
        num_workers=16, pin_memory=True
    )

    best_val_loss = float("inf")
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        generator.train()
        discriminator.train()

        for noisy, clean in train_loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            with autocast():
                noisy_feats = extract_features(noisy, device=device)
                clean_feats = extract_features(clean, device=device)

                fake = generator(noisy_feats)
                min_T = min(fake.size(3), clean_feats.size(3))
                fake = fake[:, :, :, :min_T]
                clean_feats = clean_feats[:, :, :, :min_T]

                # Discriminator training
                optimizer_D.zero_grad(set_to_none=True)
                real_pred = discriminator(clean_feats)
                fake_pred = discriminator(fake.detach())
                d_loss = (F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred)) +
                          F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))) / 2
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_D)

                # Generator training
                optimizer_G.zero_grad(set_to_none=True)
                fake = generator(noisy_feats)
                fake = fake[:, :, :, :min_T]
                g_loss = (F.binary_cross_entropy_with_logits(discriminator(fake), torch.ones_like(fake_pred)) +
                          F.l1_loss(fake, clean_feats) * l1_lambda)
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)
                scaler.update()

        # Validation (on rank 0 only)
        if rank == 0:
            generator.eval()
            val_losses = []
            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy = noisy.to(device)
                    clean = clean.to(device)

                    noisy_feats = extract_features(noisy, device=device)
                    clean_feats = extract_features(clean, device=device)
                    fake = generator(noisy_feats)
                    min_T = min(fake.size(3), clean_feats.size(3))
                    fake = fake[:, :, :, :min_T]
                    clean_feats = clean_feats[:, :, :, :min_T]
                    val_loss = F.l1_loss(fake, clean_feats)
                    val_losses.append(val_loss.item())

            avg_val_loss = np.mean(val_losses)
            print(f"Fold {fold_idx+1} | Epoch {epoch+1} | Val Loss: {avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(generator.module.state_dict(),
                           f"/home/users0/haquefa/thesis/models/gan/fold_{fold_idx+1}_best_generator.pth")
                torch.save(discriminator.module.state_dict(),
                           f"/home/users0/haquefa/thesis/models/gan/fold_{fold_idx+1}_best_discriminator.pth")

    if rank == 0:
        fold_results.append({
            "fold": fold_idx + 1,
            "best_val_loss": best_val_loss
        })
        torch.save(generator.module.state_dict(),
                   f"/home/users0/haquefa/thesis/models/gan/fold_{fold_idx+1}_final_generator.pth")
        torch.save(discriminator.module.state_dict(),
                   f"/home/users0/haquefa/thesis/models/gan/fold_{fold_idx+1}_final_discriminator.pth")

    cleanup()
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # Step 1: Check available GPUs
    available_gpus = check_gpu_availability()
    world_size = len(available_gpus)
    if world_size < 1:
        raise RuntimeError("No available GPUs found.")

    # Step 2: Load dataset and create folds
    full_dataset = SpeechDataset(
        "/home/users0/haquefa/data/cv/links/train/noisy",
        "/home/users0/haquefa/data/cv/links/train/clean"
    )

    k_folds = 10
    indices = np.arange(len(full_dataset))
    np.random.shuffle(indices)
    fold_size = len(indices) // k_folds
    folds = [(indices[i * fold_size:(i + 1) * fold_size],
              np.concatenate((indices[:i * fold_size], indices[(i + 1) * fold_size:])))
             for i in range(k_folds)]

    # Step 3: Train each fold (in serial, each using DDP across available GPUs)
    fold_results = []
    for fold_idx, (val_idx, train_idx) in enumerate(folds):
        print(f"\n=== Starting Fold {fold_idx + 1}/{k_folds} ===\n")
        torch.multiprocessing.spawn(
            train_fold,
            args=(world_size, full_dataset, train_idx, val_idx, fold_idx, fold_results),
            nprocs=world_size,
            join=True
        )

    # Step 4: Save and plot results (main process)
    df = pd.DataFrame(fold_results)
    df.to_csv("/home/users0/haquefa/thesis/models/gan/cv_results.csv", index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(df["fold"], df["best_val_loss"], marker='o', label="Best Val Loss")
    plt.xlabel("Fold")
    plt.ylabel("Loss")
    plt.title("10-Fold Cross-Validation - Best Validation Loss per Fold")
    plt.grid(True)
    plt.savefig("/home/users0/haquefa/thesis/models/gan/cv_results.png")
    plt.show()

    print("\nCross-validation complete.")
    print(df)
    print(f"Average Best Val Loss: {df['best_val_loss'].mean():.4f}")
