import os
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from model_enhanced import UNetGenerator, Discriminator
from dataset import SpeechDataset
from utils import extract_features
from torch.cuda.amp import GradScaler, autocast


def check_gpu_availability():
    available_gpus = []
    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.set_device(i)
            torch.zeros(1).cuda()
            available_gpus.append(i)
            torch.cuda.empty_cache()
        except:
            print(f"GPU {i} is unavailable")
    return available_gpus


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def train(rank, world_size):
    setup(rank, world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # Hyperparameters
    batch_size = 768  # Reduced from 768 for stability
    num_epochs = 100
    lr_G = 3e-5
    lr_D = 1e-4
    l1_lambda = 150

    # Models
    generator = UNetGenerator().to(device)
    discriminator = Discriminator().to(device)

    # DDP Wrapping
    generator = DDP(generator, device_ids=[rank])
    discriminator = DDP(discriminator, device_ids=[rank])

    # Optimizers
    optimizer_G = optim.RAdam(generator.parameters(), lr=lr_G)
    optimizer_D = optim.RAdam(discriminator.parameters(), lr=lr_D)
    scaler = GradScaler()

    # Data
    dataset = SpeechDataset(
        "/home/users0/haquefa/data/cv/links/train/noisy",
        "/home/users0/haquefa/data/cv/links/train/clean"
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=32,  # Reduced from 16
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,  # Reduced from 4
        timeout=120
    )

    # Training Loop
    best_loss = float('inf')
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        for noisy, clean in dataloader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            with autocast():
                # Feature extraction
                noisy_feats = extract_features(noisy, device=device)
                clean_feats = extract_features(clean, device=device)

                # Generate fake features first
                fake = generator(noisy_feats)

                # Ensure dimension matching
                if fake.size() != clean_feats.size():
                    min_T = min(fake.size(3), clean_feats.size(3))
                    fake = fake[:, :, :, :min_T]
                    clean_feats = clean_feats[:, :, :, :min_T]

                # Train Discriminator
                optimizer_D.zero_grad(set_to_none=True)
                real_pred = discriminator(clean_feats)
                fake_pred = discriminator(fake.detach())
                real_loss = F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred))
                fake_loss = F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))
                d_loss = (real_loss + fake_loss) / 2
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_D)

                # Train Generator
                optimizer_G.zero_grad(set_to_none=True)
                fake = generator(noisy_feats)  # Regenerate for generator training
                if fake.size() != clean_feats.size():
                    min_T = min(fake.size(3), clean_feats.size(3))
                    fake = fake[:, :, :, :min_T]
                    clean_feats = clean_feats[:, :, :, :min_T]
                g_loss = F.binary_cross_entropy_with_logits(discriminator(fake), torch.ones_like(fake_pred)) + \
                         F.l1_loss(fake, clean_feats) * l1_lambda
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)
                scaler.update()

        # Validation and saving
        if rank == 0:
            print(f"Epoch {epoch + 1} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
            if g_loss < best_loss:
                best_loss = g_loss
                torch.save(generator.module.state_dict(), "/home/users0/haquefa/thesis/models/gan/best_generator.pth")
                torch.save(discriminator.module.state_dict(),
                           "/home/users0/haquefa/thesis/models/gan/best_discriminator.pth")

    if rank == 0:
        torch.save(generator.module.state_dict(), "/home/users0/haquefa/thesis/models/gan/final_generator.pth")
        torch.save(discriminator.module.state_dict(), "/home/users0/haquefa/thesis/models/gan/final_discriminator.pth")
    cleanup()


if __name__ == "__main__":
    available_gpus = check_gpu_availability()
    world_size = len(available_gpus)
    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size, join=True)