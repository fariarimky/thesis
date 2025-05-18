import os
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from scripts.model_enhanced import UNetGenerator, Discriminator
from scripts.dataset import WaveformDataset
from scripts.common.utils import extract_features
from torch.cuda.amp import GradScaler, autocast

# Configuration
CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/cv/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/train/clean",
    "sample_rate": 16000,
    "max_length": 16000 * 5  # 5 seconds of audio
}


def check_gpu_availability():
    available_gpus = []
    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.set_device(i)
            torch.zeros(1).cuda()
            available_gpus.append(i)
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"GPU {i} is unavailable: {str(e)}")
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

    # Hyperparameters (adjusted for multi-GPU)
    batch_size = 128  # Per GPU batch size
    num_epochs = 20
    lr_G = 3e-5
    lr_D = 1e-4
    l1_lambda = 150
    gradient_accumulation_steps = 4  # Effective batch size = 128 * 4 * world_size

    # Initialize models
    generator = UNetGenerator().to(device)
    discriminator = Discriminator().to(device)

    # Wrap with DDP
    generator = DDP(generator, device_ids=[rank])
    discriminator = DDP(discriminator, device_ids=[rank])

    # Optimizers
    optimizer_G = optim.RAdam(generator.parameters(), lr=lr_G)
    optimizer_D = optim.RAdam(discriminator.parameters(), lr=lr_D)
    scaler = GradScaler()

    # Dataset and DataLoader
    dataset = WaveformDataset(
        CONFIG["noisy_dir"],
        CONFIG["clean_dir"],
        CONFIG["max_length"],
        CONFIG["sample_rate"]
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=8,  # Adjusted based on your system
        pin_memory=True,
        persistent_workers=True,
        drop_last=True  # Ensures equal-sized batches
    )

    # Training loop
    best_loss = float('inf')
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        generator.train()
        discriminator.train()

        for i, (noisy, clean) in enumerate(dataloader):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            with autocast():
                # Feature extraction
                noisy_feats = extract_features(noisy, device=device)
                clean_feats = extract_features(clean, device=device)

                # Generate fake features
                fake = generator(noisy_feats)

                # Match dimensions
                min_T = min(fake.size(3), clean_feats.size(3))
                fake = fake[..., :min_T]
                clean_feats = clean_feats[..., :min_T]

                # Train Discriminator
                optimizer_D.zero_grad(set_to_none=True)
                with autocast():
                    real_pred = discriminator(clean_feats)
                    fake_pred = discriminator(fake.detach())
                    real_loss = F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred))
                    fake_loss = F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))
                    d_loss = (real_loss + fake_loss) / 2

                scaler.scale(d_loss).backward()
                if (i + 1) % gradient_accumulation_steps == 0:
                    scaler.step(optimizer_D)
                    scaler.update()
                    optimizer_D.zero_grad(set_to_none=True)

                # Train Generator
                optimizer_G.zero_grad(set_to_none=True)
                with autocast():
                    fake = generator(noisy_feats)  # Regenerate
                    fake = fake[..., :min_T]  # Re-match dimensions
                    g_loss = F.binary_cross_entropy_with_logits(discriminator(fake), torch.ones_like(fake_pred))
                    g_loss += F.l1_loss(fake, clean_feats) * l1_lambda

                scaler.scale(g_loss).backward()
                if (i + 1) % gradient_accumulation_steps == 0:
                    scaler.step(optimizer_G)
                    scaler.update()
                    optimizer_G.zero_grad(set_to_none=True)

        # Validation and saving on rank 0
        if rank == 0:
            print(f"Epoch {epoch + 1} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
            if g_loss < best_loss:
                best_loss = g_loss
                torch.save(generator.module.state_dict(), "best_generator.pth")
                torch.save(discriminator.module.state_dict(), "best_discriminator.pth")

    if rank == 0:
        torch.save(generator.module.state_dict(), "final_generator.pth")
        torch.save(discriminator.module.state_dict(), "final_discriminator.pth")

    cleanup()


if __name__ == "__main__":
    # Initialize multiprocessing
    available_gpus = check_gpu_availability()
    if not available_gpus:
        raise RuntimeError("No available GPUs found")

    world_size = len(available_gpus)
    print(f"Starting training on {world_size} GPUs: {available_gpus}")

    torch.multiprocessing.set_start_method('spawn')
    torch.multiprocessing.spawn(
        train,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )