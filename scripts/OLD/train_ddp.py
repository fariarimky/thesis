# Changes:
# - batch_size = 256
# - num_epochs = 100
# - Added: pin_memory=True, persistent_workers=True

import os
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from model import UNetGenerator, Discriminator
from scripts.dataset import SpeechDataset
from scripts.common.utils import extract_features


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

    # Dataset and Dataloader with DistributedSampler
    dataset = SpeechDataset("/home/users0/haquefa/data/cv/train/noisy",
                            "/home/users0/haquefa/data/cv/train/clean")
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=256,
        sampler=sampler,
        num_workers=32,
        pin_memory=True,
        persistent_workers=True
    )

    generator = UNetGenerator().to(device)
    discriminator = Discriminator().to(device)

    generator = DDP(generator, device_ids=[rank])
    discriminator = DDP(discriminator, device_ids=[rank])

    criterion = nn.MSELoss()
    optimizer_G = optim.Adam(generator.parameters(), lr=2e-4)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=2e-4)

    num_epochs = 100
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        for noisy_audio, clean_audio in dataloader:
            noisy_audio = noisy_audio.to(device, non_blocking=True)
            clean_audio = clean_audio.to(device, non_blocking=True)

            # In train_ddp.py, modify the feature handling before passing to the discriminator:
            noisy_features = extract_features(noisy_audio, device=device)
            clean_features = extract_features(clean_audio, device=device)

            # Print shape for debugging
            # print(f"Noisy features shape before discriminator: {noisy_features.shape}")
            # print(f"Clean features shape before discriminator: {clean_features.shape}")

            # Ensure correct shape for discriminator (B, C, H, W)
            if noisy_features.dim() > 4:
                noisy_features = noisy_features.squeeze(1)  # Remove the extra channel dimension
            if clean_features.dim() > 4:
                clean_features = clean_features.squeeze(1)

            # print(f"Noisy features shape after adjustment: {noisy_features.shape}")
            # print(f"Clean features shape after adjustment: {clean_features.shape}")

            # Train Discriminator
            optimizer_D.zero_grad()
            fake_audio = generator(noisy_features)
            real_loss = criterion(discriminator(clean_features),
                                  torch.ones_like(discriminator(clean_features)))
            fake_loss = criterion(discriminator(fake_audio.detach()),
                                  torch.zeros_like(discriminator(fake_audio)))
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # Train Generator
            optimizer_G.zero_grad()
            g_loss = criterion(discriminator(fake_audio),
                               torch.ones_like(discriminator(fake_audio)))
            g_loss.backward()
            optimizer_G.step()

        if rank == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

    if rank == 0:
        torch.save(generator.module.state_dict(), "/home/users0/haquefa/thesis/models/gan/generator_ddp.pth")
        torch.save(discriminator.module.state_dict(), "/home/users0/haquefa/thesis/models/gan/discriminator_ddp.pth")

    cleanup()


def main():
    world_size = 2  # Number of GPUs you want to use
    # The `torchrun` command will set the rank and world_size automatically, but we still need to provide these here.
    # The rank is the GPU index for each process
    from torch.multiprocessing import spawn
    spawn(train, args=(world_size,), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
