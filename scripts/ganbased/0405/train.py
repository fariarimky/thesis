import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
import torchaudio

from dataset import WaveformDataset
from model import UNetGenerator, Discriminator

# Config
CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/cv/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/train/clean",
    "sample_rate": 16000,
    "max_length": 48000,  # 3 seconds
    "batch_size": 32,
    "val_ratio": 0.1,
    "log_dir": "/home/users0/haquefa/thesis/logs/controlled",
    "checkpoint_dir": "/home/users0/haquefa/thesis/models/checkpoints/controlled",
    "best_model_dir": "/home/users0/haquefa/thesis/models/best/controlled",
    "resume": False,
    "patience": 5,
    "gp_weight": 10,  # Gradient penalty weight
    "l1_weight": 100,  # L1 loss weight
    "spec_weight": 50  # Spectral loss weight
}


def setup(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def extract_features(waveform, device='cuda'):
    """Convert waveform to log mel-spectrogram"""
    waveform = waveform.to(device)
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, hop_length=256, n_mels=80
    ).to(device)(waveform)
    return torch.log(mel + 1e-7).unsqueeze(1)  # Add channel dim


def spectral_loss(input, target):
    """Spectral convergence loss"""
    input_mag = torch.sqrt(input ** 2 + 1e-7)
    target_mag = torch.sqrt(target ** 2 + 1e-7)
    return torch.norm(target_mag - input_mag, p='fro') / torch.norm(target_mag, p='fro')


def compute_gradient_penalty(discriminator, real_samples, fake_samples, device):
    """Calculates the gradient penalty for WGAN-GP"""
    # Random weight term for interpolation
    alpha = torch.rand(real_samples.size(0), 1, 1, 1, device=device)
    # Get random interpolation between real and fake samples
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)

    d_interpolates = discriminator(interpolates)

    # Get gradient w.r.t. interpolates
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


def validate(model, val_loader, device):
    """Calculate validation loss"""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for noisy, clean in val_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            noisy_feats = extract_features(noisy, device)
            clean_feats = extract_features(clean, device)

            enhanced = model(noisy_feats)
            loss = F.l1_loss(enhanced, clean_feats)
            total_loss += loss.item() * noisy.size(0)

    return total_loss / len(val_loader.dataset)


def train(rank, world_size):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Models
    generator = DDP(UNetGenerator().to(device), device_ids=[rank])
    discriminator = DDP(Discriminator().to(device), device_ids=[rank])

    # Optimizers
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))
    scaler = GradScaler()

    # Dataset
    full_dataset = WaveformDataset(
        CONFIG["noisy_dir"], CONFIG["clean_dir"],
        CONFIG["max_length"], CONFIG["sample_rate"]
    )

    # Split dataset
    val_size = int(CONFIG["val_ratio"] * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                              sampler=train_sampler, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"],
                            sampler=val_sampler, num_workers=2)

    # Training state
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    for epoch in range(100):
        if epochs_without_improvement >= CONFIG["patience"]:
            if rank == 0:
                print(f"Early stopping at epoch {epoch}")
            break

        train_sampler.set_epoch(epoch)
        generator.train()
        discriminator.train()

        for i, (noisy, clean) in enumerate(train_loader):
            noisy = noisy.to(device)
            clean = clean.to(device)

            with autocast():
                # Feature extraction
                noisy_feats = extract_features(noisy, device)
                clean_feats = extract_features(clean, device)

                # Train Discriminator
                opt_d.zero_grad()
                with torch.no_grad():
                    fake = generator(noisy_feats)

                real_pred = discriminator(clean_feats)
                fake_pred = discriminator(fake.detach())

                # WGAN-GP losses
                d_loss_real = -real_pred.mean()
                d_loss_fake = fake_pred.mean()
                gradient_penalty = compute_gradient_penalty(
                    discriminator, clean_feats.data, fake.data, device
                )
                d_loss = d_loss_real + d_loss_fake + CONFIG["gp_weight"] * gradient_penalty

                scaler.scale(d_loss).backward()
                scaler.step(opt_d)

                # Train Generator (every 5 steps)
                if i % 5 == 0:
                    opt_g.zero_grad()
                    fake = generator(noisy_feats)
                    pred_fake = discriminator(fake)

                    # Multi-component loss
                    adv_loss = -pred_fake.mean()  # WGAN loss
                    l1_loss = F.l1_loss(fake, clean_feats)
                    spec_loss_value = spectral_loss(fake, clean_feats)

                    g_loss = (adv_loss +
                              CONFIG["l1_weight"] * l1_loss +
                              CONFIG["spec_weight"] * spec_loss_value)

                    scaler.scale(g_loss).backward()
                    scaler.step(opt_g)
                    scaler.update()

        # Validation
        if rank == 0:
            val_loss = validate(generator, val_loader, device)
            print(f"Epoch {epoch} | Val Loss: {val_loss:.6f} | "
                  f"Best: {best_val_loss:.6f} | "
                  f"Patience: {epochs_without_improvement}/{CONFIG['patience']}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0

                torch.save(
                    generator.module.state_dict(),
                    os.path.join(CONFIG["best_model_dir"], "best_generator.pth")
                )
                print(f"Saved new best model with val loss: {val_loss:.6f}")
            else:
                epochs_without_improvement += 1

            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'generator': generator.module.state_dict(),
                'discriminator': discriminator.module.state_dict(),
                'opt_g': opt_g.state_dict(),
                'opt_d': opt_d.state_dict(),
                'val_loss': val_loss,
                'best_val_loss': best_val_loss
            }, os.path.join(CONFIG["checkpoint_dir"], f"checkpoint_{epoch}.pt"))

    cleanup()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    world_size = torch.cuda.device_count()

    # Create directories
    os.makedirs(CONFIG["best_model_dir"], exist_ok=True)
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)

    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size)