import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
#from torch.utils.tensorboard import SummaryWriter

from scripts.dataset import WaveformDataset
from scripts.model_enhanced import UNetGenerator, Discriminator
from scripts.common.utils import print_system_time

# Force usage of GPUs 4 to 8
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7,8"

CONFIG = {
    "noisy_dir": "/home/users0/haquefa/data/LibriSpeech/links/train/noisy",
    "clean_dir": "/home/users0/haquefa/data/LibriSpeech/links/train/clean",
    "sample_rate": 16000,
    "max_length": 16000 * 5,
    "batch_size":32,
    "log_dir": "/home/users0/haquefa/thesis/logs/0505",
    "checkpoint_dir": "/home/users0/haquefa/thesis/models/checkpoints/0505",
    "resume": True
}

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

def extract_features(waveform, device='cuda'):
    waveform = waveform.to(device)
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=80,
        power=1.0
    ).to(device)

    return torch.log(mel_transform(waveform) + 1e-7)


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    print(f"Rank {rank}: Initializing NCCL...")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    print(f"Rank {rank}: NCCL initialized")


def cleanup():
    dist.destroy_process_group()


def train(rank, world_size):
    print(f"[Rank {rank}] Starting training on GPU {rank} with world size {world_size}")
    setup(rank, world_size)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    #writer = SummaryWriter(log_dir=os.path.join(CONFIG['log_dir'], f"rank{rank}")) if rank == 0 else None

    generator = DDP(UNetGenerator().to(device), device_ids=[rank])
    discriminator = DDP(Discriminator().to(device), device_ids=[rank])

    optimizer_G = torch.optim.RAdam(generator.parameters(), lr=3e-5)
    optimizer_D = torch.optim.RAdam(discriminator.parameters(), lr=1e-4)
    scaler = GradScaler()

    start_epoch = 0
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "latest.pt")
    if CONFIG["resume"] and os.path.exists(ckpt_path):
        map_location = {'cuda:0': f'cuda:{rank}'}
        checkpoint = torch.load(ckpt_path, map_location=map_location)
        generator.module.load_state_dict(checkpoint["generator"])
        discriminator.module.load_state_dict(checkpoint["discriminator"])
        optimizer_G.load_state_dict(checkpoint["optimizer_G"])
        optimizer_D.load_state_dict(checkpoint["optimizer_D"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"[Rank {rank}] ✅ Resumed from checkpoint at epoch {start_epoch}")

    print(f"[Rank {rank}] Loading dataset from {CONFIG['noisy_dir']} and {CONFIG['clean_dir']}")
    full_dataset = WaveformDataset(
        noisy_dir=CONFIG["noisy_dir"],
        clean_dir=CONFIG["clean_dir"],
        max_length=CONFIG["max_length"],
        sample_rate=CONFIG["sample_rate"]
    )
    val_len = int(0.1 * len(full_dataset))
    train_len = len(full_dataset) - val_len
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_len, val_len])

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], sampler=train_sampler,
                              num_workers=12, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], sampler=val_sampler,
                            num_workers=12, pin_memory=True, persistent_workers=True)

    best_val_loss = float('inf')

    print(f"[Rank {rank}] Starting training loop")
    for epoch in range(start_epoch, 50):
        print_system_time()
        if rank == 0:
            print(f"[Epoch {epoch}] Starting...")

        train_sampler.set_epoch(epoch)
        generator.train()
        discriminator.train()

        for i, (noisy, clean) in enumerate(train_loader):
            noisy, clean = noisy.to(device), clean.to(device)

            with autocast():
                noisy_feats = extract_features(noisy, device)
                clean_feats = extract_features(clean, device)
                min_len = min(noisy_feats.shape[-1], clean_feats.shape[-1])
                noisy_feats = noisy_feats[..., :min_len]
                clean_feats = clean_feats[..., :min_len]

                # --- Discriminator step ---
                optimizer_D.zero_grad()
                fake = generator(noisy_feats)[..., :min_len]
                real_pred = discriminator(clean_feats)
                fake_pred = discriminator(fake.detach())
                d_loss = (F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred)) +
                          F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))) / 2
                scaler.scale(d_loss).backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
                scaler.step(optimizer_D)

                # --- Generator step ---
                optimizer_G.zero_grad()
                fake = generator(noisy_feats)[..., :min_len]
                pred_fake = discriminator(fake)
                g_loss = F.binary_cross_entropy_with_logits(pred_fake, torch.ones_like(pred_fake)) + \
                         F.l1_loss(fake, clean_feats) * 150
                scaler.scale(g_loss).backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
                scaler.step(optimizer_G)
                scaler.update()

            if i % 10 == 0 and rank == 0:
                print(f"[Rank {rank}] Epoch {epoch} | Batch {i}/{len(train_loader)} | "
                      f"D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
                #writer.add_scalar("Loss/D", d_loss.item(), epoch * len(train_loader) + i)
                #writer.add_scalar("Loss/G", g_loss.item(), epoch * len(train_loader) + i)

        # --- Validation ---
        generator.eval()
        val_loss = 0.0
        with torch.no_grad():
            for j, (noisy, clean) in enumerate(val_loader):
                noisy, clean = noisy.to(device), clean.to(device)
                noisy_feats = extract_features(noisy, device=device)
                clean_feats = extract_features(clean, device=device)

                min_len = min(noisy_feats.shape[-1], clean_feats.shape[-1])
                noisy_feats = noisy_feats[..., :min_len]
                clean_feats = clean_feats[..., :min_len]
                fake = generator(noisy_feats)
                fake = fake[..., :min_len]

                loss = F.l1_loss(fake, clean_feats, reduction='sum').item()
                val_loss += loss

        val_loss /= len(val_dataset)

        if rank == 0:
            print(f"[Rank {rank}] Epoch {epoch} complete | Avg Validation L1 Loss: {val_loss:.6f}")
            torch.save({
                "epoch": epoch,
                "generator": generator.module.state_dict(),
                "discriminator": discriminator.module.state_dict(),
                "optimizer_G": optimizer_G.state_dict(),
                "optimizer_D": optimizer_D.state_dict(),
                "scaler": scaler.state_dict()
            }, ckpt_path)
            print(f"[Rank 0] 💾 Checkpoint saved at epoch {epoch}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(generator.module.state_dict(), f"/home/users0/haquefa/thesis/models/gan/0505/best_generator_epoch_{epoch}.pth")
                torch.save(discriminator.module.state_dict(), f"/home/users0/haquefa/thesis/models/gan/0505/best_discriminator_epoch_{epoch}.pth")
                print(f"[Rank {rank}] ✅ New best model saved.")

    #if writer:
    #    writer.close()
    print(f"[Rank {rank}] Training complete. Cleaning up...")
    cleanup()


if __name__ == "__main__":
    print_system_time()
    #world_size = 5  # GPUs 4 to 8
    available_gpus = check_gpu_availability()
    world_size = len(available_gpus)
    if world_size < 1:
        raise RuntimeError("No available GPUs found.")
    torch.multiprocessing.spawn(train, args=(world_size,), nprocs=world_size, join=True)
