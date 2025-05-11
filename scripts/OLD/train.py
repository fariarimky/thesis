import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from scripts.dataset import SpeechDataset
from model import UNetGenerator, Discriminator
from scripts.common.utils import extract_features

# Hyperparameters
EPOCHS = 50
BATCH_SIZE = 8
LEARNING_RATE = 0.0002

# Check if CUDA is available and set device accordingly
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load Dataset
train_dataset = SpeechDataset("/home/users0/haquefa/data/cv/train/noisy", "/home/users0/haquefa/data/cv/train/clean")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Initialize Models
generator = UNetGenerator().to(device)  # Move the model to GPU
discriminator = Discriminator().to(device)

# Use DataParallel for multi-GPU usage
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    generator = nn.DataParallel(generator)
    discriminator = nn.DataParallel(discriminator)

# Loss & Optimizer
criterion = nn.MSELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=LEARNING_RATE)
optimizer_D = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE)

# Training Loop
for epoch in range(EPOCHS):
    for noisy_audio, clean_audio in train_loader:
        # Move data to GPU
        noisy_audio = noisy_audio.to(device)
        clean_audio = clean_audio.to(device)

        # Extract features from noisy and clean audio
        noisy_features = extract_features(noisy_audio, device=device)
        clean_features = extract_features(clean_audio, device=device)

        # Train Discriminator
        optimizer_D.zero_grad()
        fake_audio = generator(noisy_features)
        real_loss = criterion(discriminator(clean_features), torch.ones_like(discriminator(clean_features)).to(device))
        fake_loss = criterion(discriminator(fake_audio.detach()), torch.zeros_like(discriminator(fake_audio)).to(device))
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        # Train Generator
        optimizer_G.zero_grad()
        g_loss = criterion(discriminator(fake_audio), torch.ones_like(discriminator(fake_audio)).to(device))
        g_loss.backward()
        optimizer_G.step()

    print(f"Epoch {epoch + 1}/{EPOCHS} - D Loss: {d_loss.item():.4f} - G Loss: {g_loss.item():.4f}")

# Save Models
torch.save(generator.module.state_dict() if isinstance(generator, nn.DataParallel) else generator.state_dict(),
           "models/gan/generator.pth")
torch.save(discriminator.module.state_dict() if isinstance(discriminator, nn.DataParallel) else discriminator.state_dict(),
           "models/gan/discriminator.pth")
print("Models saved successfully.")