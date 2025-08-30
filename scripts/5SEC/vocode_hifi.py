import os
from argparse import Namespace

import torch
import torchaudio
import json
import sys
sys.path.append("/mount/studenten5/projects/haquefa/faria/strauss/thesis/hifi_gan")

from models import Generator
from glob import glob
from tqdm import tqdm

# ======== PATHS ========
checkpoint_path = "/mount/studenten5/projects/haquefa/faria/strauss/thesis/hifi_gan/g_02500000"
config_path = "/mount/studenten5/projects/haquefa/faria/strauss/thesis/hifi_gan/config.json"
input_dir = "/home/users0/haquefa/data/cv/split/test/enhanced_mel"
output_dir = "/home/users0/haquefa/data/cv/split/test/enhanced_wav_hifi"
sample_rate = 16000  # make sure this matches your training

os.makedirs(output_dir, exist_ok=True)

# ======== LOAD CONFIG & MODEL ========
with open(config_path) as f:
    config_dict = json.load(f)
config = Namespace(**config_dict)

model = Generator(config)
checkpoint = torch.load(checkpoint_path, map_location="cpu")
model.load_state_dict(checkpoint['generator'])
model.eval().remove_weight_norm()

print("HiFi-GAN model loaded.")

# ======== MEL-TO-WAV LOOP ========
mel_files = sorted(glob(os.path.join(input_dir, "*.pt")))
mel_files = mel_files[:10]
for mel_path in tqdm(mel_files, desc="Vocoding"):
    mel = torch.load(mel_path)  # shape: [80, T] or [1, 80, T]

    # Fix shape
    if mel.ndim == 2:
        mel = mel.unsqueeze(0)

    # (Optional) If your mels are log-scaled, uncomment this line:
    # mel = torch.exp(mel) - 1e-7

    with torch.no_grad():
        wav = model(mel).squeeze().cpu()

    # Normalize to [-1, 1] just in case
    wav = wav / torch.max(torch.abs(wav))

    # Save to .wav
    basename = os.path.basename(mel_path).replace(".pt", ".wav")
    out_path = os.path.join(output_dir, basename)
    torchaudio.save(out_path, wav.unsqueeze(0), sample_rate)

print(f"Done. Saved {len(mel_files)} WAV files to:\n{output_dir}")
