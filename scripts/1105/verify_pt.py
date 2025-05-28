import os
import torch
import torchaudio
from pathlib import Path
import matplotlib.pyplot as plt
#from hifi_gan.models import Generator as HiFiGenerator
import json

# ==== CONFIG ====
#PT_PATH = Path("/home/users0/haquefa/data/LibriSpeech/test/mel/combined/135216.pt")
PT_PATH = Path("/home/users0/haquefa/data/cv/split/test/mel/common_voice_en_100005_0.pt")
HIFIGAN_CKPT = "/home/users0/haquefa/thesis/hifi_gan/g_02500000"
HIFIGAN_CONFIG = "/home/users0/haquefa/thesis/hifi_gan/config.json"
OUTPUT_WAV = "/home/users0/haquefa/data/LibriSpeech/test/mel/combined/reconstructed.wav"
USE_NOISY = True  # Toggle between clean_mel or noisy_mel
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
[haquefa@nandu ~]$ ls data/cv/split/test/mel/|head -n 10
common_voice_en_100005_0.pt
common_voice_en_100018_1.pt
common_voice_en_100019_1.pt
common_voice_en_100027_0.pt
common_voice_en_100045_0.pt
common_voice_en_10005_0.pt
common_voice_en_10006_0.pt
common_voice_en_100062_0.pt
common_voice_en_100082_0.pt
common_voice_en_100100_0.pt
"""
# ==== Load .pt file ====
data = torch.load(PT_PATH)
print(f"Loaded {PT_PATH.name}")
for key in data:
    print(f"{key}: shape = {data[key].shape}, dtype = {data[key].dtype}")

mel_tensor = data["noisy_mel" if USE_NOISY else "clean_mel"].unsqueeze(0).float().to(DEVICE)  # shape [1, 80, T]

# ==== Load HiFi-GAN ====
with open(HIFIGAN_CONFIG, "r") as f:
    config = json.load(f)
"""
hifi = HiFiGenerator(config)
hifi.load_state_dict(torch.load(HIFIGAN_CKPT, map_location=DEVICE))
hifi.eval().to(DEVICE)

# ==== Vocode ====
with torch.no_grad():
    audio = hifi(mel_tensor).squeeze().cpu()

# ==== Save output ====
torchaudio.save(OUTPUT_WAV, audio.unsqueeze(0), sample_rate=16000)
print(f"✅ Reconstructed waveform saved as {OUTPUT_WAV}")
"""
# ==== Optional: plot mel ====
plt.imshow(mel_tensor.squeeze().cpu(), aspect="auto", origin="lower")
plt.title("Mel Spectrogram")
plt.xlabel("Time")
plt.ylabel("Mel Bins")
plt.colorbar()
plt.tight_layout()
plt.show()
