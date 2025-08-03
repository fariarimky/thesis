import os

import librosa
import librosa.display
import matplotlib.pyplot as plt

filename = "common_voice_en_100005_0"
# ====== CONFIG ======
audio_files = {
    "Clean": f'/home/users0/haquefa/data/cv/split/test/clean/{filename}.wav',
    "Noisy": f'/home/users0/haquefa/data/cv/split/test/noisy/{filename}.wav',
    "Enhanced Griffin-Lim": f'/home/users0/haquefa/data/cv/split/test/enhanced_wav/{filename}.wav',
    "Enhanced HiFi-GAN": f'/home/users0/haquefa/data/cv/split/test/enhanced_wav_hifi/{filename}.wav'  # Optional 4th file
}
os.makedirs(f"/home/users0/haquefa/kiwi/thesis/image/cv/3sec", exist_ok=True)
SAVE_PATH = f"/home/users0/haquefa/kiwi/thesis/image/cv/3sec/{filename}_x.png"

# ====== Load and plot ======
plt.figure(figsize=(12, 2.5 * len(audio_files)))  # Adjust height dynamically

for i, (label, path) in enumerate(audio_files.items(), 1):
    y, sr = librosa.load(path, sr=None)
    plt.subplot(len(audio_files), 1, i)
    librosa.display.waveshow(y, sr=sr)
    plt.title(label)
    plt.ylabel("Amplitude")
    if i == len(audio_files):
        plt.xlabel("Time (s)")
    else:
        plt.xticks([])

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=300)
print(f"Waveform comparison saved to: {SAVE_PATH}")