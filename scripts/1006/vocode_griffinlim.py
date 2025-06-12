import os
import torch
import torchaudio
from tqdm import tqdm

# ====== CONFIG ======
#ENHANCED_MEL_DIR = "/home/users0/haquefa/data/cv/split/test/enhanced_mel"
#OUTPUT_WAV_DIR = "/home/users0/haquefa/data/cv/split/test/enhanced_wav"
ENHANCED_MEL_DIR = "/home/users0/haquefa/data/LibriSpeech/split/test/enhanced_mel"
OUTPUT_WAV_DIR = "/home/users0/haquefa/data/LibriSpeech/split/test/enhanced_wav"
SAMPLE_RATE = 16000
os.makedirs(OUTPUT_WAV_DIR, exist_ok=True)

# ====== Griffin-Lim Vocoder Setup ======
n_fft = 1024
hop_length = 256
n_mels = 80

mel_inv = torchaudio.transforms.InverseMelScale(
    n_stft=n_fft // 2 + 1,
    n_mels=n_mels,
    sample_rate=SAMPLE_RATE
)

griffin_lim = torchaudio.transforms.GriffinLim(
    n_fft=n_fft,
    hop_length=hop_length,
    power=1.0,
    n_iter=60
)

# ====== Inference Loop ======
mel_files = sorted([f for f in os.listdir(ENHANCED_MEL_DIR) if f.endswith(".pt")])
print(f"Found {len(mel_files)} mel files")

for fname in tqdm(mel_files):
    mel_path = os.path.join(ENHANCED_MEL_DIR, fname)
    out_path = os.path.join(OUTPUT_WAV_DIR, fname.replace(".pt", ".wav"))

    try:
        mel = torch.load(mel_path)  # [80, T]
        mel = mel.unsqueeze(0)  # [1, 80, T]

        # Inverse log10 (used during preprocessing)
        mel = 10 ** (mel / 10.0) - 1e-7
        mel = torch.clamp(mel, min=1e-7)

        # Convert mel → spectrogram → waveform
        spec = mel_inv(mel)
        waveform = griffin_lim(spec)

        # Save WAV
        torchaudio.save(out_path, waveform, SAMPLE_RATE)

    except Exception as e:
        print(f"❌ Failed to vocode {fname}: {e}")
