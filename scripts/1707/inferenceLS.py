import os
import torch
import torchaudio
from matplotlib import pyplot as plt

from model import Generator
from tqdm import tqdm

# ====== CONFIG ======
TEST_MEL_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/test/mel_pairs"
CHECKPOINT_PATH = "/home/users0/haquefa/data/LibriSpeech/3sec/checkpoints/denoiser_epoch22.pt"
OUTPUT_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/test/enhanced_mel"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TESTMODE = False


# ====== Run Inference ======
test_files = sorted([f for f in os.listdir(TEST_MEL_DIR) if f.endswith(".pt")])
if TESTMODE:
    test_files = test_files[:10]
print(f"Found {len(test_files)} test files")
def mel_to_waveform(mel, sample_rate=16000):
    mel = mel.unsqueeze(0)  # [1, 80, T]
    inverse_mel = torchaudio.transforms.InverseMelScale(
        n_stft=513, n_mels=80, sample_rate=sample_rate, max_iter=1000
    )
    spectrogram = inverse_mel(mel)
    waveform = torchaudio.transforms.GriffinLim(n_fft=1024, hop_length=256)(spectrogram)
    return waveform

def show_plot(mel_tensor=None):
    plt.imshow(mel_tensor.squeeze().cpu(), aspect="auto", origin="lower")
    plt.title("Mel Spectrogram")
    plt.xlabel("Time")
    plt.ylabel("Mel Bins")
    plt.colorbar()
    plt.tight_layout()
    plt.show()

def main():
    # ====== Load Model ======
    model = Generator()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["G"])
    model = model.to(DEVICE).float()
    model.eval()

    for fname in tqdm(test_files):
        in_path = os.path.join(TEST_MEL_DIR, fname)
        out_path = os.path.join(OUTPUT_DIR, fname)

        try:
            data = torch.load(in_path, map_location="cpu")
            noisy_mel = data["noisy_mel"].unsqueeze(0).unsqueeze(0).to(DEVICE)  # [1, 1, 80, T]
            noisy_mel = noisy_mel[:, :, :, :176]

            # Normalize input
            noisy_mel = ((noisy_mel + 80.0) / 105.0).float()

            with torch.no_grad():
                enhanced = model(noisy_mel)

            # Denormalize output
            enhanced = enhanced.squeeze(0).squeeze(0).cpu().float() * 105.0 - 80.0  # [80, T]

            if TESTMODE:
                show_plot(enhanced)

            # Save enhanced mel
            torch.save(enhanced, out_path)

        except Exception as e:
            print(f"❌ Failed to process {fname}: {e}")

if __name__ == "__main__":
    main()