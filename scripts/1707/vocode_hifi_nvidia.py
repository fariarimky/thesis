import os
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt # For optional visualization

# Import SpeechBrain's HiFi-GAN model
from speechbrain.pretrained import HIFIGAN # This is the key change

# ====== CONFIG for Loading Enhanced Mels (from your inferenceLS.py output) ======
# Directory where your inferenceLS.py saved the enhanced mel-spectrograms
ENHANCED_MEL_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/test/enhanced_mel"

# ====== CONFIG for HiFi-GAN Vocoder (16kHz compatible) ======
# This model from SpeechBrain is trained on LibriSpeech at 16kHz
HIFIGAN_SAMPLE_RATE = 16000 # This matches your preprocessing!
HIFIGAN_N_MELS = 80         # This also matches your preprocessing!

# Directory to save the final generated WAV files
FINAL_WAV_OUTPUT_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/test/enhanced_audio_hifigan_16k"
os.makedirs(FINAL_WAV_OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TESTMODE = True # Set to False for full run, True for quick test (processes first 5 files)


def show_plot(mel_tensor=None, title="Mel Spectrogram"):
    """
    Helper function to visualize a mel-spectrogram.
    """
    plt.figure(figsize=(10, 4))
    # Ensure mel_tensor is 2D (n_mels, n_frames)
    if mel_tensor.dim() == 3:
        mel_tensor = mel_tensor.squeeze(0) # Remove batch or channel dim
    plt.imshow(mel_tensor.cpu().numpy(), aspect="auto", origin="lower", cmap='viridis')
    plt.title(title)
    plt.xlabel("Time Frames")
    plt.ylabel("Mel Bins")
    plt.colorbar(format='%+2.0f dB')
    plt.tight_layout()
    plt.show()

def main():
    # ====== Load HiFi-GAN Vocoder from SpeechBrain ======
    print("Loading HiFi-GAN vocoder from SpeechBrain (trained on LibriSpeech 16kHz)...")
    try:
        # Load the pre-trained HiFi-GAN vocoder for 16kHz audio
        # This will download the model if not already cached
        hifigan_vocoder = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-ljspeech",
                                               savedir="pretrained_models/tts-hifigan-ljspeech")
        hifigan_vocoder.eval().to(DEVICE)
        print("HiFi-GAN vocoder loaded from SpeechBrain.")
    except Exception as e:
        print(f"ERROR: Could not load HiFi-GAN from SpeechBrain. Please check your internet connection and SpeechBrain installation.")
        print(f"Details: {e}")
        return # Exit if vocoder cannot be loaded

    # ====== Process Enhanced Mel Files ======
    enhanced_mel_files = sorted([f for f in os.listdir(ENHANCED_MEL_DIR) if f.endswith(".pt")])
    if TESTMODE:
        enhanced_mel_files = enhanced_mel_files[:5] # Process only a few for testing
    print(f"Found {len(enhanced_mel_files)} enhanced mel files to process.")

    for fname in tqdm(enhanced_mel_files, desc="Converting Enhanced Mels to Wavs"):
        in_path = os.path.join(ENHANCED_MEL_DIR, fname)
        out_wav_name = fname.replace(".pt", ".wav")
        out_wav_path = os.path.join(FINAL_WAV_OUTPUT_DIR, out_wav_name)

        try:
            # 1. Load the enhanced mel-spectrogram
            # Your inferenceLS.py saves the denormalized mel [80, T]
            enhanced_mel_denormalized = torch.load(in_path, map_location="cpu")

            # 2. Ensure mel shape is [1, n_mels, n_frames] for HiFi-GAN
            # SpeechBrain's HIFIGAN model expects [batch_size, n_frames, n_mels] for `decode_batch`
            # or [batch_size, n_mels, n_frames] for `forward`. Let's use `forward` for consistency.
            if enhanced_mel_denormalized.dim() == 2:
                # Add batch dimension
                enhanced_mel_for_hifigan = enhanced_mel_denormalized.unsqueeze(0).to(DEVICE)
            else:
                # Already has batch dimension, just move to device
                enhanced_mel_for_hifigan = enhanced_mel_denormalized.to(DEVICE)

            # Check n_mels compatibility (simple check)
            if enhanced_mel_for_hifigan.shape[1] != HIFIGAN_N_MELS:
                print(f"WARNING: Mismatch in n_mels for {fname}. Expected {HIFIGAN_N_MELS}, got {enhanced_mel_for_hifigan.shape[1]}. Audio quality may be poor.")
                # You might need to interpolate if n_mels don't match, but ideally they should.
                # If your mels are consistently 80, this warning won't trigger.


            # 3. Convert enhanced mel-spectrogram to waveform using HiFi-GAN
            with torch.no_grad():
                # SpeechBrain's HIFIGAN model takes mel [B, n_mels, n_frames] as input to forward()
                audio_waveform = hifigan_vocoder.forward(enhanced_mel_for_hifigan)

            # SpeechBrain's model often includes an internal denoiser or post-processing if needed.
            # No explicit denoiser object like NVIDIA's is typically exposed for separate application.


            # 4. Save the final audio waveform
            audio_waveform_np = audio_waveform.squeeze().cpu().numpy()
            # Normalize to -1.0 to 1.0 range before saving if not already
            audio_waveform_np = audio_waveform_np / np.max(np.abs(audio_waveform_np))

            sf.write(out_wav_path, audio_waveform_np, HIFIGAN_SAMPLE_RATE)

            if TESTMODE:
                print(f"Processed {fname}. Saved to {out_wav_path}")
                # Optional: Plot the enhanced mel (the input to HiFi-GAN)
                # show_plot(enhanced_mel_denormalized, title=f"Enhanced Mel Input to HiFi-GAN ({fname})")
                # if tqdm.n > 2: # Process a few
                #     break # Exit early in test mode

        except Exception as e:
            print(f"❌ Failed to process {fname}: {e}")

    print("\nBatch processing complete.")
    print(f"Generated WAV files are saved in: {FINAL_WAV_OUTPUT_DIR}")


if __name__ == "__main__":
    main()