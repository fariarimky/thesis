import torch
import os
import matplotlib.pyplot as plt

clean_dir = "/home/users0/haquefa/data/LibriSpeech/test/mel/clean"  # Replace with your actual path
clean_files = [os.path.join(clean_dir, f) for f in os.listdir(clean_dir) if f.endswith(".pt")]

if clean_files:
    for i in range(min(5, len(clean_files))):  # Show only 5 to keep it quick
        file_path = clean_files[i]
        mel_spec = torch.load(file_path)

        min_val = mel_spec.min().item()
        max_val = mel_spec.max().item()
        print(f"File: {os.path.basename(file_path)}, Min Value: {min_val:.4f}, Max Value: {max_val:.4f}")

        # Visualization
        plt.figure(figsize=(10, 4))
        plt.imshow(mel_spec.squeeze(0).numpy(), aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='Amplitude (dB)')
        plt.title(f"Mel Spectrogram: {os.path.basename(file_path)}")
        plt.xlabel("Time")
        plt.ylabel("Mel Bin")
        plt.tight_layout()
        plt.show()
else:
    print("No clean Mel spectrogram files found.")
