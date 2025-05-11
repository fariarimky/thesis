import os
import torch
import librosa
import soundfile as sf
import numpy as np
from scripts.model_enhanced import UNetGenerator


class AudioEnhancer:
    def __init__(self, model_path, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = self.load_model(model_path)
        self.sr = 22050
        self.n_mels = 80
        self.n_fft = 1024
        self.hop_length = 256

    def load_model(self, model_path):
        """Load trained generator model"""
        model = UNetGenerator().to(self.device)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        return model

    def preprocess(self, audio_path):
        """Convert audio file to mel spectrogram"""
        y, _ = librosa.load(audio_path, sr=self.sr)
        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_mels=self.n_mels,
            n_fft=self.n_fft, hop_length=self.hop_length)
        mel = librosa.power_to_db(mel, ref=np.max)
        return torch.FloatTensor(mel).unsqueeze(0).unsqueeze(0)  # [1, 1, 80, T]

    def postprocess(self, mel):
        """Convert mel spectrogram back to audio"""
        mel = mel.squeeze().cpu().numpy()
        mel = librosa.db_to_power(mel)
        y = librosa.feature.inverse.mel_to_audio(
            mel, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)
        return y

    def enhance(self, input_path, output_path):
        """Enhance audio file"""
        # Preprocess
        noisy_mel = self.preprocess(input_path).to(self.device)

        # Enhance
        with torch.no_grad():
            clean_mel = self.model(noisy_mel)

        # Postprocess
        clean_audio = self.postprocess(clean_mel)

        # Save result
        sf.write(output_path, clean_audio, self.sr)
        print(f"Enhanced audio saved to {output_path}")


if __name__ == "__main__":
    # Example usage
    enhancer = AudioEnhancer("fold_3_best_generator.pth")
    enhancer.enhance("noisy_audio.wav", "enhanced_audio.wav")