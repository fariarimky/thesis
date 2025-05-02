import torch
import torchaudio
import torchaudio.transforms as T
from model import UNetGenerator
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from scripts.common.utils import extract_features
import librosa

# Load Pretrained Models
generator = UNetGenerator()
generator.load_state_dict(torch.load("models/gan/generator.pth"))
generator.eval()

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h")
asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-960h")

def enhance_speech(noisy_audio_path):
    # Load noisy audio
    waveform, sr = torchaudio.load(noisy_audio_path)
    waveform = T.Resample(orig_freq=sr, new_freq=16000)(waveform)  # Ensure 16kHz
    features = extract_features(waveform)

    # Apply speech enhancement
    with torch.no_grad():
        enhanced_waveform = generator(features)

    # Save enhanced audio
    enhanced_audio_path = noisy_audio_path.replace(".wav", "_enhanced.wav")
    torchaudio.save(enhanced_audio_path, enhanced_waveform, 16000)
    return enhanced_audio_path

def transcribe_audio(audio_path):
    waveform, sr = librosa.load(audio_path, sr=16000)
    input_values = processor(waveform, return_tensors="pt", sampling_rate=16000).input_values
    with torch.no_grad():
        logits = asr_model(input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription

if __name__ == "__main__":
    input_audio = "data/test/noisy_audio_001.wav"
    enhanced_audio = enhance_speech(input_audio)
    transcript = transcribe_audio(enhanced_audio)
    print("Transcription:", transcript)
