import os
import webrtcvad
import torchaudio
import torchaudio.transforms as T

from scipy.io import wavfile

# === CONFIG ===
CHUNK_DIR = "/path/to/clean/chunks"  # Directory with 3s or 5s WAV files
OUTPUT_CSV = "non_speech_chunks.csv"
MODE = 3  # Aggressiveness of VAD (0–3), higher = more aggressive
FRAME_DURATION_MS = 30  # Must be 10, 20 or 30
SPEECH_RATIO_THRESHOLD = 0.1  # <10% voiced = considered non-speech

vad = webrtcvad.Vad(MODE)

def read_wave(path):
    sample_rate, audio = wavfile.read(path)
    assert sample_rate == 16000, f"Expected 16kHz but got {sample_rate}"
    if audio.ndim == 2:
        audio = audio[:, 0]  # convert stereo to mono if needed
    return audio.tobytes(), sample_rate

def frame_generator(audio_bytes, frame_duration_ms, sample_rate):
    frame_size = int(sample_rate * (frame_duration_ms / 1000.0) * 2)  # 16-bit PCM = 2 bytes
    for i in range(0, len(audio_bytes), frame_size):
        yield audio_bytes[i:i + frame_size]

def is_mostly_silent(wav_path):
    audio_bytes, sr = read_wave(wav_path)
    frames = list(frame_generator(audio_bytes, FRAME_DURATION_MS, sr))
    num_voiced = sum(1 for f in frames if len(f) == int(sr * FRAME_DURATION_MS / 1000 * 2) and vad.is_speech(f, sr))
    ratio = num_voiced / len(frames)
    return ratio < SPEECH_RATIO_THRESHOLD, ratio

# === MAIN ===
non_speech_chunks = []

for fname in sorted(os.listdir(CHUNK_DIR)):
    if not fname.endswith(".wav"):
        continue
    full_path = os.path.join(CHUNK_DIR, fname)
    try:
        silent, ratio = is_mostly_silent(full_path)
        if silent:
            non_speech_chunks.append((fname, ratio))
    except Exception as e:
        print(f"Error processing {fname}: {e}")

# === SAVE TO CSV ===
import csv
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "speech_ratio"])
    writer.writerows(non_speech_chunks)

print(f"Done. {len(non_speech_chunks)} chunks flagged as non-speech.")
