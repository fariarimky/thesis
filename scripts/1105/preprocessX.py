import glob
import os
import random
from multiprocessing import Pool, cpu_count

from tqdm import tqdm

# ========== CONFIG ==========
SAMPLE_RATE = 16000
CHUNK_LEN = 3 * SAMPLE_RATE
SNR_RANGE = (5, 15)

MP3_DIR = "/home/users0/haquefa/data/cv/en/clips"
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"

CLEAN_DIR = "/home/users0/haquefa/data/cv/wavs/clean"
NOISY_DIR = "/home/users0/haquefa/data/cv/wavs/noisy"
MEL_CLEAN_DIR = CLEAN_DIR.replace("wavs", "mels")
MEL_NOISY_DIR = NOISY_DIR.replace("wavs", "mels")

# Create necessary folders
for d in [CLEAN_DIR, NOISY_DIR, MEL_CLEAN_DIR, MEL_NOISY_DIR]:
    os.makedirs(d, exist_ok=True)

ESC_NOISE_FILES = glob.glob(os.path.join(ESC50_DIR, "*.wav"))

def process_file(mp3_path):
    try:
        import torch
        import torchaudio
        from torchaudio.transforms import MelSpectrogram, Resample
        from torchaudio.functional import amplitude_to_DB
        from pydub import AudioSegment

        # Redefine everything inside to avoid pickle/multiprocessing issues
        def load_mp3(path):
            audio = AudioSegment.from_mp3(path)
            audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            samples = torch.tensor(audio.get_array_of_samples(), dtype=torch.float32) / (2 ** 15)
            return samples.unsqueeze(0)

        def add_noise(clean, noise, snr_db):
            if noise.shape[1] < clean.shape[1]:
                repeat = (clean.shape[1] // noise.shape[1]) + 1
                noise = noise.repeat(1, repeat)[:, :clean.shape[1]]
            else:
                noise = noise[:, :clean.shape[1]]
            clean_power = clean.norm(p=2)
            noise_power = noise.norm(p=2)
            factor = (clean_power / (10 ** (snr_db / 20))) / noise_power
            return torch.clamp(clean + factor * noise, -1.0, 1.0)

        def save_waveform(tensor, path):
            torchaudio.save(path, tensor, SAMPLE_RATE, encoding="PCM_S", bits_per_sample=16)

        def save_mel_normalized(tensor, path):
            mel_transform = MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=80, power=1.0)
            mel = mel_transform(tensor)
            mel_db = amplitude_to_DB(mel, multiplier=10, amin=1e-10, db_multiplier=0)
            mel_db = torch.clamp(mel_db, min=-100.0)
            mel_norm = (mel_db + 100.0) / 100.0
            torch.save(mel_norm, path)

        stem = os.path.splitext(os.path.basename(mp3_path))[0]
        waveform = load_mp3(mp3_path)

        if waveform.shape[1] < CHUNK_LEN:
            return f"⏭ Skipped {stem}: < 3s"

        total_chunks = waveform.shape[1] // CHUNK_LEN
        noise_path = random.choice(ESC_NOISE_FILES)
        noise, sr = torchaudio.load(noise_path)
        if sr != SAMPLE_RATE:
            noise = Resample(sr, SAMPLE_RATE)(noise)

        for i in range(total_chunks):
            chunk = waveform[:, i * CHUNK_LEN:(i + 1) * CHUNK_LEN]
            snr = random.uniform(*SNR_RANGE)
            noisy = add_noise(chunk, noise, snr)

            chunk_name = f"{stem}_{i}.wav"
            pt_name = chunk_name.replace('.wav', '.pt')

            save_waveform(chunk, os.path.join(CLEAN_DIR, chunk_name))
            save_waveform(noisy, os.path.join(NOISY_DIR, chunk_name))
            save_mel_normalized(chunk, os.path.join(MEL_CLEAN_DIR, pt_name))
            save_mel_normalized(noisy, os.path.join(MEL_NOISY_DIR, pt_name))

        return f"✅ {stem} ({total_chunks} chunks)"

    except Exception as e:
        return f"❌ Error processing {mp3_path}: {e}"


if __name__ == "__main__":
    mp3_files = sorted(glob.glob(os.path.join(MP3_DIR, "*.mp3")))
    print(f"Found {len(mp3_files)} MP3 files.")

    with Pool(processes=cpu_count()) as pool:
        for msg in tqdm(pool.imap_unordered(process_file, mp3_files), total=len(mp3_files)):
            print(msg)