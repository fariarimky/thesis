import base64
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np



def createBase64():
    with open("/home/users0/haquefa/data/cv/links/test/clean/common_voice_en_523296.wav", "rb") as f:
        snippet = f.read(int(0.5 * 16000 * 2))  # 0.5s of 16-bit audio
    print("clean: " + base64.b64encode(snippet).decode('utf-8'))
    with open("/home/users0/haquefa/data/cv/links/test/noisy/common_voice_en_523296.wav", "rb") as f:
        snippet = f.read(int(0.5 * 16000 * 2))  # 0.5s of 16-bit audio
    print("noisy: " + base64.b64encode(snippet).decode('utf-8'))
    with open("/home/users0/haquefa/data/cv/3/hifi/enhanced_wavs/common_voice_en_523296.wav", "rb") as f:
        snippet = f.read(int(0.5 * 16000 * 2))  # 0.5s of 16-bit audio
    print("enhanced: " + base64.b64encode(snippet).decode('utf-8'))

def compare_audio_spectrograms(clean_wav, noisy_wav, enhanced_wav, save_path):
    import librosa
    import librosa.display
    import matplotlib.pyplot as plt
    import numpy as np

    def load_and_match_length(path1, path2):
        y1, sr1 = librosa.load(path1, sr=None)
        y2, sr2 = librosa.load(path2, sr=None)
        assert sr1 == sr2, "Sample rates do not match"
        min_len = min(len(y1), len(y2))
        return y1[:min_len], y2[:min_len], sr1

    clean_y, enhanced_y, sr = load_and_match_length(clean_wav, enhanced_wav)
    noisy_y, sr_noisy = librosa.load(noisy_wav, sr=sr)


    # Ensure noisy matches the same length
    noisy_y = noisy_y[:len(clean_y)]

    audios = {
        "Clean Audio": clean_y,
        "Noisy Audio": noisy_y,
        "Enhanced Audio": enhanced_y,
    }

    plt.figure(figsize=(20, 5))
    spectrograms = []

    for i, (title, signal) in enumerate(audios.items()):
        stft = librosa.stft(signal)
        db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        spectrograms.append(db)

        plt.subplot(1, 5, i + 1)
        librosa.display.specshow(db, sr=sr, x_axis="time", y_axis="hz")
        plt.title(title)
        plt.colorbar(format="%+2.0f dB")

    # Difference plot: Clean - Enhanced
    plt.subplot(1, 5, 4)
    # Ensure same shape
    min_shape = np.minimum(spectrograms[0].shape, spectrograms[2].shape)
    clean_db = spectrograms[0][:min_shape[0], :min_shape[1]]
    noise_db = spectrograms[1][:min_shape[0], :min_shape[1]]
    enhanced_db = spectrograms[2][:min_shape[0], :min_shape[1]]
    diff = np.abs(clean_db - enhanced_db)
    librosa.display.specshow(diff, sr=sr, x_axis="time", y_axis="hz")
    plt.title("Difference (Clean - Enhanced)")
    plt.colorbar(format="%+2.0f dB")

    plt.subplot(1, 5, 5)
    diff2 = np.abs(noise_db - clean_db)
    librosa.display.specshow(diff2, sr=sr, x_axis="time", y_axis="hz")
    plt.title("Noise (Noisy - Clean)")
    plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved to: {save_path}")
    else:
        plt.show()

def create_spectograms_cv_3sec(filename):
    clean_audio_file = f'/home/users0/haquefa/data/cv/split/test/clean/{filename}.wav'
    noisy_audio_file = f'/home/users0/haquefa/data/cv/split/test/noisy/{filename}.wav'
    enhanced_audio_file = f'/home/users0/haquefa/data/cv/split/test/enhanced_wav/{filename}.wav'
    os.makedirs(f"/home/users0/haquefa/strauss/thesis/image/cv/3sec", exist_ok=True)
    save_path = f"/home/users0/haquefa/strauss/thesis/image/cv/3sec/{filename}_x.png"
    compare_audio_spectrograms(clean_audio_file, noisy_audio_file, enhanced_audio_file, save_path)

def create_spectograms_cv_5sec(filename):
    clean_audio_file = f'/home/users0/haquefa/data/cv/5sec/test/clean_voice/{filename}.wav'
    noisy_audio_file = f'/home/users0/haquefa/data/cv/5sec/test/noisy_voice/{filename}.wav'
    enhanced_audio_file = f'/home/users0/haquefa/data/cv/5sec/test/enhanced_wav/{filename}.wav'
    os.makedirs(f"/home/users0/haquefa/strauss/thesis/image/cv/5sec", exist_ok=True)
    save_path = f"/home/users0/haquefa/strauss/thesis/image/cv/5sec/{filename}_x.png"
    compare_audio_spectrograms(clean_audio_file, noisy_audio_file, enhanced_audio_file, save_path)

def create_spectograms_ls_3sec(filename):
    clean_audio_file = f'/home/users0/haquefa/data/LibriSpeech/split/test/clean/{filename}.wav'
    noisy_audio_file = f'/home/users0/haquefa/data/LibriSpeech/split/test/noisy/{filename}.wav'
    enhanced_audio_file = f'/home/users0/haquefa/data/LibriSpeech/split/test/enhanced_wav/{filename}.wav'
    os.makedirs(f"/home/users0/haquefa/strauss/thesis/image/LibriSpeech/3sec", exist_ok=True)
    save_path = f"/home/users0/haquefa/strauss/thesis/image/LibriSpeech/3sec/{filename}_x.png"
    compare_audio_spectrograms(clean_audio_file, noisy_audio_file, enhanced_audio_file, save_path)

def create_spectograms_ls_5sec(filename):
    clean_audio_file = f'/home/users0/haquefa/data/LibriSpeech/5sec/test/clean_voice/{filename}.wav'
    noisy_audio_file = f'/home/users0/haquefa/data/LibriSpeech/5sec/test/noisy_voice/{filename}.wav'
    enhanced_audio_file = f'/home/users0/haquefa/data/LibriSpeech/5sec/test/enhanced_wav/{filename}.wav'
    os.makedirs(f"/home/users0/haquefa/strauss/thesis/image/LibriSpeech/5sec", exist_ok=True)
    save_path = f"/home/users0/haquefa/strauss/thesis/image/LibriSpeech/5sec/{filename}_x.png"
    compare_audio_spectrograms(clean_audio_file, noisy_audio_file, enhanced_audio_file, save_path)

def create_spectograms_ls_5sec_hifi(filename):
    clean_audio_file = f'/home/users0/haquefa/data/LibriSpeech/5sec/test/clean_voice/{filename}.wav'
    noisy_audio_file = f'/home/users0/haquefa/data/LibriSpeech/5sec/test/noisy_voice/{filename}.wav'
    enhanced_audio_file = f'/home/users0/haquefa/data/LibriSpeech/5sec/test/enhanced_wav_hifigan/{filename}.wav'
    os.makedirs(f"/home/users0/haquefa/strauss/thesis/image/LibriSpeech/5sec", exist_ok=True)
    save_path = f"/home/users0/haquefa/strauss/thesis/image/LibriSpeech/5sec/{filename}_x.png"
    compare_audio_spectrograms(clean_audio_file, noisy_audio_file, enhanced_audio_file, save_path)

if __name__ == "__main__":
    #filename = "common_voice_en_100005_0"
    #filename = "122443_181"
    #filename = "66412_22"
    #create_spectograms_cv_5sec("common_voice_en_29618984_0")
    #create_spectograms_cv_3sec("common_voice_en_44478_1")
    create_spectograms_ls_5sec("100453_0")


