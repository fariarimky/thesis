import base64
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
    """
    Loads and displays the spectrograms of clean, noisy, and enhanced audio
    files side by side.

    Args:
        clean_wav (str): Path to the clean WAV file.
        noisy_wav (str): Path to the noisy WAV file.
        enhanced_wav (str): Path to the enhanced WAV file.
    """
    audio_files = {
        "Clean Audio": clean_wav,
        "Noisy Audio": noisy_wav,
        "Enhanced Audio": enhanced_wav,
    }

    plt.figure(figsize=(15, 5))  # Adjust figure size as needed

    for i, (title, filepath) in enumerate(audio_files.items()):
        try:
            y, sr = librosa.load(filepath)
            stft_result = librosa.stft(y)
            spectrogram_db = librosa.amplitude_to_db(np.abs(stft_result), ref=np.max)

            plt.subplot(1, 3, i + 1)  # 1 row, 3 columns, current subplot index
            librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='hz')
            plt.colorbar(format='%+2.0f dB')
            plt.title(title)
            plt.xlabel('Time (s)')
            plt.ylabel('Frequency (Hz)')

        except FileNotFoundError:
            plt.subplot(1, 3, i + 1)
            plt.title(f"File Not Found: {filepath}")
            plt.axis('off')
        except Exception as e:
            plt.subplot(1, 3, i + 1)
            plt.title(f"Error loading {title}: {e}")
            plt.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Spectrogram comparison saved to: {save_path}")
    else:
        plt.show()

if __name__ == "__main__":
    filename = "common_voice_en_100005_0"
    # Replace with the actual paths to your audio files
    clean_audio_file = f'/home/users0/haquefa/data/cv/split/test/clean/{filename}.wav'
    noisy_audio_file = f'/home/users0/haquefa/data/cv/split/test/noisy/{filename}.wav'
    enhanced_audio_file = f'/home/users0/haquefa/data/cv/split/test/enhanced_wav/{filename}.wav'
    save_path = f"/home/users0/haquefa/nandu/thesis/image/{filename}_x.png"
    compare_audio_spectrograms(clean_audio_file, noisy_audio_file, enhanced_audio_file, save_path)


