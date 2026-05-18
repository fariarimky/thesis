# ======= CONFIG FOR ALL MODES =======
CONFIGS = {
    # 3-second mode
    '3sec_LS': {
        'SAMPLE_RATE': 16000,
        'CHUNK_SEC': 3,
        'CHUNK_SAMPLES': 3 * 16000,
        'MODEL_PATH': "/home/users0/haquefa/data/LibriSpeech/3sec/checkpoints/denoiser_epoch98.pt",
        'N_FFT': 1024,
        'HOP_LENGTH': 256,
        'N_MELS': 80,
        'FIXED_LENGTH': 176
    },
    '3sec_CV': {
        'SAMPLE_RATE': 16000,
        'CHUNK_SEC': 3,
        'CHUNK_SAMPLES': 3 * 16000,
        'MODEL_PATH': "/home/users0/haquefa/data/cv/3sec/checkpoints/denoiser_epoch43.pt",
        'N_FFT': 1024,
        'HOP_LENGTH': 256,
        'N_MELS': 80,
        'FIXED_LENGTH': 176
    },

    # 5-second mode
    '5sec_LS': {
        'SAMPLE_RATE': 16000,
        'CHUNK_SEC': 5,
        'CHUNK_SAMPLES': 5 * 16000,
        'MODEL_PATH': "/home/users0/haquefa/data/LibriSpeech/5sec/checkpoints/denoiser_epoch22.pt",
        'N_FFT': 1024,
        'HOP_LENGTH': 256,
        'N_MELS': 80,
        'FIXED_LENGTH': 304
    },
    '5sec_CV': {
        'SAMPLE_RATE': 16000,
        'CHUNK_SEC': 5,
        'CHUNK_SAMPLES': 5 * 16000,
        'MODEL_PATH': "/home/users0/haquefa/data/cv/5sec/checkpoints/denoiser_epoch75.pt",
        'N_FFT': 1024,
        'HOP_LENGTH': 256,
        'N_MELS': 80,
        'FIXED_LENGTH': 304
    },

    # Split mode
    'split_LS': {
        'SAMPLE_RATE': 16000,
        'CHUNK_SEC': 3,
        'CHUNK_SAMPLES': 3 * 16000,
        'MODEL_PATH': "/home/users0/haquefa/data/LibriSpeech/split/checkpoints/denoiser_epoch40.pt",
        'N_FFT': 1024,
        'HOP_LENGTH': 256,
        'N_MELS': 80,
        'FIXED_LENGTH': 188
    },
    'split_CV': {
        'SAMPLE_RATE': 16000,
        'CHUNK_SEC': 3,
        'CHUNK_SAMPLES': 3 * 16000,
        'MODEL_PATH': "/home/users0/haquefa/data/cv/split/checkpoints/denoiser_epoch47.pt",
        'N_FFT': 1024,
        'HOP_LENGTH': 256,
        'N_MELS': 80,
        'FIXED_LENGTH': 188
    }
}