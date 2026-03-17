import numpy as np
import librosa

def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=3, offset=0.5)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

    # Chroma
    stft = np.abs(librosa.stft(y))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)

    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mel = librosa.power_to_db(mel)

    # Delta MFCC
    delta = librosa.feature.delta(mfcc)

    # Combine features (mean)
    features = np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.mean(mel, axis=1),
        np.mean(delta, axis=1)
    ])

    return features