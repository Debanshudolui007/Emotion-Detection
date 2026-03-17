import sounddevice as sd
import numpy as np
import joblib
import librosa
import matplotlib.pyplot as plt
import scipy.io.wavfile as wav
import tempfile
from tensorflow.keras.models import load_model

from utils import extract_features

# Load model
model = load_model("models/model.keras")
scaler = joblib.load("models/scaler.pkl")
le = joblib.load("models/label_encoder.pkl")

SAMPLE_RATE = 22050
DURATION = 3

# Setup matplotlib
plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

def record_audio():
    print("\n🎤 Recording... Speak now!")
    
    audio = sd.rec(int(DURATION * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE,
                   channels=1)
    sd.wait()
    
    audio = audio.flatten()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_file.name, SAMPLE_RATE, audio)

    return audio, temp_file.name

def predict_and_plot():
    audio, file_path = record_audio()

    # 🎧 Waveform plot
    ax1.clear()
    ax1.plot(audio)
    ax1.set_title("Live Audio Waveform")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Amplitude")

    # 🔍 Extract features
    features = extract_features(file_path)
    features = scaler.transform([features])

    prediction = model.predict(features)[0]

    # 🎯 Emotion result
    emotion = le.inverse_transform([np.argmax(prediction)])[0]
    confidence = np.max(prediction)

    print(f"🎯 Emotion: {emotion}")
    print(f"🔥 Confidence: {confidence*100:.2f}%")

    # 📊 Emotion bar graph
    ax2.clear()
    ax2.bar(le.classes_, prediction)
    ax2.set_title("Emotion Confidence")
    ax2.set_ylim([0, 1])

    for i, v in enumerate(prediction):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha='center')

    plt.tight_layout()
    plt.pause(0.1)

if __name__ == "__main__":
    print("🚀 Live Emotion Detection with Graph Started")
    print("Close the graph window or press Ctrl+C to stop")

    while True:
        predict_and_plot()