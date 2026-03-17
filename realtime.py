import sounddevice as sd
import numpy as np
import joblib
import librosa
import tempfile
import scipy.io.wavfile as wav
from tensorflow.keras.models import load_model
from utils import extract_features

# Load model + tools
model = load_model("models/model.keras")
scaler = joblib.load("models/scaler.pkl")
le = joblib.load("models/label_encoder.pkl")

SAMPLE_RATE = 22050
DURATION = 3  # seconds

def record_audio():
    print("\n🎤 Recording... Speak now!")
    
    audio = sd.rec(int(DURATION * SAMPLE_RATE), 
                   samplerate=SAMPLE_RATE, 
                   channels=1)
    
    sd.wait()
    
    # Save temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_file.name, SAMPLE_RATE, audio)
    
    return temp_file.name

def predict_live():
    file_path = record_audio()

    try:
        features = extract_features(file_path)
        features = scaler.transform([features])

        prediction = model.predict(features)[0]

        emotion = le.inverse_transform([np.argmax(prediction)])[0]
        confidence = np.max(prediction)

        print(f"🎯 Emotion: {emotion}")
        print(f"🔥 Confidence: {confidence*100:.2f}%")

    except Exception as e:
        print("❌ Error:", e)

if __name__ == "__main__":
    print("🚀 Real-time Emotion Detection Started")
    print("Press Ctrl+C to stop\n")

    while True:
        predict_live()