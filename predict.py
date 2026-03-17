import joblib
import numpy as np
from utils import extract_features
from tensorflow.keras.models import load_model

model = load_model("models/model.keras")
scaler = joblib.load("models/scaler.pkl")
le = joblib.load("models/label_encoder.pkl")

file_path = input("Enter path to audio file: ")

features = extract_features(file_path)
features = scaler.transform([features])

prediction = model.predict(features)[0]

emotion = le.inverse_transform([np.argmax(prediction)])[0]
confidence = np.max(prediction)

print(f"\n🎯 Emotion: {emotion}")
print(f"🔥 Confidence: {confidence*100:.2f}%")