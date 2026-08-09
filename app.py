from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2
import base64
from tensorflow.keras.models import load_model
from utils.labels import emotion_labels
import os

app = Flask(__name__, static_folder='.')
CORS(app)

model = load_model("models/emotion_model.hdf5")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/detect', methods=['POST'])
def detect():
    data = request.json.get('image', '')
    img_bytes = base64.b64decode(data.split(',')[1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    results = []
    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        prediction = model.predict(face, verbose=0)
        scores = prediction[0].tolist()
        emotion_index = int(np.argmax(prediction))
        emotion = emotion_labels[emotion_index]

        results.append({
            'emotion': emotion,
            'confidence': round(float(scores[emotion_index]) * 100, 1),
            'scores': {emotion_labels[i]: round(s * 100, 1) for i, s in enumerate(scores)},
            'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)}
        })

    return jsonify({'faces': results})

if __name__ == '__main__':
    print("MindSense server running at http://localhost:5000")
    app.run(debug=False, port=5000)
