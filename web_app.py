import threading
import time
from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp
from flask import Flask, Response, jsonify, render_template
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from features import get_features

app = Flask(__name__)
model = joblib.load("sign_model.pkl")
detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
))

lock = threading.Lock()
state = {"sign": "", "confidence": 0, "sentence": [], "added": 0, "camera": True}
latest_jpg = None


def camera_loop():
    global latest_jpg
    cam = cv2.VideoCapture(0)
    history = deque(maxlen=10)
    last = None
    while True:
        ok, frame = cam.read()
        if not ok:
            state["camera"] = False
            time.sleep(0.5)
            continue
        state["camera"] = True
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(image, int(time.monotonic() * 1000))

        h, w, _ = frame.shape
        guess, confidence = None, 0
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            for p in hand:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (39, 182, 255), -1)
            probs = model.predict_proba([get_features(hand, w, h)])[0]
            best = str(model.classes_[probs.argmax()])
            if probs.max() >= 0.7 and best != "Unknown":
                guess, confidence = best, int(probs.max() * 100)
        history.append(guess)

        sign, votes = Counter(history).most_common(1)[0]
        with lock:
            state["sign"] = guess or ""
            state["confidence"] = confidence
            if votes >= 7:
                if sign and sign != last:
                    state["sentence"].append(sign)
                    state["added"] += 1
                last = sign

        latest_jpg = cv2.imencode(".jpg", frame)[1].tobytes()


def stream():
    while True:
        if latest_jpg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + latest_jpg + b"\r\n"
        time.sleep(0.04)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/state")
def get_state():
    with lock:
        return jsonify(state)


@app.post("/<action>")
def edit(action):
    with lock:
        if action == "undo" and state["sentence"]:
            state["sentence"].pop()
        elif action == "clear":
            state["sentence"].clear()
    return "", 204


if __name__ == "__main__":
    threading.Thread(target=camera_loop, daemon=True).start()
    app.run(port=5000)
