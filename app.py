import subprocess
import sys
import time
from collections import Counter, deque
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import get_features

import win32com.client

voice = win32com.client.Dispatch("SAPI.SpVoice")
voice.Volume = 100  # maximum
voice.Rate = 1      # speed, from -10 to 10

def speak(text):
    voice.Speak(text, 1)  # 1 = don't freeze the video

model = joblib.load("sign_model.pkl")
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)
history = deque(maxlen=10)
sentence = []
last_added = None

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, int(time.monotonic() * 1000))

    h, w, _ = frame.shape
    guess = None
    if result.hand_landmarks:
        features = get_features(result.hand_landmarks[0], w, h)
        probs = model.predict_proba([features])[0]
        if probs.max() >= 0.7:
            guess = str(model.classes_[probs.argmax()])
    history.append(guess)
    if guess == "Unknown":
        guess = None

    sign, votes = Counter(history).most_common(1)[0]
    if votes >= 7:
        if sign and sign != last_added:
            sentence.append(sign)
            speak(sign)
        last_added = sign

    cv2.putText(frame, " ".join(sentence[-5:]), (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, "s: speak  b: undo  c: clear  q: quit", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow("Sign Translator", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s") and sentence:
        speak(" ".join(sentence))
    elif key == ord("b") and sentence:
        sentence.pop()
    elif key == ord("c"):
        sentence.clear()

cam.release()
cv2.destroyAllWindows()
detector.close()