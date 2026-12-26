import time
from collections import Counter, deque
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import get_features

model = joblib.load("sign_model.pkl")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)
history = deque(maxlen=15)  # last 15 predictions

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
        if probs.max() >= 0.7:  # accept only confident guesses
            guess = model.classes_[probs.argmax()]
    history.append(guess)

    # show a sign only if most recent frames agree
    sign, votes = Counter(history).most_common(1)[0]
    text = sign if sign and votes >= 10 else "..."

    cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
    cv2.imshow("Sign Translator - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
detector.close()