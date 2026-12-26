import csv
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import get_features

SIGNS = {"1": "Hello", "2": "Yes", "3": "No", "4": "Peace", "5": "I love you", "6": "FUCK YOU"}

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Camera could not open")
    raise SystemExit

file = open("signs.csv", "a", newline="")
writer = csv.writer(file)
label = None
count = 0

while True:
    ok, frame = cam.read()
    if not ok:
        print("Could not read from camera")
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, int(time.monotonic() * 1000))

    h, w, _ = frame.shape
    for hand in result.hand_landmarks:
        for p in hand:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 255, 0), -1)

    if label and result.hand_landmarks:
        writer.writerow([label] + get_features(result.hand_landmarks[0], w, h))
        count += 1
        if count == 200:
            label = None

    text = f"Recording {label}: {count}/200" if label else "Press 1-6 to record"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Collect Data - press q to quit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if chr(key) in SIGNS:
        label = SIGNS[chr(key)]
        count = 0

cam.release()
file.close()
cv2.destroyAllWindows()
detector.close()