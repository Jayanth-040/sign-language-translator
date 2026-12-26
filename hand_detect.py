import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load the model
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # mirror view

    # OpenCV uses BGR, MediaPipe needs RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, int(time.monotonic() * 1000))

    h, w, _ = frame.shape
    for hand in result.hand_landmarks:
        for point in hand:
            # points are 0 to 1, so convert to pixels
            cv2.circle(frame, (int(point.x * w), int(point.y * h)), 5, (0, 255, 0), -1)

    cv2.imshow("Hand Detection - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
detector.close()