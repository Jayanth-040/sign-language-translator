import time
import cv2
import mediapipe as mp
import win32com.client
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

WORDS = {"Open_Palm": "Hello", "Thumb_Up": "Yes", "Closed_Fist": "No",
         "Victory": "Peace", "ILoveYou": "I love you",
         "Pointing_Up": "One", "Thumb_Down": "Bad", "Middle_Finger": "Fuck You"}

voice = win32com.client.Dispatch("SAPI.SpVoice")
voice.Volume = 100

options = vision.GestureRecognizerOptions(
    base_options=python.BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=vision.RunningMode.VIDEO,
)
recognizer = vision.GestureRecognizer.create_from_options(options)

cam = cv2.VideoCapture(0)
last, count, spoken = None, 0, None

while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = recognizer.recognize_for_video(image, int(time.monotonic() * 1000))

    word = None
    text, color = "Show your hand", (255, 255, 255)
    if result.gestures:
        top = result.gestures[0][0]
        word = WORDS.get(top.category_name)
        if word and top.score >= 0.6:
            text, color = f"MATCH: {word} ({top.score:.0%})", (0, 255, 0)
        else:
            word = None
            text, color = "Not a known sign", (0, 0, 255)

    # speak only after the same sign is held for a few frames
    count = count + 1 if word == last else 1
    last = word
    if count == 7:
        if word and word != spoken:
            voice.Speak(word, 1)
        spoken = word

    cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Built-in Signs - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
recognizer.close()