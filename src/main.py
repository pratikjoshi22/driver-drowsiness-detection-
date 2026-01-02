import cv2
import numpy as np
import mediapipe as mp

from eye_utils import eye_aspect_ratio
from drowsiness_detector import DrowsinessDetector
from alarm import start_alarm, stop_alarm




# ---------------- CONFIG ----------------
ALERT_SOUND = "assets/alert.wav"
EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 20
# ---------------------------------------

# Safe MediaPipe FaceMesh loading
try:
    mp_face_mesh = mp.solutions.face_mesh
except AttributeError:
    mp_face_mesh = mp.python.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

detector = DrowsinessDetector(EAR_THRESHOLD, CONSEC_FRAMES)

cap = cv2.VideoCapture(0)

print("[INFO] Driver Drowsiness Detection Started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    status = "NO FACE"
    ear = 0.0

    if results.multi_face_landmarks:
        mesh = results.multi_face_landmarks[0]

        left_eye = []
        right_eye = []

        for idx in LEFT_EYE_IDX:
            p = mesh.landmark[idx]
            left_eye.append((int(p.x * w), int(p.y * h)))

        for idx in RIGHT_EYE_IDX:
            p = mesh.landmark[idx]
            right_eye.append((int(p.x * w), int(p.y * h)))

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        status = detector.check_drowsiness(ear)

    if status == "DROWSY":
        if not detector.alarm_on:
            start_alarm(ALERT_SOUND)
            detector.alarm_on = True

    elif status == "AWAKE":
        if detector.alarm_on:
            stop_alarm()
        detector.counter = 0
        detector.alarm_on = False
  

        for point in left_eye + right_eye:
            cv2.circle(frame, point, 2, (0, 255, 0), -1)

    cv2.putText(frame, f"Status: {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255) if status == "DROWSY" else (0, 255, 0), 2)

    cv2.putText(frame, f"EAR: {ear:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
