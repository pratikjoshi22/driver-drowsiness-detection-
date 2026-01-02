import cv2
import mediapipe as mp

from eye_utils import eye_aspect_ratio
from mouth_utils import mouth_aspect_ratio
from drowsiness_detector import DrowsinessDetector
from alarm import start_alarm, stop_alarm

# ---------------- CONFIG ----------------
ALERT_SOUND = "assets/alert.wav"

EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 20
EAR_SMOOTHING_FRAMES = 10

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [13, 14, 78, 308]
# --------------------------------------

ear_history = []

detector = DrowsinessDetector(
    ear_threshold=EAR_THRESHOLD,
    frame_threshold=CONSEC_FRAMES
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
print("[INFO] Driver Drowsiness Detection Started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "NO FACE"
    smoothed_ear = 0.0

    if results.multi_face_landmarks:
        mesh = results.multi_face_landmarks[0]

        # -------- Eyes --------
        left_eye, right_eye = [], []
        for idx in LEFT_EYE_IDX:
            p = mesh.landmark[idx]
            left_eye.append((int(p.x * w), int(p.y * h)))
        for idx in RIGHT_EYE_IDX:
            p = mesh.landmark[idx]
            right_eye.append((int(p.x * w), int(p.y * h)))

        ear = (
            eye_aspect_ratio(left_eye) +
            eye_aspect_ratio(right_eye)
        ) / 2.0

        ear_history.append(ear)
        if len(ear_history) > EAR_SMOOTHING_FRAMES:
            ear_history.pop(0)
        smoothed_ear = sum(ear_history) / len(ear_history)

        # -------- Mouth --------
        mouth = []
        for idx in MOUTH_IDX:
            p = mesh.landmark[idx]
            mouth.append((int(p.x * w), int(p.y * h)))

        mar = mouth_aspect_ratio(mouth)
        detector.check_yawn(mar)

        status = detector.check_drowsiness(smoothed_ear)

        # -------- Alarm --------
        if status == "DROWSY":
            if not detector.alarm_on:
                start_alarm(ALERT_SOUND)
                detector.alarm_on = True
        elif status in ["AWAKE", "YAWNING"]:
            if detector.alarm_on:
                stop_alarm()
            detector.counter = 0
            detector.alarm_on = False

        # -------- Draw --------
        for pt in left_eye + right_eye:
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)
        for pt in mouth:
            cv2.circle(frame, pt, 2, (255, 0, 0), -1)

    # -------- UI --------
    cv2.putText(frame, f"Status: {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255) if status == "DROWSY" else (0, 255, 0), 2)

    cv2.putText(frame, f"EAR: {smoothed_ear:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.putText(frame, f"Blinks/min: {detector.get_blink_rate()}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Yawns: {detector.get_yawn_count()}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 100), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
