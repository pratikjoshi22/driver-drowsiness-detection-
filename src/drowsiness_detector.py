import time

class DrowsinessDetector:
    def __init__(
        self,
        ear_threshold=0.25,
        frame_threshold=20,
        mar_threshold=0.65,
        yawn_min_duration=0.7,
        yawn_cooldown=3.0
    ):
        self.EAR_THRESHOLD = ear_threshold
        self.FRAME_THRESHOLD = frame_threshold

        self.MAR_THRESHOLD = mar_threshold
        self.YAWN_MIN_DURATION = yawn_min_duration
        self.YAWN_COOLDOWN = yawn_cooldown

        self.counter = 0
        self.alarm_on = False

        # ---------- Blink tracking ----------
        self.blink_start = False
        self.blink_timestamps = []

        # ---------- Yawn tracking ----------
        self.mouth_open_start = None
        self.last_yawn_time = 0
        self.yawn_events = []
        self.yawn_in_progress = False

    def check_drowsiness(self, ear):
        now = time.time()

        # 🚨 Suppress eye-based drowsiness during yawning
        if self.yawn_in_progress:
            return "YAWNING"

        # ---------- Blink detection ----------
        if ear < self.EAR_THRESHOLD:
            if not self.blink_start:
                self.blink_start = True
        else:
            if self.blink_start:
                self.blink_timestamps.append(now)
                self.blink_start = False

        # Keep last 60 seconds
        self.blink_timestamps = [
            t for t in self.blink_timestamps
            if now - t <= 60
        ]

        # ---------- Eye drowsiness ----------
        if ear < self.EAR_THRESHOLD:
            self.counter += 1
            if self.counter >= self.FRAME_THRESHOLD:
                return "DROWSY"
            return "BLINKING"
        else:
            return "AWAKE"

    def check_yawn(self, mar):
        now = time.time()

        if mar > self.MAR_THRESHOLD:
            if self.mouth_open_start is None:
                self.mouth_open_start = now
                self.yawn_in_progress = True
        else:
            if self.mouth_open_start:
                duration = now - self.mouth_open_start

                if (
                    duration >= self.YAWN_MIN_DURATION and
                    now - self.last_yawn_time >= self.YAWN_COOLDOWN
                ):
                    self.yawn_events.append(now)
                    self.last_yawn_time = now

            self.mouth_open_start = None
            self.yawn_in_progress = False

    def get_blink_rate(self):
        return len(self.blink_timestamps)

    def get_yawn_count(self):
        return len(self.yawn_events)
