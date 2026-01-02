class DrowsinessDetector:
    def __init__(self, ear_threshold=0.25, frame_threshold=20):
        self.EAR_THRESHOLD = ear_threshold
        self.FRAME_THRESHOLD = frame_threshold
        self.counter = 0
        self.alarm_on = False

    def check_drowsiness(self, ear):
        if ear < self.EAR_THRESHOLD:
            self.counter += 1
            if self.counter >= self.FRAME_THRESHOLD:
                return "DROWSY"
            return "BLINKING"
        else:
            return "AWAKE"
