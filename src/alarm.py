import pygame
import threading

pygame.mixer.init()

def play_alarm(sound_path):
    pygame.mixer.music.load(sound_path)
    pygame.mixer.music.play(-1)   # 🔁 loop until stopped

def stop_alarm():
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

def start_alarm(sound_path):
    if not pygame.mixer.music.get_busy():
        threading.Thread(
            target=play_alarm,
            args=(sound_path,),
            daemon=True
        ).start()
