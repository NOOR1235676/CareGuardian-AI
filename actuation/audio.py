"""
Offline audio acknowledgement with pyttsx3 (FR-10).

pyttsx3 must run in a single thread, so messages are queued and spoken by
one background worker. If pyttsx3 or a speaker is not available, the
messages are only printed.
"""
import queue
import threading

MESSAGES = {
    "water": "Water request received. Help is on the way.",
    "food": "Food request received. Help is on the way.",
    "nurse": "The nurse has been called.",
    "urgent": "Emergency alert sent. Help is coming.",
    "fall": "Possible fall detected. A caregiver has been alerted.",
    "inactivity": "Are you okay? A caregiver has been informed.",
    "confirm": "Please repeat your request to confirm.",
    "repeat": "Sorry, I did not understand. Please repeat.",
}


class AudioAnnouncer:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.available = False
        self._q = queue.Queue()
        if enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def say(self, key_or_text):
        text = MESSAGES.get(key_or_text, key_or_text)
        print("[audio]", text)
        if self.enabled:
            self._q.put(text)

    def _worker(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            self.available = True
        except Exception as e:                # no driver / no speaker
            print("[audio] text-to-speech not available:", e)
            return
        while True:
            text = self._q.get()
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print("[audio] error:", e)
