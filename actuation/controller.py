"""
Actuation: keeps track of active alerts and drives the Arduino LEDs and
buzzer through the serial bridge.

Several alerts can share LED 4 (urgent, fall, inactivity), so the LED
always shows the most severe active alert:  fast blink > on > slow blink.
After a reconnect the UNO has reset and lost its LED state, so resync()
sends the whole state again.
"""
import threading

# severity order of LED modes (higher wins)
MODE_RANK = {0: 0, 2: 1, 1: 2, 3: 3}


class ActuatorController:
    def __init__(self, bridge):
        self.bridge = bridge
        self._lock = threading.Lock()
        self._alerts = {}          # event_id -> (led, mode, buzzer)
        self._sent_led = [None, None, None, None]
        self._sent_buzzer = None

    def desired(self):
        leds = [0, 0, 0, 0]
        buzzer = 0
        for led, mode, buzz in self._alerts.values():
            if led and MODE_RANK[mode] > MODE_RANK[leds[led - 1]]:
                leds[led - 1] = mode
            if buzz:
                buzzer = 1
        return leds, buzzer

    def state(self):
        with self._lock:
            leds, buzzer = self.desired()
        return {"leds": leds, "buzzer": buzzer,
                "active_alerts": len(self._alerts)}

    def activate(self, event_id, led, mode, buzzer=False):
        with self._lock:
            self._alerts[event_id] = (led, mode, bool(buzzer))
            self._apply()

    def clear(self, event_id):
        with self._lock:
            self._alerts.pop(event_id, None)
            self._apply()

    def clear_all(self):
        with self._lock:
            self._alerts.clear()
            self.bridge.send("A,0")
            self._sent_led = [0, 0, 0, 0]
            self._sent_buzzer = 0

    def resync(self):
        """Resend everything (call after the Arduino reconnects)."""
        with self._lock:
            self._sent_led = [None, None, None, None]
            self._sent_buzzer = None
            self._apply()

    def _apply(self):
        leds, buzzer = self.desired()
        for i, mode in enumerate(leds):
            if self._sent_led[i] != mode:
                if self.bridge.send(f"L,{i + 1},{mode}"):
                    self._sent_led[i] = mode
        if self._sent_buzzer != buzzer:
            if self.bridge.send(f"B,{buzzer}"):
                self._sent_buzzer = buzzer
