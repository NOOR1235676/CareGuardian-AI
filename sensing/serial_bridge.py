"""
CareGuardian AI - Arduino serial bridge.

Protocol (115200 baud, newline-terminated):
  Arduino -> PC : D,<cm>,<millis> | E,NO_ECHO | OK | K,<cmd>
                  E,BAD_CMD | READY
  PC -> Arduino : L,<1-4>,<0-3> | B,<0|1> | A,0 | P

Self-test from the project root:  python -m sensing.serial_bridge
"""
import os
import re
import threading
import time
from collections import deque

import serial
from serial.tools import list_ports

DIST_RE = re.compile(r"^D,(\d+(?:\.\d+)?),(\d+)$")
CMD_RE = re.compile(r"^(L,[1-4],[0-3]|B,[01]|A,0|P)$")

HEARTBEAT_INTERVAL = 2.0   # seconds between P heartbeats
OFFLINE_TIMEOUT = 2.0      # no valid line for this long -> offline
RECONNECT_INTERVAL = 1.0   # wait after a failed open/sync attempt
PORT_POLL_INTERVAL = 0.5   # how often to check if the port is back
PORT_SETTLE = 1.0          # let Windows finish setting up a new port
BOOT_WAIT = 1.5            # UNO bootloader time after the port opens
SYNC_TIMEOUT = 4.0         # max wait for a fresh OK after BOOT_WAIT
FALLBACK_PING = 2.0        # ping even if no fresh sketch line was seen
SKETCH_LINES = ("E,NO_ECHO", "READY", "OK", "E,BAD_CMD")


class ArduinoBridge:
    def __init__(self, port="COM4", baud=115200):
        self.port = port
        self.baud = baud
        self.ser = None
        self.write_lock = threading.Lock()
        # (pc_time, distance_cm or None, arduino_millis or None)
        self.readings = deque(maxlen=600)
        self.last_valid = 0.0
        self.stats = {
            "distance": 0,
            "no_echo": 0,
            "ack": 0,
            "bad_cmd": 0,
            "malformed": 0,
            "disconnects": 0,
        }
        # optional callback(distance_cm or None, arduino_millis or None)
        self.on_reading = None
        # optional callback() after every (re)connect, e.g. to resend
        # the LED state that was lost when the UNO reset
        self.on_connect = None
        self._stop = threading.Event()
        self._thread = None

    # ---------- public API ----------
    @property
    def online(self):
        if self.ser is None:
            return False
        return (time.time() - self.last_valid) < OFFLINE_TIMEOUT

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._close(count=False)

    def send(self, cmd):
        """Send a validated command. Returns True if written."""
        if not CMD_RE.match(cmd):
            raise ValueError("Invalid command: " + repr(cmd))
        ser = self.ser
        if ser is None:
            return False
        try:
            with self.write_lock:
                ser.write((cmd + "\n").encode("ascii"))
            return True
        except (serial.SerialException, OSError):
            self._close()
            return False

    # ---------- internals ----------
    def _connect(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.2)
        except (serial.SerialException, OSError) as e:
            print("[bridge] cannot open", self.port, "-", e)
            return False

        time.sleep(BOOT_WAIT)      # UNO resets when the port opens
        ser.reset_input_buffer()   # drop stale data from the driver

        # Sync. Do NOT send anything while the bootloader may still be
        # running (bytes sent to it can keep it from starting the
        # sketch). First wait for a fresh line from our sketch, then
        # ping with P and wait for OK.
        start = time.time()
        deadline = start + SYNC_TIMEOUT
        sketch_seen = False
        last_ping = 0.0
        got = []                   # first lines received (for debugging)
        n_lines = 0
        while time.time() < deadline:
            now = time.time()
            may_ping = sketch_seen or now - start >= FALLBACK_PING
            if may_ping and now - last_ping >= 1.0:
                ser.write(b"P\n")
                last_ping = now
            raw = ser.readline()
            if not raw:
                continue
            n_lines += 1
            if len(got) < 5:
                got.append(raw)
            line = raw.decode("ascii", errors="replace").strip()
            if DIST_RE.match(line) or line in SKETCH_LINES:
                sketch_seen = True
            if line == "OK":
                ser.reset_input_buffer()
                self.ser = ser
                self.last_valid = time.time()
                print("[bridge] connected to", self.port)
                if self.on_connect:
                    try:
                        self.on_connect()
                    except Exception as e:
                        print("[bridge] on_connect error:", e)
                return True

        ser.close()
        print("[bridge] no heartbeat reply from Arduino")
        print("[bridge]   lines received during sync:", n_lines)
        print("[bridge]   first lines:", got)
        return False

    def _close(self, count=True):
        ser, self.ser = self.ser, None
        if ser is not None:
            if count:
                self.stats["disconnects"] += 1
                print("[bridge] HARDWARE OFFLINE")
            try:
                ser.close()
            except Exception:
                pass

    def _port_present(self):
        """True if the serial port currently exists on this PC."""
        if os.name != "nt":
            return os.path.exists(self.port)
        names = [p.device.upper() for p in list_ports.comports()]
        return self.port.upper() in names

    def _run(self):
        last_hb = 0.0
        waiting_msg_shown = False
        while not self._stop.is_set():
            ser = self.ser
            if ser is None:
                # Cheap check first: only try to open once the port exists
                if not self._port_present():
                    if not waiting_msg_shown:
                        print("[bridge] waiting for", self.port, "...")
                        waiting_msg_shown = True
                    self._stop.wait(PORT_POLL_INTERVAL)
                    continue
                if waiting_msg_shown:
                    # Port just came back (cable plugged in): let
                    # Windows finish setting it up before opening.
                    waiting_msg_shown = False
                    self._stop.wait(PORT_SETTLE)
                if not self._connect():
                    self._stop.wait(RECONNECT_INTERVAL)
                continue

            now = time.time()
            if now - last_hb >= HEARTBEAT_INTERVAL:
                self.send("P")
                last_hb = now

            if self.ser is None:
                continue           # heartbeat write found the port gone

            try:
                raw = ser.readline()
            except (serial.SerialException, OSError) as e:
                if self.ser is not None:
                    print("[bridge] serial error:", e)
                    self._close()
                continue

            if raw:
                line = raw.decode("ascii", errors="replace").strip()
                self._handle(line)

            silent_for = time.time() - self.last_valid
            if self.ser is not None and silent_for > OFFLINE_TIMEOUT:
                print("[bridge] no data for 2 s")
                self._close()

    def _handle(self, line):
        now = time.time()
        m = DIST_RE.match(line)
        if m:
            cm = float(m.group(1))
            ms = int(m.group(2))
            self.readings.append((now, cm, ms))
            self.stats["distance"] += 1
            self.last_valid = now
            if self.on_reading:
                self.on_reading(cm, ms)
        elif line == "E,NO_ECHO":
            self.readings.append((now, None, None))
            self.stats["no_echo"] += 1
            self.last_valid = now
            if self.on_reading:
                self.on_reading(None, None)
        elif line == "OK":
            self.last_valid = now
        elif line.startswith("K,"):
            self.stats["ack"] += 1
            self.last_valid = now
        elif line == "E,BAD_CMD":
            self.stats["bad_cmd"] += 1
            self.last_valid = now
        elif line == "READY":
            print("[bridge] Arduino restarted (READY)")
            self.last_valid = now
        else:
            self.stats["malformed"] += 1


# ---------- quick self-test ----------
def self_test():
    bridge = ArduinoBridge("COM4")
    bridge.start()
    try:
        t_wait = time.time()
        while not bridge.online and time.time() - t_wait < 15:
            time.sleep(0.1)
        if not bridge.online:
            print("Arduino not reachable. Check cable, port,")
            print("and close the Arduino IDE Serial Monitor.")
            return

        before = bridge.stats["distance"] + bridge.stats["no_echo"]
        t0 = time.time()
        for cmd, wait in [("L,1,3", 3), ("L,1,2", 3), ("A,0", 1)]:
            ok = bridge.send(cmd)
            print("->", cmd, "sent" if ok else "FAILED")
            time.sleep(wait)

        elapsed = time.time() - t0
        after = bridge.stats["distance"] + bridge.stats["no_echo"]
        n = after - before
        rate = n / elapsed
        print()
        print("Readings:", n, "in", round(elapsed, 1), "s")
        print("Rate:", round(rate, 1), "per second (target ~10)")
        print("Stats:", bridge.stats)
    finally:
        bridge.stop()


if __name__ == "__main__":
    self_test()
