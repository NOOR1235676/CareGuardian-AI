"""
Hardware check after wiring (TC-01, TC-02).

Run from the project root (Serial Monitor closed):
    python -m tests.hw_sensor_led_check

1. Shows live distance for 10 s - move your hand in front of the sensor.
2. Tests every LED (on, slow blink, fast blink, off) and the buzzer.
3. Prints the reading rate and the command acknowledgement time.
"""
import statistics
import time

from common.config import load_config
from sensing.serial_bridge import ArduinoBridge

LED_NAMES = ["Water (D2)", "Food (D3)", "Nurse (D4)", "Urgent (D5)"]


def main():
    cfg = load_config()
    bridge = ArduinoBridge(cfg["serial"]["port"], cfg["serial"]["baud"])
    last = {"cm": None}
    bridge.on_reading = lambda cm, ms: last.update(cm=cm)
    bridge.start()
    t0 = time.time()
    while not bridge.online and time.time() - t0 < 15:
        time.sleep(0.1)
    if not bridge.online:
        raise SystemExit("Arduino not reachable.")

    try:
        print("\n1) SENSOR - move your hand in front of the sensor (10 s)")
        n0 = bridge.stats["distance"] + bridge.stats["no_echo"]
        e0 = bridge.stats["no_echo"]
        t0 = time.time()
        while time.time() - t0 < 10:
            cm = last["cm"]
            bar = "#" * int(min(cm, 200) / 4) if cm else ""
            txt = f"{cm:6.1f} cm" if cm else "  no echo"
            print(f"\r   {txt} {bar:<50}", end="", flush=True)
            time.sleep(0.1)
        n = bridge.stats["distance"] + bridge.stats["no_echo"] - n0
        bad = bridge.stats["no_echo"] - e0
        print(f"\n   readings: {n / 10:.1f} per second (target >= 10), "
              f"invalid: {bad}")

        print("\n2) LEDS AND BUZZER - watch the breadboard")
        acks = []
        for i, name in enumerate(LED_NAMES, start=1):
            for mode, label in [(1, "ON"), (2, "SLOW BLINK"),
                                (3, "FAST BLINK"), (0, "OFF")]:
                a0 = bridge.stats["ack"]
                t_send = time.time()
                bridge.send(f"L,{i},{mode}")
                while bridge.stats["ack"] == a0 and \
                        time.time() - t_send < 1:
                    time.sleep(0.002)
                acks.append((time.time() - t_send) * 1000)
                print(f"   LED {name}: {label}")
                time.sleep(1.5 if mode else 0.3)
        print("   BUZZER on (1 s)")
        bridge.send("B,1")
        time.sleep(1)
        bridge.send("A,0")
        print(f"\n   command -> acknowledgement: median "
              f"{statistics.median(acks):.0f} ms, max {max(acks):.0f} ms "
              f"(target <= 200 ms, TC-02)")
    finally:
        bridge.send("A,0")
        bridge.stop()


if __name__ == "__main__":
    main()
