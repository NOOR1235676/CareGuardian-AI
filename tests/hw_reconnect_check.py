"""
CareGuardian AI - reconnect test (TC-07 / NFR-07).

Run from the project root:  python -m tests.hw_reconnect_check

Run it, unplug the Arduino USB cable for ~5 s, plug it back
into the SAME USB slot, and watch the status lines.
Target: back online within 5 s of plugging in.
"""
import time

from serial.tools import list_ports

from sensing.serial_bridge import ArduinoBridge

PORT = "COM4"
RUN_SECONDS = 45
TARGET_S = 5.0


def port_present():
    names = [p.device.upper() for p in list_ports.comports()]
    return PORT.upper() in names


def main():
    bridge = ArduinoBridge(PORT)
    bridge.start()
    print("Running for", RUN_SECONDS, "s.")
    print("Unplug the cable for ~5 s, then plug it back in.")
    print()

    t0 = time.time()
    was_online = None
    was_present = True
    plugged_at = None
    results = []
    last_print = t0
    last_count = 0
    try:
        while time.time() - t0 < RUN_SECONDS:
            time.sleep(0.1)
            now = time.time()
            t = now - t0
            online = bridge.online
            present = port_present()

            if was_present and not present:
                print(f"[{t:5.1f}s] cable UNPLUGGED")
            if not was_present and present:
                plugged_at = now
                print(f"[{t:5.1f}s] cable PLUGGED IN")
            was_present = present

            if was_online is True and not online:
                print(f"[{t:5.1f}s] *** went OFFLINE ***")
            if was_online is False and online:
                if plugged_at:
                    took = now - plugged_at
                    ok = "PASS" if took <= TARGET_S else "FAIL"
                    results.append(took)
                    print(f"[{t:5.1f}s] *** back ONLINE {took:.1f} s"
                          f" after plug-in -> {ok} ***")
                    plugged_at = None
                else:
                    print(f"[{t:5.1f}s] *** ONLINE ***")
            was_online = online

            if now - last_print >= 1.0:
                count = bridge.stats["distance"] + bridge.stats["no_echo"]
                per_sec = count - last_count
                last_count = count
                last_print = now
                state = "ONLINE " if online else "OFFLINE"
                print(f"[{t:5.1f}s] {state}  readings/s: {per_sec:>2}")
    finally:
        bridge.stop()
        print()
        print("Final stats:", bridge.stats)
        for took in results:
            ok = "PASS" if took <= TARGET_S else "FAIL"
            print(f"Reconnect time: {took:.1f} s (target <= 5 s) {ok}")


if __name__ == "__main__":
    main()
