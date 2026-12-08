"""
SQLite storage and analytics (Section 13).

Tables: sensor_readings, events, system_log. All timestamps are ISO-8601.
If a write fails (database locked / disk error), records are kept in
memory and appended to a fallback CSV file (Section 17).
"""
import csv
import os
import sqlite3
import threading
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS sensor_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    distance_cm REAL,
    is_valid INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    source TEXT NOT NULL,
    ai_label TEXT,
    ai_confidence REAL,
    distance_cm REAL,
    delta_cm REAL,
    fused_score REAL,
    decision TEXT NOT NULL,
    category TEXT,
    priority INTEGER,
    verified INTEGER,
    actuator_command TEXT,
    latency_ms INTEGER,
    message TEXT,
    ack_status TEXT DEFAULT 'pending',
    ack_timestamp TEXT,
    caregiver_feedback TEXT
);
CREATE TABLE IF NOT EXISTS system_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    component TEXT,
    level TEXT,
    message TEXT
);
CREATE INDEX IF NOT EXISTS idx_readings_ts ON sensor_readings(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp);
"""

EVENT_FIELDS = ["timestamp", "source", "ai_label", "ai_confidence",
                "distance_cm", "delta_cm", "fused_score", "decision",
                "category", "priority", "verified", "actuator_command",
                "latency_ms", "message"]


def iso(ts=None):
    dt = datetime.now() if ts is None else datetime.fromtimestamp(ts)
    return dt.isoformat(timespec="milliseconds")


class EventStore:
    def __init__(self, db_path, fallback_csv=None):
        self.db_path = db_path
        self.fallback_csv = fallback_csv or os.path.splitext(db_path)[0] \
            + "_fallback.csv"
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._readings = []                 # batched sensor readings
        self.write_failures = 0
        self._conn = sqlite3.connect(db_path, check_same_thread=False,
                                     timeout=5)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")   # dashboard can read
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ---------- writes ----------
    def _fallback(self, kind, row):
        self.write_failures += 1
        new = not os.path.exists(self.fallback_csv)
        with open(self.fallback_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["kind", "data"])
            w.writerow([kind, repr(row)])

    def add_reading(self, distance_cm, ts=None):
        valid = distance_cm is not None
        with self._lock:
            self._readings.append((iso(ts), distance_cm, int(valid)))
            if len(self._readings) >= 10:          # ~1 s at 10 Hz
                self._flush_readings()

    def flush(self):
        with self._lock:
            self._flush_readings()

    def _flush_readings(self):
        if not self._readings:
            return
        rows, self._readings = self._readings, []
        try:
            self._conn.executemany(
                "INSERT INTO sensor_readings (timestamp, distance_cm, "
                "is_valid) VALUES (?, ?, ?)", rows)
            self._conn.commit()
        except sqlite3.Error:
            for r in rows:
                self._fallback("reading", r)

    def log_event(self, decision):
        """decision: fusion Decision (or a dict with EVENT_FIELDS)."""
        d = decision.to_dict() if hasattr(decision, "to_dict") else decision
        row = [iso(d["timestamp"]) if isinstance(d["timestamp"], float)
               else d["timestamp"]]
        for k in EVENT_FIELDS[1:]:
            v = d.get(k)
            row.append(int(v) if isinstance(v, bool) else v)
        status = "pending" if d.get("alert") or \
            d.get("decision") == "REQUEST_UNVERIFIED" else "n/a"
        with self._lock:
            try:
                cur = self._conn.execute(
                    f"INSERT INTO events ({', '.join(EVENT_FIELDS)}, "
                    f"ack_status) VALUES "
                    f"({', '.join('?' * len(EVENT_FIELDS))}, ?)",
                    row + [status])
                self._conn.commit()
                return cur.lastrowid
            except sqlite3.Error:
                self._fallback("event", row)
                return None

    def acknowledge(self, event_id, feedback="acknowledged"):
        """feedback: 'acknowledged' or 'false_alarm'."""
        with self._lock:
            self._conn.execute(
                "UPDATE events SET ack_status = ?, ack_timestamp = ?, "
                "caregiver_feedback = ? WHERE id = ?",
                ("acknowledged", iso(), feedback, event_id))
            self._conn.commit()

    def log(self, component, level, message):
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO system_log (timestamp, component, level, "
                    "message) VALUES (?, ?, ?, ?)",
                    (iso(), component, level, message))
                self._conn.commit()
            except sqlite3.Error:
                self._fallback("log", (component, level, message))

    # ---------- reads ----------
    def query(self, sql, params=()):
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params)]

    def recent_events(self, limit=20):
        return self.query("SELECT * FROM events ORDER BY id DESC LIMIT ?",
                          (limit,))

    def pending_alerts(self):
        return self.query(
            "SELECT * FROM events WHERE ack_status = 'pending' "
            "ORDER BY priority, id")

    def acked_since(self, last_id):
        """Events acknowledged (e.g. from the dashboard) - for the core."""
        return self.query(
            "SELECT id, category, decision FROM events WHERE id > ? AND "
            "ack_status = 'acknowledged' ORDER BY id", (last_id,))

    def count_decisions(self):
        return self.query("SELECT COUNT(*) AS n FROM events")[0]["n"]

    def close(self):
        self.flush()
        with self._lock:
            self._conn.close()


# ---------- analytics (used by the dashboard and the report) ----------
ALERT_DECISIONS = ("REQUEST", "URGENT", "CONFIRMED_FALL", "SUSPECTED_FALL",
                   "INACTIVITY")


def alerts_per_category_by_day(store):
    q = ",".join("?" * len(ALERT_DECISIONS))
    return store.query(
        f"SELECT substr(timestamp, 1, 10) AS day, category, COUNT(*) AS n "
        f"FROM events WHERE decision IN ({q}) GROUP BY day, category "
        f"ORDER BY day", ALERT_DECISIONS)


def mean_ack_time_by_day(store):
    return store.query(
        "SELECT substr(timestamp, 1, 10) AS day, priority, "
        "AVG((julianday(ack_timestamp) - julianday(timestamp)) * 86400.0) "
        "AS mean_ack_s, COUNT(*) AS n FROM events "
        "WHERE ack_timestamp IS NOT NULL GROUP BY day, priority "
        "ORDER BY day, priority")


def confirmation_ratio(store):
    """Confirmed vs suspected vs caregiver-marked false alarms, by source."""
    return store.query(
        "SELECT source, "
        "SUM(CASE WHEN decision IN ('REQUEST','URGENT','CONFIRMED_FALL',"
        "'INACTIVITY') AND COALESCE(caregiver_feedback,'') != 'false_alarm' "
        "THEN 1 ELSE 0 END) AS confirmed, "
        "SUM(CASE WHEN decision IN ('SUSPECTED_FALL','REQUEST_UNVERIFIED') "
        "AND COALESCE(caregiver_feedback,'') != 'false_alarm' "
        "THEN 1 ELSE 0 END) AS suspected, "
        "SUM(CASE WHEN caregiver_feedback = 'false_alarm' THEN 1 ELSE 0 END) "
        "AS false_alarm "
        "FROM events GROUP BY source")


def activity_timeline(store, start_iso, end_iso):
    return store.query(
        "SELECT timestamp, distance_cm, is_valid FROM sensor_readings "
        "WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp",
        (start_iso, end_iso))


def export_csv(store, table, path):
    rows = store.query(f"SELECT * FROM {table}")
    if not rows:
        return 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return len(rows)
