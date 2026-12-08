"""
CareGuardian AI - Streamlit dashboard (Section 12).

Start the core monitor first, then from the project root:
    streamlit run ui/dashboard.py

Views: Live monitor | History and analytics | Settings and health.
The dashboard reads the SQLite database and the live status file written
by the core monitor; acknowledgements are written to the database and
the core monitor then turns the LEDs off.
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))))

from common.config import load_config, resolve, save_config  # noqa: E402
from storage import db as dbm                                 # noqa: E402

st.set_page_config(page_title="CareGuardian AI", page_icon="🩺",
                   layout="wide")
cfg = load_config()
STATUS_PATH = resolve(cfg["storage"]["status_path"])
PREVIEW_PATH = resolve(cfg["storage"]["preview_path"])
LED_NAMES = ["Water", "Food", "Nurse", "Urgent"]
LED_MODE = {0: "⚪ off", 1: "🔴 on", 2: "🟠 slow blink", 3: "🚨 fast blink"}
PRIORITY = {1: "🔴 P1", 2: "🟠 P2", 3: "🟡 P3"}


@st.cache_resource
def get_store():
    return dbm.EventStore(resolve(cfg["storage"]["db_path"]),
                          resolve(cfg["storage"]["fallback_csv"]))


def read_status():
    try:
        with open(STATUS_PATH, encoding="utf-8") as f:
            s = json.load(f)
        s["fresh"] = time.time() - s.get("time", 0) < 3
        return s
    except (OSError, ValueError):
        return {"fresh": False}


def ago(ts):
    if not ts:
        return ""
    return f"{int(time.time() - ts)} s ago"


store = get_store()
st.title("🩺 CareGuardian AI")
st.caption("Educational prototype - every alert is for human review. "
           "Not a certified medical device.")

tab_live, tab_hist, tab_set = st.tabs(
    ["Live monitor", "History and analytics", "Settings and health"])

# ======================= LIVE MONITOR =======================
with tab_live:
    @st.fragment(run_every=1)
    def live():
        s = read_status()
        if not s["fresh"]:
            st.error("Core monitor is not running. Start it with: "
                     "`python careguardian_core.py` "
                     "(or `--simulate` without hardware).")
            return
        for w in s.get("warnings", []):
            st.warning(w)

        sensor = s.get("sensor", {})
        act = s.get("actuators", {})
        c1, c2, c3, c4 = st.columns(4)
        dist = sensor.get("distance_cm")
        c1.metric("Distance", f"{dist:.1f} cm" if dist else "no echo")
        c2.metric("Presence in bed zone",
                  "Yes" if sensor.get("present") else "No")
        c3.metric("Change in 1 s (|Δd|)", f"{sensor.get('delta_cm', 0)} cm")
        c4.metric("Arduino", s["components"].get("arduino", "?")
                  + (" (simulator)" if s.get("simulate") else ""))

        left, right = st.columns([3, 2])
        with left:
            st.subheader("AI outputs")
            v = s.get("voice") or {}
            g = s.get("gesture") or {}
            p = s.get("pose") or {}
            st.markdown(
                f"**Voice:** {v.get('transcript') or '-'}  \n"
                f"→ intent **{v.get('intent', '-')}** "
                f"({v.get('confidence', '-')}) {ago(v.get('time'))}")
            st.markdown(
                f"**Gesture:** **{g.get('gesture', '-')}** "
                f"({g.get('probability', '-')}) {ago(g.get('time'))}")
            if p:
                st.markdown(
                    f"**Pose:** {p.get('posture')} | fall score "
                    f"**{p.get('fall_score')}** | still "
                    f"{p.get('inactive_seconds')} s | {p.get('fps')} fps")
            else:
                st.markdown("**Pose:** camera disabled")
            d = s.get("decision")
            if d:
                st.subheader("Latest decision")
                st.markdown(
                    f"**{d['decision']}** ({d.get('rule')}) - "
                    f"{d.get('message')}  \n"
                    f"source {d['source']} | priority "
                    f"{PRIORITY.get(d.get('priority'), '-')} | fused score "
                    f"{d.get('fused_score') or '-'} | command "
                    f"`{d.get('actuator_command') or '-'}`")
        with right:
            st.subheader("Actuators")
            leds = act.get("leds", [0, 0, 0, 0])
            for name, mode in zip(LED_NAMES, leds):
                st.markdown(f"LED {name}: {LED_MODE.get(mode, mode)}")
            st.markdown("Buzzer: " + ("🔊 on" if act.get("buzzer")
                                      else "off"))
            if os.path.exists(PREVIEW_PATH):
                st.image(PREVIEW_PATH, caption="Camera (not recorded)",
                         width="stretch")

        st.subheader("Active alerts")
        alerts = store.pending_alerts()
        if not alerts:
            st.success("No active alerts")
        for a in alerts:
            cols = st.columns([5, 1.3, 1.3])
            unverified = a["decision"] == "REQUEST_UNVERIFIED" or \
                not a["verified"]
            cols[0].markdown(
                f"{PRIORITY.get(a['priority'], '')} **{a['message']}** "
                f"- {a['source']} - {a['timestamp'][11:19]}"
                + (" - ⚠️ unverified" if unverified else ""))
            if cols[1].button("Acknowledge", key=f"ack{a['id']}"):
                store.acknowledge(a["id"], "acknowledged")
                st.rerun()
            if cols[2].button("False alarm", key=f"fa{a['id']}"):
                store.acknowledge(a["id"], "false_alarm")
                st.rerun()

    live()

# ======================= HISTORY & ANALYTICS =======================
with tab_hist:
    events = pd.DataFrame(store.query("SELECT * FROM events ORDER BY id "
                                      "DESC LIMIT 2000"))
    if events.empty:
        st.info("No events stored yet.")
    else:
        f1, f2, f3 = st.columns(3)
        src = f1.multiselect("Source", sorted(events["source"].unique()))
        dec = f2.multiselect("Decision", sorted(events["decision"].unique()))
        only_alerts = f3.checkbox("Alerts only", value=False)
        view = events
        if src:
            view = view[view["source"].isin(src)]
        if dec:
            view = view[view["decision"].isin(dec)]
        if only_alerts:
            view = view[view["decision"].isin(dbm.ALERT_DECISIONS)]
        st.dataframe(view, width="stretch", hide_index=True,
                     height=300)
        st.download_button("Export events (CSV)",
                           view.to_csv(index=False).encode(),
                           "events.csv", "text/csv")

        a1, a2 = st.columns(2)
        per_cat = pd.DataFrame(dbm.alerts_per_category_by_day(store))
        if not per_cat.empty:
            a1.plotly_chart(px.bar(per_cat, x="day", y="n", color="category",
                                   title="Alerts per category per day",
                                   labels={"n": "alerts"}),
                            width="stretch")
        ack = pd.DataFrame(dbm.mean_ack_time_by_day(store))
        if not ack.empty:
            ack["priority"] = ack["priority"].astype(str)
            a2.plotly_chart(px.line(ack, x="day", y="mean_ack_s",
                                    color="priority", markers=True,
                                    title="Mean time to acknowledge (s)"),
                            width="stretch")
        else:
            a2.info("No acknowledged alerts yet.")

        ratio = pd.DataFrame(dbm.confirmation_ratio(store))
        if not ratio.empty:
            long = ratio.melt(id_vars="source", var_name="type",
                              value_name="count")
            st.plotly_chart(px.bar(long, x="source", y="count", color="type",
                                   barmode="stack",
                                   title="Alert confirmation ratio by input "
                                         "source"),
                            width="stretch")

    st.subheader("Activity timeline")
    minutes = st.slider("Show last N minutes", 1, 120, 10)
    end = datetime.now()
    start = end - timedelta(minutes=minutes)
    tl = pd.DataFrame(dbm.activity_timeline(
        store, start.isoformat(timespec="milliseconds"),
        end.isoformat(timespec="milliseconds")))
    if tl.empty:
        st.info("No sensor readings in this period.")
    else:
        tl["timestamp"] = pd.to_datetime(tl["timestamp"])
        zmin, zmax = cfg["sensor"]["bed_zone_cm"]
        fig = px.line(tl, x="timestamp", y="distance_cm",
                      title="Distance and presence (shaded = bed zone)")
        fig.add_hrect(y0=zmin, y1=zmax, opacity=0.12, line_width=0)
        st.plotly_chart(fig, width="stretch")

# ======================= SETTINGS & HEALTH =======================
with tab_set:
    s = read_status()
    st.subheader("Component health")
    comps = s.get("components", {}) if s.get("fresh") else {}
    if not comps:
        st.warning("Core monitor not running.")
    for name, state in comps.items():
        ok = str(state).startswith(("online", "loaded"))
        st.markdown(f"{'🟢' if ok else '🔴'} **{name}**: {state}")
    if s.get("fresh"):
        st.caption(f"Serial port: {s.get('port')} | bridge stats: "
                   f"{s.get('bridge_stats')}")

    st.subheader("Settings")
    with st.form("settings"):
        port = st.text_input("Serial port", cfg["serial"]["port"])
        zmin, zmax = st.slider("Bed zone (cm)", 2, 300,
                               tuple(cfg["sensor"]["bed_zone_cm"]))
        th = cfg["thresholds"]
        t_int = st.slider("Voice intent threshold", 0.5, 1.0,
                          float(th["intent"]), 0.01)
        t_ges = st.slider("Gesture probability threshold", 0.5, 1.0,
                          float(th["gesture"]), 0.01)
        t_conf = st.slider("Confirmed fall threshold (R)", 0.3, 1.0,
                           float(th["fall_confirm"]), 0.01)
        t_sus = st.slider("Suspected fall threshold (R)", 0.2, 0.9,
                          float(th["fall_suspect"]), 0.01)
        t_in = st.number_input("Inactivity time (s)", 10.0, 3600.0,
                               float(th["inactivity_s"]))
        if st.form_submit_button("Save settings"):
            cfg["serial"]["port"] = port
            cfg["sensor"]["bed_zone_cm"] = [zmin, zmax]
            th.update({"intent": t_int, "gesture": t_ges,
                       "fall_confirm": t_conf, "fall_suspect": t_sus,
                       "inactivity_s": t_in})
            save_config(cfg)
            st.success("Saved to config.json - restart the core monitor "
                       "to apply.")
