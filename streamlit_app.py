import io
import json
import os
import random
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# Add project root to sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Ensure backend/.env is loaded before importing backend services
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT_DIR, "backend", ".env"))

# Bridge Streamlit Community Cloud st.secrets into os.environ for backend.config / twilio_service
try:
    def _export_secret_map(mapping):
        for _sec_k, _sec_v in mapping.items():
            if isinstance(_sec_v, dict):
                _export_secret_map(_sec_v)
            elif isinstance(_sec_v, (str, int, float, bool)):
                os.environ.setdefault(str(_sec_k), str(_sec_v))
    _export_secret_map(st.secrets)
except Exception:
    pass

GPS_COMPONENT_DIR = os.path.join(ROOT_DIR, "streamlit_gps_component")
hardware_gps_bridge = components.declare_component("hardware_gps_bridge", path=GPS_COMPONENT_DIR)

st.set_page_config(
    page_title="AI-QTriage | Multimodal Injury Research Prototype",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #34d399, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-bottom: 1.2rem;
    }
    .disclaimer-box {
        background-color: rgba(120, 53, 15, 0.2);
        border: 1px solid #92400e;
        color: #fcd34d;
        padding: 0.75rem 1rem;
        border-radius: 0.6rem;
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }
    .footer-box {
        margin-top: 2.5rem;
        padding: 1rem;
        border-top: 1px solid #1e293b;
        text-align: center;
        color: #94a3b8;
        font-size: 0.85rem;
        line-height: 1.6;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Geolocation & Reverse Geocoding Helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def reverse_geocode_coords(lat: float, lon: float) -> str:
    """Resolve physical address from GPS coordinates via OpenStreetMap Nominatim API."""
    try:
        import urllib.request
        url = f"https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={float(lat):.5f}&lon={float(lon):.5f}"
        req = urllib.request.Request(url, headers={"User-Agent": "AI-QTriage-App/1.0"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            addr = data.get("address", {})
            city = addr.get("city") or addr.get("town") or addr.get("suburb") or addr.get("county") or ""
            state = addr.get("state", "")
            country = addr.get("country", "")
            road = addr.get("road") or addr.get("neighbourhood") or ""
            parts = [p for p in [road, city, state, country] if p]
            if parts:
                return ", ".join(parts)
    except Exception:
        pass
    return f"{float(lat):.4f}, {float(lon):.4f}"


@st.cache_data(ttl=300)
def fetch_live_network_location():
    """Fallback IP geolocation when browser GPS is unavailable."""
    try:
        import urllib.request
        req = urllib.request.Request("http://ip-api.com/json/", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "success":
                lat = float(data["lat"])
                lon = float(data["lon"])
                city = data.get("city", "")
                region = data.get("regionName", "")
                country = data.get("country", "")
                addr_str = ", ".join([p for p in (city, region, country) if p])
                return lat, lon, addr_str
    except Exception:
        pass
    return 12.9716, 77.5946, "Bengaluru, Karnataka, India"


def render_gps_selector(key_prefix: str = "main"):
    """Shared GPS capture & map component synced to session state."""
    gps_enable = st.checkbox(
        "Attach Incident GPS Coordinates (Browser Chip / Manual)",
        value=True,
        key=f"{key_prefix}_gps_enable",
    )
    if not gps_enable:
        st.session_state["sos_user_location"] = {
            "latitude": None,
            "longitude": None,
            "location_label": "GPS Disabled by User",
            "maps_url": None,
            "source": "disabled",
        }
        return None

    gps_val = hardware_gps_bridge(key=f"{key_prefix}_hw_gps_bridge", default=None)
    if gps_val and isinstance(gps_val, dict):
        h_lat = gps_val.get("lat")
        h_lon = gps_val.get("lon")
        h_ts = gps_val.get("timestamp")
        if h_lat is not None and h_lon is not None and h_ts is not None:
            if h_ts != st.session_state.get("last_hw_gps_ts") or "gps_lat" not in st.session_state:
                st.session_state["last_hw_gps_ts"] = h_ts
                st.session_state["gps_lat"] = float(h_lat)
                st.session_state["gps_lon"] = float(h_lon)
                st.session_state["incident_address"] = reverse_geocode_coords(h_lat, h_lon)
                st.rerun()

    if "gps_lat" not in st.session_state or "gps_lon" not in st.session_state:
        live_lat, live_lon, addr = fetch_live_network_location()
        st.session_state["gps_lat"] = live_lat
        st.session_state["gps_lon"] = live_lon
        st.session_state["incident_address"] = addr

    def _fetch_live_cb():
        live_lat, live_lon, _ = fetch_live_network_location()
        st.session_state["gps_lat"] = live_lat
        st.session_state["gps_lon"] = live_lon
        st.session_state["incident_address"] = reverse_geocode_coords(live_lat, live_lon)

    def _update_addr_cb():
        lat_v = st.session_state.get("gps_lat", 12.9716)
        lon_v = st.session_state.get("gps_lon", 77.5946)
        st.session_state["incident_address"] = reverse_geocode_coords(lat_v, lon_v)

    col_lat, col_lon = st.columns(2)
    with col_lat:
        gps_lat = st.number_input(
            "GPS Latitude",
            value=float(st.session_state["gps_lat"]),
            format="%.5f",
            key=f"{key_prefix}_lat_input",
            on_change=lambda: st.session_state.update(
                {"gps_lat": st.session_state[f"{key_prefix}_lat_input"]}
            ) or _update_addr_cb(),
        )
        st.session_state["gps_lat"] = float(gps_lat)
    with col_lon:
        gps_lon = st.number_input(
            "GPS Longitude",
            value=float(st.session_state["gps_lon"]),
            format="%.5f",
            key=f"{key_prefix}_lon_input",
            on_change=lambda: st.session_state.update(
                {"gps_lon": st.session_state[f"{key_prefix}_lon_input"]}
            ) or _update_addr_cb(),
        )
        st.session_state["gps_lon"] = float(gps_lon)

    col_addr, col_btn = st.columns([3, 1])
    with col_addr:
        incident_address = st.text_input(
            "Incident Address / Location Label",
            value=str(st.session_state.get("incident_address", "")),
            key=f"{key_prefix}_addr_input",
        )
        st.session_state["incident_address"] = incident_address
    with col_btn:
        st.write("")
        st.write("")
        st.button("Detect Network GPS", on_click=_fetch_live_cb, key=f"{key_prefix}_net_gps")

    maps_url = f"https://maps.google.com/?q={gps_lat:.5f},{gps_lon:.5f}"
    st.markdown(f"📍 **Active GPS Pin:** [{incident_address} ({gps_lat:.5f}, {gps_lon:.5f})]({maps_url})")
    st.map(pd.DataFrame({"lat": [gps_lat], "lon": [gps_lon]}), zoom=12, height=150)

    geo_payload = {
        "latitude": float(gps_lat),
        "longitude": float(gps_lon),
        "accuracy_m": 25.0,
        "location_label": f"{incident_address} ({gps_lat:.5f}, {gps_lon:.5f})" if incident_address else f"{gps_lat:.5f}, {gps_lon:.5f}",
        "maps_url": maps_url,
        "source": "streamlit_gps",
    }
    st.session_state["sos_user_location"] = geo_payload
    return geo_payload


# ---------------------------------------------------------------------------
# Backend Integration Helpers
# ---------------------------------------------------------------------------
def get_db_safe():
    """Return MongoDB handle or (None, diagnostic_error_message)."""
    try:
        from backend.config import settings
        if os.environ.get("MONGODB_URI") and settings.mongodb_uri != os.environ["MONGODB_URI"]:
            settings.mongodb_uri = os.environ["MONGODB_URI"]
        if os.environ.get("MONGODB_DATABASE") and settings.mongodb_database != os.environ["MONGODB_DATABASE"]:
            settings.mongodb_database = os.environ["MONGODB_DATABASE"]
        if st.session_state.get("use_cloud_memory_db"):
            os.environ["ALLOW_MOCK_DB"] = "1"
        from backend.database.connection import get_database
        return get_database(), None
    except Exception as exc:
        from urllib.parse import urlparse
        from backend.config import settings
        parsed = urlparse(settings.mongodb_uri or "")
        host = parsed.hostname or "unknown"
        cause = repr(exc.__cause__) if exc.__cause__ else str(exc)
        if host in ("localhost", "127.0.0.1"):
            hint = (
                f"Configured MongoDB host is `{host}` (`MONGODB_URI` is not set in Streamlit Cloud Secrets). "
                "Add `MONGODB_URI = \"mongodb+srv://...\"` under **Manage app → Settings → Secrets**."
            )
        else:
            hint = (
                f"Cannot reach MongoDB host `{host}` ({cause[:180]}). "
                "Verify `MONGODB_URI` in Streamlit Secrets and allow `0.0.0.0/0` in MongoDB Atlas → Network Access."
            )
        return None, hint


def render_db_error_card(db_err: str, key: str):
    """Show exact MongoDB failure hint plus temporary in-memory session fallback toggle."""
    st.error(f"Database connection error: {db_err}")
    if st.button("Continue with Temporary In-Memory Session DB (Demo Fallback)", key=f"mem_db_{key}"):
        st.session_state["use_cloud_memory_db"] = True
        st.rerun()


def resolve_artifact_path(url_or_path: str | None) -> str | None:
    """Resolve `/uploads/<file>` or relative path to an existing local file path."""
    if not url_or_path:
        return None
    if os.path.exists(url_or_path):
        return url_or_path
    if str(url_or_path).startswith("/uploads/"):
        from backend.main import UPLOAD_DIR
        candidate = os.path.join(UPLOAD_DIR, os.path.basename(url_or_path))
        if os.path.exists(candidate):
            return candidate
    rel_candidate = os.path.join(ROOT_DIR, str(url_or_path).lstrip("/"))
    if os.path.exists(rel_candidate):
        return rel_candidate
    return None


def map_questionnaire_to_canonical(
    location: str,
    mechanism_label: str,
    pain_level: int,
    bleeding_label: str,
    depth_label: str,
    weight_label: str,
    movement_label: str,
    crack_pop: bool,
    debris: bool,
    numbness: bool,
    tetanus: str,
) -> dict:
    """Convert readable UI labels into canonical values expected by MultimodalFeatureFusion."""
    mech_lower = mechanism_label.lower()
    if "sharp" in mech_lower or "cut" in mech_lower:
        cause = "sharp_object"
    elif "fall" in mech_lower:
        cause = "fall"
    elif "impact" in mech_lower or "blunt" in mech_lower:
        cause = "direct_impact"
    elif "twist" in mech_lower or "sport" in mech_lower or "sprain" in mech_lower:
        cause = "sports"
    else:
        cause = "other"

    bleed_lower = bleeding_label.lower()
    if "severe" in bleed_lower:
        bleeding = "heavy"
    elif "active" in bleed_lower or "moderate" in bleed_lower:
        bleeding = "yes"
    elif "controlled" in bleed_lower or "surface" in bleed_lower:
        bleeding = "mild"
    else:
        bleeding = "no"

    wb_lower = weight_label.lower()
    if "no," in wb_lower or "unable" in wb_lower:
        weight_bearing = "no"
    elif "partial" in wb_lower:
        weight_bearing = "partial"
    else:
        weight_bearing = "yes"

    mov_lower = movement_label.lower()
    if "severe" in mov_lower or "inability" in mov_lower:
        movement = "severe"
    elif "moderate" in mov_lower or "mild" in mov_lower:
        movement = "limited"
    else:
        movement = "none"

    return {
        "location": location,
        "cause": cause,
        "injury_mechanism_label": mechanism_label,
        "direct_impact": "yes" if ("impact" in mech_lower or "blunt" in mech_lower or "fall" in mech_lower) else "no",
        "pain_level": int(pain_level),
        "bleeding": bleeding,
        "bleeding_label": bleeding_label,
        "wound_depth": depth_label,
        "weight_bearing": weight_bearing,
        "weight_bearing_label": weight_label,
        "movement": movement,
        "movement_label": movement_label,
        "crack_pop": "yes" if crack_pop else "no",
        "foreign_debris": "yes" if debris else "no",
        "numbness": "yes" if numbness else "no",
        "tetanus_status": tetanus,
    }


def compute_live_vqc_qubit_details(case_data: dict) -> dict | None:
    """Compute real 4-qubit Pauli-Z expectations and probabilities from VQCClassifier."""
    try:
        from ml.classifiers.vqc_classifier import VQCClassifier
        from ml.fusion.feature_fusion import MultimodalFeatureFusion
        from ml.models.canonical_paths import VQC_DIR

        vqc = VQCClassifier(VQC_DIR)
        fusion = MultimodalFeatureFusion()
        _, vec, _ = fusion.fuse_features(
            {
                "vision_analysis": {
                    "classification": (case_data.get("visible_injury") or {}).get("classification"),
                    "segmentation": {
                        "affected_ratio": (case_data.get("visible_injury") or {}).get("affected_ratio"),
                        "segmentation_reliable": bool((case_data.get("visible_injury") or {}).get("segmentation_reliable", False)),
                    },
                } if case_data.get("visible_injury") else {},
                "questionnaire": case_data.get("questionnaire") or {},
                "sensor_summary": case_data.get("sensor_summary") if case_data.get("sensor_available") else {},
            }
        )
        x_in = np.asarray(vec, dtype=np.float64).reshape(1, -1)
        x_scaled = vqc.scaler.transform(x_in)
        x_pca = np.clip(vqc.pca.transform(x_scaled)[0], -3.0, 3.0)
        pauli_z = [float(v) for v in vqc.circuit(vqc.q_weights, x_pca)]
        pred_idx, probs = vqc.predict(vec)
        return {
            "pauli_z": pauli_z,
            "pca": [float(v) for v in x_pca],
            "probs": [float(p) for p in probs],
            "pred_class": ["LOW", "MODERATE", "HIGH"][int(pred_idx)],
            "circuit": vqc.circuit_spec(),
        }
    except Exception:
        return None


def parse_uploaded_sensor_csv(uploaded_file):
    """Run real 50 Hz sensor processor if full IMU schema matches, or summarize peak-G CSV gracefully."""
    uploaded_file.seek(0)
    raw_bytes = uploaded_file.read()
    suffix = ".json" if uploaded_file.name.lower().endswith(".json") else ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        from ml.sensor.sensor_processor import process_sensor_data
        summary = process_sensor_data(tmp_path)
        df = pd.read_json(io.BytesIO(raw_bytes)) if suffix == ".json" else pd.read_csv(io.BytesIO(raw_bytes))
        cols_lower = {str(c).strip().lower(): c for c in df.columns}
        ax_c = cols_lower.get("accelerometer_x") or cols_lower.get("accel_x")
        ay_c = cols_lower.get("accelerometer_y") or cols_lower.get("accel_y")
        az_c = cols_lower.get("accelerometer_z") or cols_lower.get("accel_z")
        t_c = cols_lower.get("timestamp")
        chart_df = None
        if ax_c and ay_c and az_c:
            mag_g = np.sqrt(df[ax_c].values ** 2 + df[ay_c].values ** 2 + df[az_c].values ** 2) / 9.80665
            t_vals = pd.to_numeric(df[t_c], errors="coerce").fillna(0).values if t_c else np.arange(len(mag_g)) / 50.0
            t_rel = t_vals - t_vals[0]
            if len(t_rel) > 1 and np.mean(np.diff(t_rel)) > 1.0:
                t_rel = t_rel / 1000.0
            chart_df = pd.DataFrame({"Time (s)": t_rel, "G-Force (g)": mag_g}).set_index("Time (s)")
        return summary, chart_df, None
    except Exception as real_err:
        # Fallback parser for custom summary CSVs
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
            cols_lower = {str(c).strip().lower(): c for c in df.columns}
            g_col = next((cols_lower[c] for c in cols_lower if "peak_g" in c or "g_force" in c), None)
            s_col = next((cols_lower[c] for c in cols_lower if "stabilization" in c or "stab" in c), None)
            if g_col and s_col:
                peak_g = float(pd.to_numeric(df[g_col], errors="coerce").dropna().iloc[0])
                stab = float(pd.to_numeric(df[s_col], errors="coerce").dropna().iloc[0])
                t_rel = np.linspace(0, max(3.0, stab + 1.5), 100)
                g_curve = 1.0 + (peak_g - 1.0) * np.exp(-((t_rel - 1.0) ** 2) / 0.08)
                chart_df = pd.DataFrame({"Time (s)": t_rel, "G-Force (g)": g_curve}).set_index("Time (s)")
                summary = {
                    "peak_g_force": round(peak_g, 2),
                    "post_impact_stabilization_seconds": round(stab, 2),
                    "pre_impact_delta_v": round(peak_g * 0.8, 2),
                    "optical_lux_drop": False,
                    "sample_count": int(len(df)),
                    "source_type": "uploaded_summary_csv",
                    "predicted_motion_class": "fall" if peak_g >= 4.0 else "normal_activity",
                    "motion_confidence": None,
                }
                return summary, chart_df, f"Used summary CSV fallback ({real_err})"
            return None, None, str(real_err)
        except Exception as exc:
            return None, None, str(exc)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Shared SHAP Display & Interactive Case View (Matches Next.js Components)
# ---------------------------------------------------------------------------
def render_shap_display(shap_list: list, target_class: str = "HIGH", base_value=None, final_margin=None):
    st.subheader("TreeSHAP Feature Attributions")
    positive_drivers = [s for s in shap_list if float(s.get("shap_value", 0)) > 0]
    negative_drivers = [s for s in shap_list if float(s.get("shap_value", 0)) < 0]

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown(f"#### 🔴 Top Risk Drivers (Escalated `{target_class}`)")
        if positive_drivers:
            for item in positive_drivers[:5]:
                st.markdown(
                    f"- **`{item['feature']}`**: `+{float(item['shap_value']):.3f}`  \n"
                    f"  *{item.get('description', '')}*"
                )
        else:
            st.info("No positive drivers pushed this class margin higher.")

    with col_neg:
        st.markdown("#### 🟢 Top Mitigating Factors (Dampened Margin)")
        if negative_drivers:
            for item in negative_drivers[:5]:
                st.markdown(
                    f"- **`{item['feature']}`**: `{float(item['shap_value']):.3f}`  \n"
                    f"  *{item.get('description', '')}*"
                )
        else:
            st.info("No active mitigating features lowered the class margin.")

    if base_value is not None and final_margin is not None:
        feat_sum = sum(float(s.get("shap_value", 0)) for s in shap_list)
        st.caption(
            f"Mathematical Additivity: Base ({float(base_value):+.3f}) + Sum(23 SHAP) ({feat_sum:+.3f}) "
            f"= Final Logit Margin ({float(final_margin):+.3f})"
        )

    df_shap = pd.DataFrame(
        [
            {"Feature": item["feature"], "SHAP Contribution": round(float(item["shap_value"]), 4)}
            for item in shap_list
        ]
    ).set_index("Feature")
    st.bar_chart(df_shap)


def render_sos_panel(case_id: str, case_data: dict, key_prefix: str = "case_sos"):
    """Interactive Emergency SOS Countdown + GPS + Twilio SMS panel matching SafetyGuidance.tsx."""
    from backend.main import abort_sos_alert, get_sos_config, respond_demo_sos, trigger_demo_sos, SOSDemoTriggerSchema, SOSDemoRespondSchema
    from backend.services.sos_service import SOSCountdownService

    st.subheader("🚨 Emergency SOS & Location Dispatch")
    tw_cfg = get_sos_config()
    col_geo, col_ctrl = st.columns([1.1, 1])

    with col_geo:
        geo = render_gps_selector(key_prefix=key_prefix)

    with col_ctrl:
        st.markdown("#### Alert Transmission Mode")
        mode_choice = st.radio(
            "Select Dispatch Mode",
            ["Local Simulation (Countdown Test)", "Twilio SMS Test (Live Mobile Alert)"],
            index=1 if tw_cfg.get("configured") else 0,
            key=f"{key_prefix}_mode",
        )
        sos_mode = "twilio_test" if "Twilio" in mode_choice else "local_demo"

        if tw_cfg.get("configured"):
            sid_sfx = tw_cfg.get("account_sid_suffix") or "configured"
            st.caption(
                f"Twilio Config Ready (SID `{sid_sfx}` | Sender & Contact Configured) — "
                "Indian +91 trial accounts automatically fall back to TRAI/DLT template `sms_account_alerts`."
            )
        else:
            st.warning("Twilio credentials not active in `backend/.env`. Live SMS mode requires active credentials.")

        sos_svc = SOSCountdownService()
        try:
            sos_state = sos_svc.get_sos_status(case_id)
        except Exception:
            sos_state = {"status": case_data.get("sos_status", "inactive")}

        cur_status = sos_state.get("status") or case_data.get("sos_status") or "inactive"
        rem_secs = sos_state.get("remaining_seconds", 0)

        if cur_status in ("countdown", "triggered"):
            st.error(f"⏱️ **EMERGENCY COUNTDOWN ACTIVE** ({rem_secs:.0f}s remaining)")
            c_safe, c_now = st.columns(2)
            with c_safe:
                if st.button("🟢 I Am Safe (Cancel Alert)", key=f"{key_prefix}_safe", width="stretch"):
                    respond_demo_sos(case_id, SOSDemoRespondSchema(user_response="safe", mode=sos_mode))
                    st.rerun()
            with c_now:
                if st.button("🚨 Send Alert Now", type="primary", key=f"{key_prefix}_send_now", width="stretch"):
                    payload = SOSDemoRespondSchema(
                        user_response="no_response",
                        mode=sos_mode,
                        latitude=geo.get("latitude") if geo else None,
                        longitude=geo.get("longitude") if geo else None,
                        location_label=geo.get("location_label") if geo else None,
                        maps_url=geo.get("maps_url") if geo else None,
                    )
                    res = respond_demo_sos(case_id, payload)
                    st.session_state[f"{key_prefix}_last_res"] = res
                    st.rerun()
            if st.button("Refresh Countdown", key=f"{key_prefix}_refresh"):
                st.rerun()
        else:
            if st.button(
                f"🚨 Trigger Emergency SOS Countdown ({'Twilio SMS' if sos_mode == 'twilio_test' else 'Local Simulation'})",
                type="primary",
                key=f"{key_prefix}_trigger",
                width="stretch",
            ):
                if sos_mode == "twilio_test" and (not geo or geo.get("latitude") is None):
                    st.error("Twilio SMS requires GPS coordinates. Enable GPS above first.")
                else:
                    try:
                        trig = SOSDemoTriggerSchema(
                            mode=sos_mode,
                            latitude=geo.get("latitude") if geo else None,
                            longitude=geo.get("longitude") if geo else None,
                            accuracy_m=geo.get("accuracy_m") if geo else None,
                            location_label=geo.get("location_label") if geo else None,
                            maps_url=geo.get("maps_url") if geo else None,
                        )
                        trigger_demo_sos(case_id, trig)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"SOS trigger error: {exc}")

        # Status Receipt / Failure Diagnostics
        sid = sos_state.get("twilio_message_sid") or case_data.get("sos_twilio_sid")
        prov = sos_state.get("provider_status") or sos_state.get("delivery_status") or case_data.get("sos_delivery_status")
        fail_reason = sos_state.get("failure_reason") or case_data.get("sos_failure_reason")
        err_code = sos_state.get("twilio_error_code") or case_data.get("sos_twilio_error_code")

        if cur_status in ("TWILIO_REQUEST_QUEUED", "delivered", "sent", "twilio_accepted") and sid:
            st.success(
                f"✅ **Twilio SMS Dispatched** | SID: `{sid}` | Provider Status: `{prov or 'queued'}`"
            )
        elif cur_status == "LOCAL_SIMULATION":
            st.info("ℹ️ **Local Simulation Complete** — Countdown event logged without calling Twilio.")
        elif cur_status in ("cancelled", "aborted"):
            st.success("🟢 **SOS Cancelled** — User confirmed safe.")
        elif cur_status == "TWILIO_FAILED" or fail_reason:
            st.error(f"❌ **Twilio Transmission Failed** {f'(Error {err_code})' if err_code else ''}: {fail_reason}")


def _format_case_timestamp(utc_iso_or_dt) -> str:
    """Format a UTC timestamp/datetime into local display time (default Asia/Kolkata)."""
    if not utc_iso_or_dt:
        return "—"
    from backend.services.twilio_service import format_compact_sms_timestamp
    tz_name = os.environ.get("SOS_DISPLAY_TIMEZONE", "Asia/Kolkata")
    return format_compact_sms_timestamp(utc_iso_or_dt, tz_name=tz_name)


def render_case_details(case_id: str, case_data: dict, key_prefix: str = "active"):
    """Render full 6-section multimodal assessment view matching Next.js `/cases/[id]`."""
    is_demo = bool(case_data.get("is_demo"))
    created_at = _format_case_timestamp(case_data.get("created_at"))
    st.markdown("---")

    # Section 0: Clinical Governance Gate Banner
    top_cols = st.columns([2.2, 1])
    with top_cols[0]:
        badge_demo = " | `SYNTHETIC DEMONSTRATION`" if is_demo else " | `REAL UPLOADED CASE`"
        st.markdown(f"### Case Assessment: `{case_id}` {badge_demo}")
    with top_cols[1]:
        st.caption(f"Timestamp: `{created_at}` | Status: `{case_data.get('status', 'analyzed')}`")

    if case_data.get("requires_human_review", True):
        st.warning(
            "**Clinical Governance Gate Active:** Human clinician review required. "
            "Automated assessment is a research prototype output and is NOT a validated clinical diagnosis."
        )

    # ------------------------------------------------------------------
    # Section 1: Computer Vision Pipeline (YOLO11 + U-Net + EffNet + Grad-CAM)
    # ------------------------------------------------------------------
    st.header("Section 1: Computer Vision Analysis")
    vis = case_data.get("visible_injury") or {}

    if not vis:
        st.info("No injury photograph was attached to this case (Option A zero-masking applied for vision features).")
    else:
        yolo_find = vis.get("yolo_finding") or vis.get("finding") or ("None detected" if vis.get("yolo_finding_detected") is False else "Unavailable")
        yolo_conf = vis.get("yolo_confidence") if vis.get("yolo_confidence") is not None else vis.get("confidence")
        is_ood = vis.get("classifier_status") == "OUT_OF_DISTRIBUTION"
        clf_find = "Withheld (OOD)" if is_ood else (vis.get("classifier_finding") or vis.get("classifier_status") or "Unavailable")
        clf_prob = vis.get("classifier_probability")
        seg_valid = vis.get("segmentation_status") == "VALID" and vis.get("affected_ratio") is not None
        seg_area = f"{float(vis['affected_ratio']) * 100:.1f}%" if seg_valid else "Unavailable"

        if vis.get("vision_disagreement") or is_ood:
            st.error(
                f"⚖️ **Vision Hypothesis Conflict / Human Review Flag:** "
                f"{vis.get('disagreement_policy', {}).get('rule') or 'YOLO11 and EfficientNetV2 diverged or flagged OOD.'}"
            )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("YOLO11 Detection", str(yolo_find).capitalize(), f"{float(yolo_conf)*100:.1f}% conf" if yolo_conf is not None else "No bbox")
        with m2:
            st.metric("EfficientNetV2 Classifier", str(clf_find).capitalize(), f"{float(clf_prob)*100:.1f}% prob" if (clf_prob is not None and not is_ood) else vis.get("classifier_status", ""))
        with m3:
            st.metric("ResNet34-U-Net Wound Area", seg_area, f"Status: {vis.get('segmentation_status', 'N/A')}")

        orig_path = resolve_artifact_path(vis.get("image_url") or case_data.get("image_reference"))
        mask_path = resolve_artifact_path(vis.get("mask_url") or vis.get("mask_path"))
        grad_path = resolve_artifact_path(vis.get("overlay_url")) if vis.get("gradcam_overlay_generated") else None

        # Draw YOLO bounding boxes on original image copy
        yolo_overlay_rgb = None
        if orig_path:
            img_bgr = cv2.imread(orig_path)
            if img_bgr is not None:
                yolo_overlay_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                detections = vis.get("all_detections") or (
                    [{"finding": yolo_find, "confidence": yolo_conf or 0.0, "bounding_box": vis["bounding_box"]}]
                    if vis.get("bounding_box") and vis.get("yolo_finding_detected")
                    else []
                )
                color_map = {"cut": (255, 0, 0), "laceration": (255, 0, 0), "abrasion": (255, 140, 0), "bruise": (255, 191, 0), "burn": (160, 32, 240)}
                for det in detections:
                    box = det.get("bounding_box")
                    if not box or len(box) < 4:
                        continue
                    c = color_map.get(str(det.get("finding", "")).lower(), (0, 255, 255))
                    x1, y1, x2, y2 = [int(v) for v in box[:4]]
                    cv2.rectangle(yolo_overlay_rgb, (x1, y1), (x2, y2), c, 3)
                    cv2.putText(
                        yolo_overlay_rgb,
                        f"{str(det.get('finding', '')).upper()} ({int(float(det.get('confidence', 0))*100)}%)",
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        c,
                        2,
                    )

        tab_det, tab_cam, tab_seg, tab_sbs = st.tabs([
            "🎯 YOLO11 Detection",
            "🔥 Grad-CAM Saliency",
            "🟣 ResNet34-U-Net Mask",
            "🔀 Side-by-Side",
        ])
        with tab_det:
            if yolo_overlay_rgb is not None:
                st.image(yolo_overlay_rgb, caption="YOLO11 Multi-Lesion Spatial Detection", width="stretch")
            else:
                st.info("Original image artifact unavailable.")
        with tab_cam:
            if grad_path:
                st.image(grad_path, caption="Grad-CAM Overlay — MODEL VISUALIZATION (NOT CLINICAL EXPLANATION)", width="stretch")
            else:
                st.warning(
                    f"**Grad-CAM Heatmap Withheld** (`{vis.get('gradcam_explanation_status', 'WITHHELD')}`): "
                    f"{vis.get('gradcam_withheld_reason') or 'Saliency maps are withheld on OOD, low-quality, or low-confidence predictions to avoid false reassurance.'}"
                )
        with tab_seg:
            if mask_path:
                st.image(mask_path, caption=f"ResNet34-U-Net Binary Wound Mask (Status: {vis.get('segmentation_status')})", width="stretch")
                st.caption(vis.get("segmentation_reason") or "")
            else:
                st.info("Segmentation mask unavailable.")
        with tab_sbs:
            s1, s2, s3 = st.columns(3)
            with s1:
                if yolo_overlay_rgb is not None:
                    st.image(yolo_overlay_rgb, caption="YOLO11 Detection", width="stretch")
            with s2:
                if mask_path:
                    st.image(mask_path, caption="U-Net Binary Mask", width="stretch")
            with s3:
                if grad_path:
                    st.image(grad_path, caption="Grad-CAM Saliency", width="stretch")
                else:
                    st.info("Grad-CAM Withheld")

    # ------------------------------------------------------------------
    # Section 2: Questionnaire & Sensor Telemetry Summary
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("Section 2: Symptom Questionnaire & 50 Hz Sensor Telemetry")
    c_q, c_s = st.columns(2)
    with c_q:
        st.subheader("📋 Symptom Responses")
        q_answers = (case_data.get("questionnaire") or {}).get("answers") or {}
        if q_answers:
            q_df = pd.DataFrame([{"Field": k, "Value": str(v)} for k, v in q_answers.items() if v is not None]).set_index("Field")
            st.table(q_df)
            if (case_data.get("questionnaire") or {}).get("voice_transcript"):
                st.info(f"🎙️ **Voice Transcript:** {case_data['questionnaire']['voice_transcript']}")
        else:
            st.info("No questionnaire answers submitted.")

    with c_s:
        st.subheader("📱 IMU Motion Telemetry")
        sensor = case_data.get("sensor_summary") or {}
        if case_data.get("sensor_available") and sensor:
            sm1, sm2, sm3 = st.columns(3)
            with sm1:
                st.metric("Peak Acceleration", f"{sensor.get('peak_g_force', 'N/A')} g")
            with sm2:
                stab = sensor.get("post_impact_stabilization_seconds")
                st.metric("Stabilization Time", f"{stab} s" if stab is not None else "N/A")
            with sm3:
                m_cls = sensor.get("predicted_motion_class") or "Unclassified"
                m_conf = sensor.get("motion_confidence")
                st.metric("Motion Class", str(m_cls).replace("_", " ").title(), f"{float(m_conf)*100:.1f}%" if m_conf is not None else None)
            if sensor.get("events"):
                st.dataframe(pd.DataFrame(sensor["events"]), width="stretch")
        else:
            st.info("Sensor telemetry omitted/skipped (Option A: `sensor_present = 0.0`, no synthetic values fabricated).")

    # ------------------------------------------------------------------
    # Section 3: Multimodal XGBoost + Experimental 4-Qubit VQC + SHAP
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("Section 3: Multimodal Fusion, Rules Engine & Hybrid AI–Quantum Models")

    rule_cat = case_data.get("rule_derived_category") or "MODERATE"
    badge = "🔴" if rule_cat == "HIGH" else ("🟡" if rule_cat == "MODERATE" else "🟢")
    st.markdown(f"### Rule-Derived Research Category: {badge} **`{rule_cat}`**")
    if case_data.get("justification"):
        st.caption(f"**Rule Justification:** {case_data['justification']}")

    xgb_pred = case_data.get("xgboost_prediction") or {}
    vqc_pred = case_data.get("quantum_prediction") or {}
    vqc_live = compute_live_vqc_qubit_details(case_data)

    col_xgb, col_vqc = st.columns(2)
    with col_xgb:
        st.markdown("#### 🌳 Primary Classical Model (XGBoost)")
        xgb_prob = xgb_pred.get("probability")
        st.metric(
            "Predicted Research Class",
            xgb_pred.get("class", "Unavailable"),
            f"Probability: {float(xgb_prob)*100:.1f}%" if xgb_prob is not None else None,
        )
        st.caption(
            f"Model: `{xgb_pred.get('model_version', 'v1.2.0')}` | Features: `23` | "
            f"Modalities: `{', '.join(case_data.get('modalities_used') or [])}` | "
            f"Provenance: `{xgb_pred.get('data_provenance', 'SYNTHETIC')}`"
        )

    with col_vqc:
        st.markdown("#### ⚛️ Experimental 4-Qubit PennyLane VQC (`Excluded from Main Decision`)")
        st.metric(
            "Experimental Quantum Class",
            vqc_pred.get("class") or "Unavailable",
            f"Status: {vqc_pred.get('status', 'EXPERIMENTAL_ONLY')}",
        )
        if vqc_live:
            pz_df = pd.DataFrame(
                {
                    "Qubit": [f"Qubit {i}" for i in range(4)],
                    "PCA Input (rad)": [round(v, 3) for v in vqc_live["pca"]],
                    "Pauli-Z <Z>": [round(v, 4) for v in vqc_live["pauli_z"]],
                }
            ).set_index("Qubit")
            st.table(pz_df)
        elif vqc_pred.get("pca_features"):
            st.caption(f"PCA 4 Components: `{[round(float(x), 3) for x in vqc_pred['pca_features']]}`")
        if vqc_pred.get("error"):
            st.caption(f"VQC Note: `{vqc_pred['error']}`")

    shaps = case_data.get("shap_explanations") or []
    if shaps:
        render_shap_display(
            shaps,
            target_class=xgb_pred.get("class", "HIGH"),
            base_value=case_data.get("shap_base_value"),
            final_margin=case_data.get("shap_final_margin"),
        )

    # ------------------------------------------------------------------
    # Section 4: Gemini First Aid + Interactive Emergency SOS
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("Section 4: Grounded First-Aid Guidance & Emergency SOS")
    fa = case_data.get("first_aid_guidance") or {}
    guidance = fa.get("guidance") or {}
    provider = fa.get("provider", "rule_based")

    if provider == "gemini":
        st.success(f"✨ **Google Gemini First-Aid Active** (`{fa.get('model', 'gemini-2.5-flash')}` | Evidence Hash: `{fa.get('evidence_hash', '')}`)")
    else:
        st.info(f"ℹ️ **Rule-Based First-Aid Active** ({fa.get('fallback_reason', 'Deterministic safety template')})")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("#### Immediate Pre-Clinical First-Aid Steps")
        for idx, step in enumerate(guidance.get("immediate_first_aid_steps") or fa.get("immediate_steps") or [], 1):
            st.markdown(f"{idx}. {step}")
        with st.expander("Actions to Avoid & Symptoms to Monitor"):
            st.markdown("**Avoid:**")
            for a in guidance.get("actions_to_avoid") or fa.get("avoid") or []:
                st.markdown(f"- {a}")
            st.markdown("**Monitor:**")
            for m in guidance.get("symptoms_to_monitor") or fa.get("monitor") or []:
                st.markdown(f"- {m}")
    with g2:
        sos_assess = guidance.get("sos_assessment") or fa.get("sos_assessment")
        if sos_assess:
            st.markdown(f"#### Gemini SOS Assessment: `{sos_assess.get('status', '')}`")
            st.write(sos_assess.get("recommended_action", ""))
            st.caption(sos_assess.get("multimodal_rationale", ""))
        for warn in guidance.get("urgent_evaluation_warning") or fa.get("urgent_warning_signs") or []:
            st.error(f"⚠️ {warn}")

    st.markdown("---")
    render_sos_panel(case_id, case_data, key_prefix=f"{key_prefix}_{case_id[:8]}")

    # ------------------------------------------------------------------
    # Section 5: Technical Audit & Downloads (PDF, JSON, HL7 FHIR R4)
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("Section 5: Technical Audit & Standards Exports")
    if case_data.get("counterfactual_analysis"):
        cf = case_data["counterfactual_analysis"]
        with st.expander("Counterfactual Decision Boundary Sweeps", expanded=True):
            st.caption(cf.get("explanation", ""))
            base_vals = cf.get("baseline_values") or {}
            base_preds = cf.get("baseline_predictions") or {}
            base_df = pd.DataFrame(
                [
                    {
                        "Baseline Pain Level": base_vals.get("pain_level", "N/A"),
                        "Baseline Peak G-Force (g)": base_vals.get("peak_g_force", "N/A"),
                        "Classical XGBoost": base_preds.get("classical_xgb") or base_vals.get("classical_xgb", "N/A"),
                        "Experimental 4-Qubit VQC": base_preds.get("quantum_vqc") or base_vals.get("quantum_vqc", "N/A"),
                    }
                ]
            )
            st.markdown("**Baseline Reference**")
            st.dataframe(base_df, width="stretch", hide_index=True)

            cf_col1, cf_col2 = st.columns(2)
            with cf_col1:
                st.markdown("**Pain Sensitivity Transitions (0–10)**")
                pain_sens = cf.get("pain_sensitivity") or {}
                pain_rows = []
                for row in pain_sens.get("classical_xgb_transitions") or []:
                    pain_rows.append({"Model": "Classical XGBoost", "Pain Level": row.get("pain_level"), "New Prediction": row.get("new_prediction")})
                for row in pain_sens.get("quantum_vqc_transitions") or []:
                    pain_rows.append({"Model": "Experimental 4-Qubit VQC", "Pain Level": row.get("pain_level"), "New Prediction": row.get("new_prediction")})
                if pain_rows:
                    st.dataframe(pd.DataFrame(pain_rows), width="stretch", hide_index=True)
                else:
                    st.info("No category transitions triggered across the 0–10 pain sweep.")

            with cf_col2:
                st.markdown("**Peak G-Force Sensitivity Transitions (0.0g–8.0g)**")
                g_sens = cf.get("g_force_sensitivity") or {}
                g_rows = []
                for row in g_sens.get("classical_xgb_transitions") or []:
                    g_rows.append({"Model": "Classical XGBoost", "Peak G-Force (g)": row.get("peak_g_force"), "New Prediction": row.get("new_prediction")})
                for row in g_sens.get("quantum_vqc_transitions") or []:
                    g_rows.append({"Model": "Experimental 4-Qubit VQC", "Peak G-Force (g)": row.get("peak_g_force"), "New Prediction": row.get("new_prediction")})
                if g_rows:
                    st.dataframe(pd.DataFrame(g_rows), width="stretch", hide_index=True)
                else:
                    st.info("No category transitions triggered across the 0.0g–8.0g acceleration sweep.")
    if case_data.get("uncertainty_reasons"):
        with st.expander(f"Uncertainty Analysis ({case_data.get('uncertainty_level', 'MODERATE')})"):
            for r in case_data["uncertainty_reasons"]:
                st.markdown(f"- {r}")

    render_case_export_buttons(case_id, key_prefix=f"{key_prefix}_{case_id[:8]}")


def render_case_export_buttons(case_id: str, key_prefix: str = "exp"):
    """Download buttons for Printable PDF, JSON Report, and HL7 FHIR R4 Bundle."""
    from backend.services.report_service import ResearchReportGenerator

    gen = ResearchReportGenerator()
    e1, e2, e3 = st.columns(3)
    with e1:
        try:
            pdf_bytes = gen.generate_pdf_bytes(case_id)
            st.download_button(
                "📄 Download Printable PDF Report",
                data=pdf_bytes,
                file_name=f"report_{case_id}.pdf",
                mime="application/pdf",
                key=f"{key_prefix}_pdf",
                width="stretch",
            )
        except Exception as exc:
            st.error(f"PDF export unavailable: {exc}")
    with e2:
        try:
            rep_json = json.dumps(gen.compile_report_data(case_id), indent=2, default=str)
            st.download_button(
                "🧾 Download JSON Report",
                data=rep_json,
                file_name=f"report_{case_id}.json",
                mime="application/json",
                key=f"{key_prefix}_json",
                width="stretch",
            )
        except Exception as exc:
            st.error(f"JSON export unavailable: {exc}")
    with e3:
        try:
            fhir_json = json.dumps(gen.generate_fhir_bundle(case_id), indent=2, default=str)
            st.download_button(
                "🏥 Export HL7 FHIR R4 Bundle",
                data=fhir_json,
                file_name=f"fhir_bundle_{case_id}.json",
                mime="application/json",
                key=f"{key_prefix}_fhir",
                width="stretch",
            )
        except Exception as exc:
            st.error(f"FHIR export unavailable: {exc}")


# ---------------------------------------------------------------------------
# Page 1: New Triage Assessment (+ One-Click Realistic Demo Case)
# ---------------------------------------------------------------------------
def render_triage_assessment():
    db, db_err = get_db_safe()
    if db_err:
        render_db_error_card(db_err, "triage")
        return

    st.header("Step 1: Create & Run Multimodal Triage Case")

    # One-Click Realistic Demo Runner (matches Next.js Dashboard Quick Demo)
    demo_col1, demo_col2 = st.columns([2.2, 1])
    with demo_col1:
        st.caption(
            "Upload your own wound image, questionnaire, and 50 Hz IMU sensor log below — "
            "or run a randomized realistic clinical demo case end-to-end in one click."
        )
    with demo_col2:
        if st.button("🚀 Run One-Click Realistic Demo Case", type="secondary", width="stretch"):
            with st.spinner("Generating realistic clinical photo, symptoms, sensor telemetry & running hybrid pipeline..."):
                try:
                    import asyncio
                    from backend.main import create_and_analyze_demo_case
                    demo_case = asyncio.run(create_and_analyze_demo_case())
                    st.session_state["active_case_id"] = demo_case["case_id"]
                    st.success(f"Demo case `{demo_case['case_id']}` analyzed and saved!")
                except Exception as exc:
                    st.error(f"Demo execution failed: {exc}")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("📷 Injury Photograph (Optional)")
        uploaded_file = st.file_uploader("Upload Injury Photograph (JPEG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Injury Photograph", width="stretch")
        else:
            st.info("No photo uploaded yet. You can upload an image or run without vision (Option A zero-masking).")

        st.subheader("📱 50 Hz Motion Sensor Telemetry (Optional)")
        sensor_mode = st.radio(
            "Motion Telemetry Source",
            [
                "Skip Sensor (Option A Zero-Masking)",
                "Upload Raw 50 Hz IMU CSV / JSON",
                "Simulated / Interactive Sliders",
            ],
            index=2,
        )

        sensor_summary = None
        sensor_available = False
        sensor_source_type = "not_provided"

        if sensor_mode == "Upload Raw 50 Hz IMU CSV / JSON":
            sensor_file = st.file_uploader("Upload IMU Log (CSV / JSON)", type=["csv", "json"])
            if sensor_file is not None:
                parsed_sum, chart_df, warn_msg = parse_uploaded_sensor_csv(sensor_file)
                if parsed_sum:
                    sensor_summary = parsed_sum
                    sensor_summary["source_type"] = "uploaded"
                    sensor_available = True
                    sensor_source_type = "uploaded_file"
                    st.success(f"✅ Parsed `{sensor_file.name}` ({parsed_sum.get('sample_count', 0)} samples)")
                    if warn_msg:
                        st.caption(warn_msg)
                    if chart_df is not None:
                        st.line_chart(chart_df, height=160)
                else:
                    st.error(f"Sensor validation failed: {warn_msg}")
        elif sensor_mode == "Simulated / Interactive Sliders":
            impact_g = st.slider("Impact Peak G-Force Acceleration (g)", 1.0, 15.0, 4.2, 0.1)
            stabilization_time = st.slider("Posture Stabilization Time (seconds)", 0.1, 5.0, 1.2, 0.1)
            delta_v = st.slider("Pre-Impact Delta-V (m/s)", 0.5, 15.0, round(impact_g * 0.85, 1), 0.1)
            lux_drop = st.checkbox("Optical Lux Drop Detected", value=False)
            sensor_available = True
            sensor_source_type = "simulated"
            sensor_summary = {
                "source_type": "demo",
                "peak_g_force": float(impact_g),
                "post_impact_stabilization_seconds": float(stabilization_time),
                "pre_impact_delta_v": float(delta_v),
                "optical_lux_drop": bool(lux_drop),
                "predicted_motion_class": "fall" if impact_g >= 4.0 else "normal_activity",
                "motion_confidence": None,
            }

        st.subheader("📡 Incident GPS Coordinates")
        geo_payload = render_gps_selector(key_prefix="create_case")

    with col2:
        st.subheader("📋 Symptom Questionnaire & Voice Transcript")
        # Show dynamic template routing preview when an image is uploaded
        routed_template_id = "standard"
        if uploaded_file is not None:
            st.caption("Dynamic questionnaire template routing activates automatically after vision inference.")

        with st.form("clinical_questionnaire_form"):
            location = st.selectbox(
                "1. Body Injury Site",
                ["Lower Leg / Shin / Ankle", "Upper Arm / Forearm / Wrist", "Hand / Fingers", "Foot / Toes", "Torso / Chest / Back", "Head / Neck / Face"],
            )
            mechanism = st.selectbox(
                "2. Mechanism of Injury",
                ["Sharp Object / Cut / Glass / Metal", "Blunt Force / Fall / Impact / Collision", "Joint Twist / Sprain / Hyper-extension", "Thermal / Friction / Chemical Burn"],
            )
            pain_level = st.slider("3. Current Pain Level (0–10)", 0, 10, 5)
            bleeding = st.radio(
                "4. Active Bleeding Status",
                ["No bleeding / Dry wound", "Controlled surface bleeding", "Active moderate bleeding", "Severe pulsatile bleeding"],
            )
            depth_estimate = st.selectbox(
                "5. Estimated Wound Depth",
                ["Surface level / Abrasion", "Moderate depth", "Deep tissue cut / Visible subcutaneous layer", "Not applicable / Intact skin"],
            )
            weight_bearing = st.selectbox(
                "6. Can you bear weight on the affected area?",
                ["Yes, fully able with minimal discomfort", "Partially able, but causes sharp pain", "No, completely unable to bear weight", "Not applicable (upper body / head)"],
            )
            movement_limitation = st.selectbox(
                "7. Range of Motion Limitation",
                ["Normal movement", "Mild pain on full extension", "Moderate restriction", "Severe inability to move joint"],
            )
            crack_pop = st.checkbox("8. Heard or felt a crack / pop sound?")
            debris = st.checkbox("9. Visible foreign debris inside the wound?")
            numbness = st.checkbox("10. Distal numbness or tingling?")
            tetanus = st.selectbox("11. Tetanus Vaccination Status", ["Up to date (within 5 years)", "Expired / Out of date (>5 years)", "Unsure"])
            voice_transcript = st.text_area(
                "12. Voice / Symptom Note Transcript (Optional)",
                placeholder="Describe what happened in your own words...",
            )
            submitted = st.form_submit_button("🚀 Run Full Multimodal AI-QTriage Pipeline", type="primary")

    if submitted:
        with st.spinner("Running image quality gates, YOLO11, ResNet34-U-Net, EfficientNetV2, 23-feature fusion, XGBoost+SHAP, 4-Qubit VQC & Gemini First-Aid..."):
            try:
                from backend.main import UPLOAD_DIR, analyze_case
                from ml.vision.preprocess import verify_image_quality

                case_id = str(uuid.uuid4())
                img_path = None
                img_quality = None

                if uploaded_file is not None:
                    ext = os.path.splitext(uploaded_file.name)[1].lower() or ".jpg"
                    if ext not in (".jpg", ".jpeg", ".png"):
                        ext = ".jpg"
                    img_path = os.path.join(UPLOAD_DIR, f"{case_id}{ext}")
                    uploaded_file.seek(0)
                    with open(img_path, "wb") as f:
                        f.write(uploaded_file.read())
                    img_quality = verify_image_quality(img_path)

                canonical_answers = map_questionnaire_to_canonical(
                    location, mechanism, pain_level, bleeding, depth_estimate,
                    weight_bearing, movement_limitation, crack_pop, debris, numbness, tetanus
                )

                case_doc = {
                    "case_id": case_id,
                    "created_at": datetime.now(timezone.utc),
                    "status": "sensor_submitted" if sensor_available else ("image_uploaded" if img_path else "created"),
                    "is_demo": False,
                    "image_reference": img_path,
                    "image_quality_metrics": img_quality,
                    "visible_injury": None,
                    "questionnaire": {
                        "answers": canonical_answers,
                        "voice_used": bool(voice_transcript.strip()),
                        "voice_transcript": voice_transcript.strip() or None,
                        "template_id": routed_template_id,
                        "answer_source": "voice" if voice_transcript.strip() else "typed",
                    },
                    "sensor_summary": sensor_summary,
                    "sensor_available": sensor_available,
                    "sensor_source_type": sensor_source_type,
                    "sos_user_location": geo_payload,
                    "sos_status": "NONE",
                    "xgboost_prediction": None,
                    "quantum_prediction": None,
                    "safety_information": [],
                }
                import asyncio
                db.cases.insert_one(case_doc)
                asyncio.run(analyze_case(case_id))

                # Auto-arm SOS countdown if kinetic threshold exceeded (>=4.0g and >=1.5s)
                if sensor_available and sensor_summary:
                    g_val = sensor_summary.get("peak_g_force")
                    t_val = sensor_summary.get("post_impact_stabilization_seconds")
                    if g_val is not None and t_val is not None and float(g_val) >= 4.0 and float(t_val) >= 1.5:
                        from backend.services.sos_service import SOSCountdownService
                        SOSCountdownService().check_and_trigger(case_id, float(g_val), float(t_val))

                st.session_state["active_case_id"] = case_id
                st.success(f"✅ Case `{case_id}` analyzed and saved to MongoDB!")
            except Exception as exc:
                st.error(f"Pipeline execution error: {exc}")

    active_id = st.session_state.get("active_case_id")
    if active_id:
        case_doc = db.cases.find_one({"case_id": active_id})
        if case_doc:
            render_case_details(active_id, case_doc, key_prefix="triage")


# ---------------------------------------------------------------------------
# Page 2: Case History & Audit (MongoDB Cases Browser)
# ---------------------------------------------------------------------------
def render_case_history():
    st.header("🗂️ Saved Cases & Audit Browser")
    db, db_err = get_db_safe()
    if db_err:
        render_db_error_card(db_err, "history")
        return

    cases = list(db.cases.find({}, {"_id": 0}).sort("created_at", -1).limit(50))
    if not cases:
        st.info("No cases saved in MongoDB yet. Create or run a Demo Case in 'New Triage Assessment'.")
        return

    rows = []
    for c in cases:
        vis = c.get("visible_injury") or {}
        xgb = c.get("xgboost_prediction") or {}
        rows.append(
            {
                "Case ID": c.get("case_id"),
                "Created": _format_case_timestamp(c.get("created_at")),
                "Demo": "Yes" if c.get("is_demo") else "No",
                "YOLO Finding": vis.get("yolo_finding") or vis.get("finding") or "None",
                "XGBoost Class": xgb.get("class") or "Pending",
                "Rule Category": c.get("rule_derived_category") or "Pending",
                "SOS Status": c.get("sos_status", "NONE"),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch")

    case_ids = [c["case_id"] for c in cases]
    default_idx = case_ids.index(st.session_state["active_case_id"]) if st.session_state.get("active_case_id") in case_ids else 0
    selected_id = st.selectbox("Select Case to Inspect / Export:", case_ids, index=default_idx)
    if selected_id:
        st.session_state["active_case_id"] = selected_id
        selected_doc = db.cases.find_one({"case_id": selected_id})
        if selected_doc:
            render_case_details(selected_id, selected_doc, key_prefix="history")


# ---------------------------------------------------------------------------
# Page 3: Real SHAP Explainability Simulator
# ---------------------------------------------------------------------------
def render_shap_explainability_page():
    st.header("📊 Real-Time TreeSHAP Feature Attribution Simulator")
    st.markdown(
        "Simulates the **23-feature Multimodal Vector** through the canonical **XGBoost Classifier** "
        "(`ml/models/xgboost_best.json`) and computes exact **TreeSHAP** attributions."
    )

    col1, col2 = st.columns(2)
    with col1:
        pain_level = st.slider("Pain Level (0–10)", 0, 10, 7, key="shap_pain")
        impact_g = st.slider("Peak G-Force Acceleration (g)", 0.0, 15.0, 5.5, 0.1, key="shap_g")
        bleeding = st.selectbox(
            "Bleeding Status",
            ["No bleeding", "Mild bleeding", "Active moderate bleeding", "Severe pulsatile bleeding"],
            index=2,
            key="shap_bleed",
        )
    with col2:
        weight_bearing = st.selectbox(
            "Weight Bearing Capability",
            ["Yes, fully able", "Partially able", "No, completely unable to bear weight"],
            index=1,
            key="shap_weight",
        )
        crack_pop = st.checkbox("Crack / Pop Sensation", value=True, key="shap_crack")
        vision_finding = st.selectbox("Simulated Vision Finding", ["Cut", "Bruise", "Wound", "None"], index=0)

    try:
        from ml.classifiers.xgboost_classifier import XGBoostClassifier
        from ml.fusion.feature_fusion import MultimodalFeatureFusion
        from ml.models.canonical_paths import XGB_CANONICAL

        bleed_val = "heavy" if "Severe" in bleeding else ("yes" if "Active" in bleeding else ("mild" if "Mild" in bleeding else "no"))
        wb_val = "no" if "No" in weight_bearing else ("partial" if "Partial" in weight_bearing else "yes")
        vis_block = (
            {"classification": {vision_finding: 0.90}, "segmentation": {"affected_ratio": 0.06, "segmentation_reliable": True}}
            if vision_finding != "None"
            else {}
        )
        _, vec, _ = MultimodalFeatureFusion().fuse_features(
            {
                "vision_analysis": vis_block,
                "questionnaire": {
                    "answers": {
                        "pain_level": pain_level,
                        "bleeding": bleed_val,
                        "cause": "direct_impact",
                        "weight_bearing": wb_val,
                        "crack_pop": "yes" if crack_pop else "no",
                        "movement": "limited" if pain_level >= 5 else "none",
                    }
                },
                "sensor_summary": {
                    "peak_g_force": impact_g,
                    "pre_impact_delta_v": impact_g * 0.85,
                    "post_impact_stabilization_seconds": 1.8 if impact_g >= 4.0 else 0.5,
                    "optical_lux_drop": False,
                },
            }
        )
        xgb_cls = XGBoostClassifier(XGB_CANONICAL)
        pred_idx, probs = xgb_cls.predict(vec)
        shap_list = xgb_cls.explain_prediction(vec, pred_idx)
        classes = ["LOW", "MODERATE", "HIGH"]
        colors = ["green", "orange", "red"]
        st.markdown(f"### Predicted Severity: **:{colors[pred_idx]}[{classes[pred_idx]}]** (`{probs[pred_idx]*100:.1f}%` probability)")
        render_shap_display(shap_list, target_class=classes[pred_idx])
    except Exception as exc:
        st.error(f"Failed to run live XGBoost/SHAP simulation: {exc}")


# ---------------------------------------------------------------------------
# Page 4: Model Benchmarks & Registry (Reads Live Canonical JSON Artifacts)
# ---------------------------------------------------------------------------
def render_model_benchmarks():
    from backend.main import get_ablation_benchmarks, get_model_comparisons, get_model_registry

    st.header("🔬 Live Model Registry, Held-Out Benchmarks & Ablation")
    st.caption("All tables and curves below are loaded directly from canonical artifacts (`ml/models/model_registry.json` and `data/results/`).")

    registry = get_model_registry()
    comparison = get_model_comparisons()
    ablation = get_ablation_benchmarks()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Model Registry (6 Checkpoints)",
        "🎯 Confusion Matrices (XGBoost vs VQC)",
        "📈 Ablation & Feature Importance",
        "⚛️ 4-Qubit VQC Loss Curve",
    ])

    with tab1:
        reg_rows = []
        for name, entry in registry.items():
            if not isinstance(entry, dict):
                continue
            reg_rows.append(
                {
                    "Model": name,
                    "Version": entry.get("version"),
                    "Status": entry.get("status"),
                    "Dataset": entry.get("training_dataset") or entry.get("dataset_type"),
                    "Splits": entry.get("display_sample_count"),
                    "Held-Out Metric": entry.get("display_held_out_metric"),
                    "SHA-256 (prefix)": str(entry.get("artifact_sha256") or "")[:14] + "...",
                }
            )
        st.dataframe(pd.DataFrame(reg_rows), width="stretch")

        xgb_c = comparison.get("classical_xgb") or {}
        vqc_c = comparison.get("quantum_vqc") or {}
        if xgb_c and vqc_c:
            st.subheader(f"Held-Out Comparison (N={comparison.get('sample_count', 30)} Synthetic Vectors)")
            comp_df = pd.DataFrame(
                {
                    "Metric": ["Accuracy", "Precision", "Recall", "Macro-F1", "MCC", "Brier Score", "ECE"],
                    "XGBoost (Classical)": [
                        xgb_c.get("accuracy") or 0,
                        xgb_c.get("precision") or 0,
                        xgb_c.get("recall") or 0,
                        xgb_c.get("macro_f1") or 0,
                        xgb_c.get("mcc") or 0,
                        xgb_c.get("brier_score") or 0,
                        xgb_c.get("ece") or 0,
                    ],
                    "4-Qubit VQC (Experimental)": [
                        vqc_c.get("accuracy") or 0,
                        vqc_c.get("precision") or 0,
                        vqc_c.get("recall") or 0,
                        vqc_c.get("macro_f1") or 0,
                        vqc_c.get("mcc") or 0,
                        vqc_c.get("brier_score") or 0,
                        vqc_c.get("ece") or 0,
                    ],
                }
            )
            st.bar_chart(comp_df, x="Metric")

    with tab2:
        xgb_cm = (comparison.get("classical_xgb") or {}).get("confusion_matrix")
        vqc_cm = (comparison.get("quantum_vqc") or {}).get("confusion_matrix")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🌳 Classical XGBoost Confusion Matrix")
            if xgb_cm:
                st.dataframe(
                    pd.DataFrame(xgb_cm, index=["True LOW", "True MODERATE", "True HIGH"], columns=["Pred LOW", "Pred MODERATE", "Pred HIGH"]),
                    width="stretch",
                )
                st.caption(f"Correct: {(comparison.get('classical_xgb') or {}).get('xgb_correct')} | Accuracy: {((comparison.get('classical_xgb') or {}).get('accuracy') or 0)*100:.2f}%")
        with c2:
            st.markdown("#### ⚛️ 4-Qubit PennyLane VQC Confusion Matrix")
            if vqc_cm:
                st.dataframe(
                    pd.DataFrame(vqc_cm, index=["True LOW", "True MODERATE", "True HIGH"], columns=["Pred LOW", "Pred MODERATE", "Pred HIGH"]),
                    width="stretch",
                )
                st.caption(f"Correct: {(comparison.get('quantum_vqc') or {}).get('vqc_correct')} | Accuracy: {((comparison.get('quantum_vqc') or {}).get('accuracy') or 0)*100:.2f}%")

    with tab3:
        st.subheader("Modality Ablation Study")
        studies = ablation.get("ablation_study") or []
        if studies:
            st.dataframe(pd.DataFrame(studies), width="stretch")
        xgb_meta = (registry.get("XGBoost Multimodal") or {}).get("metrics") or {}
        if xgb_meta.get("feature_importance"):
            from ml.fusion.feature_fusion import FEATURE_NAMES
            imps = xgb_meta["feature_importance"]
            f_df = pd.DataFrame(
                {"Feature": FEATURE_NAMES[: len(imps)], "Importance": imps}
            ).set_index("Feature")
            st.subheader("XGBoost Feature Importance (Canonical Artifact)")
            st.bar_chart(f_df)

    with tab4:
        vqc_metrics = (registry.get("Experimental 4-Qubit VQC") or {}).get("metrics") or {}
        loss_hist = vqc_metrics.get("loss_history") or []
        if loss_hist:
            st.subheader(f"4-Qubit VQC Training Loss Curve ({len(loss_hist)} Epochs, PennyLane Adam)")
            loss_df = pd.DataFrame({"Epoch": list(range(1, len(loss_hist) + 1)), "Cross-Entropy Loss": loss_hist}).set_index("Epoch")
            st.line_chart(loss_df)
            st.caption(
                f"Start Loss: `{vqc_metrics.get('loss_start'):.4f}` -> End Loss: `{vqc_metrics.get('loss_end'):.4f}` | "
                f"Inference Latency: `{vqc_metrics.get('vqc_inference_latency_ms_per_sample')} ms/sample`"
            )
        else:
            st.info("VQC loss history unavailable in registry.")


# ---------------------------------------------------------------------------
# Page 5: Standalone Emergency SOS & Real Twilio Dispatch
# ---------------------------------------------------------------------------
def render_sos_simulator():
    st.header("🚨 Emergency SOS & Twilio SMS Console")
    db, db_err = get_db_safe()
    if db_err:
        render_db_error_card(db_err, "sos")
        return

    with st.expander("Optional: Override Twilio Credentials (Defaults Loaded from backend/.env)"):
        c1, c2 = st.columns(2)
        with c1:
            sid_in = st.text_input("TWILIO_ACCOUNT_SID", value=os.environ.get("TWILIO_ACCOUNT_SID", ""), type="password")
            from_in = st.text_input("TWILIO_FROM_NUMBER", value=os.environ.get("TWILIO_FROM_NUMBER", ""))
        with c2:
            tok_in = st.text_input("TWILIO_AUTH_TOKEN", value=os.environ.get("TWILIO_AUTH_TOKEN", ""), type="password")
            to_in = st.text_input("TWILIO_TO_NUMBER", value=os.environ.get("TWILIO_TO_NUMBER", ""))
        if st.button("Apply Credential Override"):
            os.environ["TWILIO_ENABLED"] = "true"
            os.environ["TWILIO_ACCOUNT_SID"] = sid_in
            os.environ["TWILIO_AUTH_TOKEN"] = tok_in
            os.environ["TWILIO_FROM_NUMBER"] = from_in
            os.environ["TWILIO_TO_NUMBER"] = to_in
            os.environ["EMERGENCY_CONTACT_PHONE"] = to_in
            from backend.services.twilio_service import twilio_service
            twilio_service.reload_config()
            st.success("Applied credentials in memory for this session.")

    cases = list(db.cases.find({}, {"_id": 0}).sort("created_at", -1).limit(20))
    if not cases:
        if st.button("Create Temporary SOS Test Case"):
            cid = str(uuid.uuid4())
            db.cases.insert_one({"case_id": cid, "created_at": datetime.now(timezone.utc), "status": "created", "sos_status": "NONE", "visible_injury": {"finding": "Cut"}})
            st.session_state["active_case_id"] = cid
            st.rerun()
        return

    case_ids = [c["case_id"] for c in cases]
    default_idx = case_ids.index(st.session_state["active_case_id"]) if st.session_state.get("active_case_id") in case_ids else 0
    selected_id = st.selectbox("Target Case for SOS Dispatch:", case_ids, index=default_idx, key="sos_page_case")
    case_doc = db.cases.find_one({"case_id": selected_id})
    if case_doc:
        render_sos_panel(selected_id, case_doc, key_prefix="sos_console")


# ---------------------------------------------------------------------------
# Page 6: Reports & HL7 FHIR R4 Export
# ---------------------------------------------------------------------------
def render_pdf_download():
    st.header("📄 Diagnostic Reports & HL7 FHIR R4 Export")
    db, db_err = get_db_safe()
    if db_err:
        render_db_error_card(db_err, "export")
        return

    cases = list(db.cases.find({}, {"_id": 0}).sort("created_at", -1).limit(30))
    if not cases:
        st.info("No cases found in MongoDB yet. Run a triage or demo case first.")
        return

    case_ids = [c["case_id"] for c in cases]
    default_idx = case_ids.index(st.session_state["active_case_id"]) if st.session_state.get("active_case_id") in case_ids else 0
    selected_id = st.selectbox("Select Case to Export:", case_ids, index=default_idx, key="export_page_case")

    if selected_id:
        render_case_export_buttons(selected_id, key_prefix="exports_page")


# ---------------------------------------------------------------------------
# Main App Shell & Footer
# ---------------------------------------------------------------------------
def main():
    st.markdown('<div class="main-header">AI-QTriage Research Prototype</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Hybrid AI–Quantum Multimodal Framework for Explainable Injury Assessment and Emergency Support</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
    <div class="disclaimer-box">
        <strong>⚠️ IMPORTANT RESEARCH DISCLAIMER:</strong> AI-QTriage is an experimental research prototype.
        It is NOT a medical device and does NOT provide clinical diagnoses or therapy recommendations.
        In case of a real medical emergency, call 911 / 112 immediately.
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.sidebar.title("AI-QTriage Navigation")
    menu = st.sidebar.radio(
        "Select Section:",
        [
            "🩺 New Triage Assessment",
            "🗂️ Case History & Audit",
            "📊 SHAP Explainability Simulator",
            "🔬 Model Benchmarks & Registry",
            "🚨 Emergency SOS & Twilio Dispatch",
            "📄 Reports & HL7 FHIR Export",
        ],
    )

    if menu == "🩺 New Triage Assessment":
        render_triage_assessment()
    elif menu == "🗂️ Case History & Audit":
        render_case_history()
    elif menu == "📊 SHAP Explainability Simulator":
        render_shap_explainability_page()
    elif menu == "🔬 Model Benchmarks & Registry":
        render_model_benchmarks()
    elif menu == "🚨 Emergency SOS & Twilio Dispatch":
        render_sos_simulator()
    elif menu == "📄 Reports & HL7 FHIR Export":
        render_pdf_download()

    st.markdown(
        """
    <div class="footer-box">
        <strong>Developed by Gontla Santhosh Kumar, Khamban Sai Girish, Dummu Rajesh</strong><br/>
        Guided by Dr.N subbulakshmi<br/>
        <span style="font-size: 0.78rem;">
            AI-QTriage is a research prototype for academic evaluation. It is not a validated medical device and must not be used for clinical diagnosis.
        </span>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
