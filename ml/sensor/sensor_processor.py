import os
import json
import numpy as np
import pandas as pd

class SensorValidationError(Exception):
    """Raised when sensor CSV validation fails."""
    pass

def _find_summary_columns(df: pd.DataFrame):
    """Return (g_col, stab_col, delta_v_col, lux_col) if DataFrame looks like a summary sensor CSV."""
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    g_col = next(
        (cols_lower[k] for k in ("peak_g_force", "peak_g", "g_force") if k in cols_lower),
        None,
    ) or next(
        (cols_lower[k] for k in cols_lower if "peak_g" in k or "g_force" in k),
        None,
    )
    s_col = next(
        (
            cols_lower[k]
            for k in (
                "post_impact_stabilization_seconds",
                "stabilization_time_seconds",
                "stabilization_seconds",
                "stabilization_time",
            )
            if k in cols_lower
        ),
        None,
    ) or next(
        (cols_lower[k] for k in cols_lower if "stabilization" in k),
        None,
    )
    if not g_col or not s_col:
        return None
    dv_col = next(
        (cols_lower[k] for k in ("pre_impact_delta_v", "delta_v") if k in cols_lower),
        None,
    )
    lux_col = next(
        (cols_lower[k] for k in ("optical_lux_drop", "lux_drop") if k in cols_lower),
        None,
    )
    return g_col, s_col, dv_col, lux_col


def _process_summary_dataframe(df: pd.DataFrame, summary_cols: tuple) -> dict:
    """Build sensor_summary from a pre-summarized CSV (e.g. peak_g_force, stabilization_time_seconds)."""
    g_col, s_col, dv_col, lux_col = summary_cols
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    numeric_g = pd.to_numeric(df[g_col], errors="coerce")
    numeric_s = pd.to_numeric(df[s_col], errors="coerce")
    valid_mask = numeric_g.notna() & numeric_s.notna()
    if not valid_mask.any():
        raise SensorValidationError(
            f"Summary CSV columns '{g_col}' and '{s_col}' do not contain valid numeric values."
        )

    first_idx = valid_mask[valid_mask].index[0]
    peak_g = float(numeric_g.loc[first_idx])
    stab = float(numeric_s.loc[first_idx])
    if peak_g < 0 or stab < 0:
        raise SensorValidationError("Summary CSV peak_g_force and stabilization_time_seconds must be non-negative.")

    delta_v = None
    if dv_col is not None:
        dv_val = pd.to_numeric(df.loc[first_idx, dv_col], errors="coerce")
        if pd.notna(dv_val):
            delta_v = round(float(dv_val), 2)

    lux_drop = None
    if lux_col is not None:
        raw_lux = str(df.loc[first_idx, lux_col]).strip().lower()
        if raw_lux in ("true", "1", "yes"):
            lux_drop = True
        elif raw_lux in ("false", "0", "no"):
            lux_drop = False

    case_col = cols_lower.get("case_id")
    notes_col = cols_lower.get("notes")
    row_case_id = str(df.loc[first_idx, case_col]).strip() if case_col and pd.notna(df.loc[first_idx, case_col]) else None
    row_notes = str(df.loc[first_idx, notes_col]).strip() if notes_col and pd.notna(df.loc[first_idx, notes_col]) else None

    row_count = int(len(df))
    label = "Summary kinetic telemetry imported from uploaded CSV."
    if row_count > 1:
        row_tag = f" ({row_case_id})" if row_case_id else ""
        label += f" Applied row 1{row_tag} of {row_count} rows."

    events = [
        {
            "time_offset_seconds": 0.0,
            "event_name": "Sensor Summary Imported",
            "description": f"Pre-summarized kinetic telemetry loaded ({peak_g:.2f}g, {stab:.2f}s stabilization).",
        },
        {
            "time_offset_seconds": 0.0,
            "event_name": "Peak Impact Acceleration",
            "description": f"Recorded peak impact vector at {peak_g:.2f}g force.",
        },
        {
            "time_offset_seconds": round(stab, 3),
            "event_name": "Physical Stabilization",
            "description": f"Reported stabilization time after impact: {stab:.2f}s.",
        },
    ]

    res_summary = {
        "timeline_label": label,
        "sensor_schema": "summary_csv",
        "summary_row_count": row_count,
        "summary_row_case_id": row_case_id,
        "summary_notes": row_notes,
        "peak_g_force": round(peak_g, 2),
        "peak_acceleration": round(peak_g * 9.80665, 2),
        "peak_jerk_gs": None,
        "accel_variance": None,
        "gyro_variance": None,
        "sma": None,
        "peak_time_offset": 0.0,
        "pre_impact_delta_v": delta_v,
        "post_impact_stabilization_seconds": round(stab, 2),
        "optical_lux_drop": lux_drop,
        "lux_feature_available": lux_drop is not None,
        "gyro_feature_available": False,
        "sample_count": row_count,
        "recording_duration_seconds": None,
        "events": events,
    }

    from ml.classifiers.sensor_classifier import SensorClassifier
    clf = SensorClassifier()
    motion = clf.predict_from_summary(res_summary)
    res_summary["motion_classification"] = motion
    res_summary["predicted_motion_class"] = motion.get("predicted_motion_class")
    res_summary["motion_confidence"] = motion.get("confidence")
    res_summary["motion_probabilities"] = motion.get("probabilities")
    res_summary["classifier_status"] = motion.get("classifier_status") or motion.get("status")
    return res_summary


def _read_sensor_frame(csv_path: str) -> pd.DataFrame:
    """Read and check non-empty CSV or JSON sensor file."""
    if not os.path.exists(csv_path):
        raise SensorValidationError("Sensor file does not exist.")

    try:
        if csv_path.lower().endswith(".json"):
            df = pd.read_json(csv_path)
        else:
            df = pd.read_csv(csv_path)
    except (ValueError, OSError, pd.errors.ParserError, json.JSONDecodeError) as e:
        raise SensorValidationError(f"Failed to parse file: {str(e)}")

    if df.empty:
        raise SensorValidationError("Sensor log is empty.")
    return df


def validate_sensor_csv(csv_path: str):
    """
    Validates that the sensor CSV/JSON meets schema and sampling frequency (50Hz) requirements.
    Raises SensorValidationError if invalid.
    """
    df = _read_sensor_frame(csv_path)

    # 1. Column Validation (support both old short schema and new long schema)
    # Kinetic columns only. latitude/longitude/speed are optional and never imputed.
    short_cols = {"timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"}
    long_accel_gyro = {
        "timestamp",
        "accelerometer_x", "accelerometer_y", "accelerometer_z",
        "gyroscope_x", "gyroscope_y", "gyroscope_z",
    }

    has_short = sum(1 for col in short_cols if col in df.columns)
    has_long = sum(1 for col in long_accel_gyro if col in df.columns)

    if has_long >= has_short and has_long > 0:
        missing_cols = [col for col in long_accel_gyro if col not in df.columns]
        if missing_cols:
            raise SensorValidationError(f"Missing required sensor columns:\n" + "\n".join(missing_cols))

        df = df.rename(columns={
            "accelerometer_x": "accel_x",
            "accelerometer_y": "accel_y",
            "accelerometer_z": "accel_z",
            "gyroscope_x": "gyro_x",
            "gyroscope_y": "gyro_y",
            "gyroscope_z": "gyro_z"
        })
    elif has_short > 0:
        missing_cols = short_cols - set(df.columns)
        if missing_cols:
            raise SensorValidationError(f"Missing required sensor columns: {', '.join(missing_cols)}")
    else:
        raise SensorValidationError(
            "Missing required 50 Hz IMU columns (timestamp, accel_x/y/z, gyro_x/y/z) "
            "or summary columns (peak_g_force, stabilization_time_seconds)."
        )

    # 2. Check minimum length
    if len(df) < 10:
        raise SensorValidationError("Sensor log contains too few samples (minimum 10 required).")

    lux_available = "optical_lux" in df.columns
    if not lux_available:
        df["optical_lux"] = np.nan

    # 4. Frequency Validation (50Hz target -> ~20ms interval)
    timestamps = df["timestamp"].values
    time_diffs = np.diff(timestamps)
    
    if len(time_diffs) > 0:
        mean_diff = np.mean(time_diffs)
        # Calculate effective frequency: mean diff unit is assumed to be seconds.
        # If timestamps are in milliseconds, convert to seconds
        if mean_diff > 1.0:
            mean_diff = mean_diff / 1000.0
            
        freq = 1.0 / mean_diff if mean_diff > 0 else 0
        if freq < 40.0:  # Require at least 40Hz to allow for minor jitter
            raise SensorValidationError(
                f"Sampling rate is insufficient. Measured: {freq:.1f}Hz. Minimum required: 40Hz (50Hz target)."
            )
            
    return df

def process_sensor_data(csv_path: str) -> dict:
    """
    Processes sensor data to reconstruct the physical accident timeline and impact parameters.
    Supports both 50 Hz IMU logs and summary CSVs (peak_g_force + stabilization_time_seconds).
    """
    raw_df = _read_sensor_frame(csv_path)
    has_imu_cols = (
        {"accel_x", "accel_y", "accel_z"}.issubset(raw_df.columns)
        or {"accelerometer_x", "accelerometer_y", "accelerometer_z"}.issubset(raw_df.columns)
    )
    if not has_imu_cols:
        summary_cols = _find_summary_columns(raw_df)
        if summary_cols is not None:
            return _process_summary_dataframe(raw_df, summary_cols)

    df = validate_sensor_csv(csv_path)
    
    # Check timestamp unit (sec vs ms)
    timestamps = df["timestamp"].values
    is_ms = np.mean(np.diff(timestamps)) > 1.0
    if is_ms:
        time_sec = timestamps / 1000.0
    else:
        time_sec = timestamps
        
    # Relative time from start
    time_rel = time_sec - time_sec[0]

    accel_x = df["accel_x"].values
    accel_y = df["accel_y"].values
    accel_z = df["accel_z"].values
    lux = df["optical_lux"].values

    # Compute acceleration magnitude (assuming input is in m/s^2)
    a_mag = np.sqrt(accel_x**2 + accel_y**2 + accel_z**2)
    
    # Peak index
    peak_idx = int(np.argmax(a_mag))
    peak_val = float(a_mag[peak_idx])
    peak_time_rel = float(time_rel[peak_idx])
    peak_g = peak_val / 9.80665

    # 1. Pre-impact velocity change (integrate acceleration up to peak)
    # Delta V = sum(a * dt) for the 1.0 second before peak
    dt = np.diff(time_rel)
    dt = np.append(dt, dt[-1] if len(dt) > 0 else 0.02)
    
    pre_peak_mask = (time_rel <= peak_time_rel) & (time_rel >= max(0.0, peak_time_rel - 1.0))
    delta_v = float(np.sum(a_mag[pre_peak_mask] * dt[pre_peak_mask]))

    # 2. Post-impact stabilization time
    # Time after peak it takes for acceleration to remain below 1.5g (14.7 m/s^2) for at least 0.5s
    threshold_stable = 1.5 * 9.80665
    stable_time_rel = None
    
    for i in range(peak_idx, len(time_rel)):
        post_window = a_mag[i:]
        if np.all(post_window < threshold_stable):
            stable_time_rel = float(time_rel[i])
            break
            
    stabilization_duration = (stable_time_rel - peak_time_rel) if stable_time_rel is not None else None

    # Gyro / jerk / SMA — computed from measured samples, never invented.
    gyro_var = None
    gyro_available = all(c in df.columns for c in ("gyro_x", "gyro_y", "gyro_z"))
    if gyro_available:
        gyro_mag = np.sqrt(df["gyro_x"].values ** 2 + df["gyro_y"].values ** 2 + df["gyro_z"].values ** 2)
        if np.isfinite(gyro_mag).any():
            gyro_var = float(np.nanvar(gyro_mag))
        else:
            gyro_available = False
    accel_variance = float(np.var(a_mag))
    sma = float(np.mean(np.abs(accel_x) + np.abs(accel_y) + np.abs(accel_z)))
    if len(a_mag) > 1:
        jerk = np.diff(a_mag) / np.maximum(dt[:-1] if len(dt) == len(a_mag) else dt[: len(a_mag) - 1], 1e-6)
        peak_jerk_gs = float(np.max(np.abs(jerk)) / 9.80665) if len(jerk) else 0.0
    else:
        peak_jerk_gs = 0.0

    lux_available = bool(np.isfinite(lux).any())
    lux_drop_detected = None
    if lux_available:
        impact_window_mask = (time_rel >= peak_time_rel - 0.2) & (time_rel <= peak_time_rel + 0.2)
        lux_window = lux[impact_window_mask]
        lux_drop_detected = False
        if len(lux_window) > 0 and np.isfinite(lux_window).any():
            min_lux_window = float(np.nanmin(lux_window))
            if min_lux_window < 10.0:
                lux_drop_detected = True

    # 4. Construct Chronological Timeline Events
    events = [
        {
            "time_offset_seconds": 0.0,
            "event_name": "Sensor Log Started",
            "description": "Baseline monitoring initialized."
        }
    ]
    
    if lux_drop_detected is True:
        # Locate exact index of the drop
        drop_idx = int(np.argmin(lux[impact_window_mask]))
        drop_time = float(time_rel[impact_window_mask][drop_idx])
        events.append({
            "time_offset_seconds": round(drop_time, 3),
            "event_name": "Ambient Light Drop",
            "description": "Sudden drop in light levels detected, indicating coverage or impact occlusion."
        })
        
    events.append({
        "time_offset_seconds": round(peak_time_rel, 3),
        "event_name": "Peak Impact Acceleration",
        "description": f"Maximum physical impact vector measured at {peak_g:.2f}g force."
    })
    
    if stable_time_rel is not None:
        events.append({
            "time_offset_seconds": round(stable_time_rel, 3),
            "event_name": "Physical Stabilization",
            "description": f"Kinetic motion stabilized to baseline level (<1.5g) after {stabilization_duration:.2f}s."
        })
    else:
        events.append({
            "time_offset_seconds": round(float(time_rel[-1]), 3),
            "event_name": "Monitoring Concluded",
            "description": "Sensor log completed without satisfying stabilization criteria."
        })

    # Sort events by timestamp
    events = sorted(events, key=lambda x: x["time_offset_seconds"])

    stab_out = round(stabilization_duration, 2) if stabilization_duration is not None else None
    recording_duration = float(time_rel[-1]) if len(time_rel) else None
    res_summary = {
        "timeline_label": "Timeline reconstruction. This shows the physical impact window and stabilization profile measured by sensors.",
        "peak_g_force": round(peak_g, 2),
        "peak_acceleration": round(peak_val, 2),
        "peak_jerk_gs": round(peak_jerk_gs, 4),
        "accel_variance": round(accel_variance, 4),
        "gyro_variance": round(gyro_var, 4) if gyro_var is not None else None,
        "sma": round(sma, 4),
        "peak_time_offset": round(peak_time_rel, 3),
        "pre_impact_delta_v": round(delta_v, 2),
        "post_impact_stabilization_seconds": stab_out,
        "optical_lux_drop": lux_drop_detected,
        "lux_feature_available": lux_available,
        "gyro_feature_available": gyro_available,
        "sample_count": int(len(df)),
        "recording_duration_seconds": round(recording_duration, 3) if recording_duration is not None else None,
        "events": events
    }

    from ml.classifiers.sensor_classifier import SensorClassifier
    clf = SensorClassifier()
    motion = clf.predict_from_summary(res_summary)
    res_summary["motion_classification"] = motion
    res_summary["predicted_motion_class"] = motion.get("predicted_motion_class")
    res_summary["motion_confidence"] = motion.get("confidence")
    res_summary["motion_probabilities"] = motion.get("probabilities")
    res_summary["classifier_status"] = motion.get("classifier_status") or motion.get("status")

    return res_summary
