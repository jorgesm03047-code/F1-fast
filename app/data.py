"""Data loading, caching, and telemetry processing helpers built on FastF1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import fastf1
import fastf1.plotting


CACHE_DIR = Path(__file__).resolve().parent.parent / ".fastf1_cache"

FALLBACK_COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFF200",
    "HARD": "#EBEBEB",
    "INTERMEDIATE": "#39B54A",
    "WET": "#00AEEF",
    "UNKNOWN": "#888888",
    "TEST_UNKNOWN": "#888888",
}

SESSION_LABELS: dict[str, str] = {
    "Race": "Carrera (R)",
    "Qualifying": "Clasificación (Q)",
    "Sprint": "Sprint (S)",
    "Sprint Qualifying": "Clasificación Sprint (SQ)",
    "Sprint Shootout": "Sprint Shootout (SS)",
    "Practice 1": "Práctica Libre 1 (FP1)",
    "Practice 2": "Práctica Libre 2 (FP2)",
    "Practice 3": "Práctica Libre 3 (FP3)",
}


def init_cache() -> Path:
    """Ensure the local FastF1 disk cache directory exists and is enabled."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    return CACHE_DIR


def get_cache_stats() -> tuple[int, float]:
    """Return (file_count, total_size_mb) for the local FastF1 cache."""
    if not CACHE_DIR.exists():
        return 0, 0.0
    files = [p for p in CACHE_DIR.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    return len(files), total_bytes / (1024 * 1024)


def clear_local_cache() -> None:
    """Clear the FastF1 disk cache and Streamlit in-memory caches."""
    if CACHE_DIR.exists():
        fastf1.Cache.clear_cache(str(CACHE_DIR))
    st.cache_data.clear()
    st.cache_resource.clear()


@st.cache_data(show_spinner=False, ttl=3600)
def get_season_schedule(year: int) -> pd.DataFrame:
    """Fetch the official F1 event schedule for a given season."""
    init_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    if "RoundNumber" in schedule.columns:
        schedule = schedule[schedule["RoundNumber"] > 0].copy()
    return schedule.reset_index(drop=True)


def get_available_sessions(event_row: pd.Series) -> list[str]:
    """Return available session names for a given schedule event row."""
    sessions: list[str] = []
    for idx in range(5, 0, -1):
        col = f"Session{idx}"
        val = event_row.get(col)
        if pd.notna(val) and str(val).strip() and str(val) != "None":
            sessions.append(str(val).strip())
    return sessions or ["Race", "Qualifying", "Practice 3", "Practice 2", "Practice 1"]


@st.cache_resource(show_spinner=False)
def load_f1_session(year: int, event_name: str, session_name: str) -> fastf1.core.Session:
    """Load a full FastF1 session (laps, telemetry, weather, race control)."""
    init_cache()
    session = fastf1.get_session(year, event_name, session_name)
    session.load(laps=True, telemetry=True, weather=True, messages=True)
    return session


def get_driver_color_safe(driver: str, session: fastf1.core.Session) -> str:
    """Return the official hex color for a driver, with safe fallback."""
    try:
        color = fastf1.plotting.get_driver_color(driver, session=session)
        if color:
            return color
    except Exception:
        pass
    try:
        results = session.results
        if results is not None and not results.empty:
            match = results[results["Abbreviation"] == driver]
            if not match.empty:
                raw = str(match.iloc[0].get("TeamColor", "")).strip()
                if raw and raw.lower() != "nan":
                    return raw if raw.startswith("#") else f"#{raw}"
    except Exception:
        pass
    return "#38BDF8"


def get_compound_color_safe(compound: str, session: fastf1.core.Session | None = None) -> str:
    """Return the official Pirelli tyre compound color."""
    comp_key = str(compound).upper().strip()
    if session is not None:
        try:
            color = fastf1.plotting.get_compound_color(comp_key, session=session)
            if color:
                return color
        except Exception:
            pass
    return FALLBACK_COMPOUND_COLORS.get(comp_key, "#888888")


def get_circuit_info_safe(session: fastf1.core.Session) -> Any | None:
    """Safely retrieve circuit info (corners, rotation) if available."""
    try:
        return session.get_circuit_info()
    except Exception:
        return None


def format_laptime(td: Any) -> str:
    """Format a pandas Timedelta as M:SS.mmm."""
    if pd.isna(td):
        return "—"
    if not isinstance(td, pd.Timedelta):
        try:
            td = pd.to_timedelta(td)
        except Exception:
            return str(td)
    total_seconds = td.total_seconds()
    if total_seconds < 0:
        return "—"
    minutes = int(total_seconds // 60)
    seconds = total_seconds % 60
    if minutes > 0:
        return f"{minutes}:{seconds:06.3f}"
    return f"{seconds:06.3f}s"


def get_driver_list(session: fastf1.core.Session) -> list[str]:
    """Return ordered list of driver abbreviations for the session."""
    if session.results is not None and not session.results.empty:
        abbrs = [
            str(x)
            for x in session.results["Abbreviation"].dropna().tolist()
            if str(x).strip()
        ]
        if abbrs:
            return abbrs
    if session.laps is not None and not session.laps.empty:
        return sorted(session.laps["Driver"].dropna().unique().tolist())
    return []


def get_lap_telemetry(lap: fastf1.core.Lap) -> pd.DataFrame | None:
    """Return merged telemetry with Distance column for a single lap."""
    try:
        tel = lap.get_telemetry()
        if tel is None or tel.empty:
            tel = lap.get_car_data().add_distance()
        elif "Distance" not in tel.columns:
            tel = tel.add_distance()
        return tel.reset_index(drop=True)
    except Exception:
        return None


def compute_telemetry_delta(
    tel_ref: pd.DataFrame, tel_cmp: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Compute distance-aligned time delta (cmp_time - ref_time) in seconds.

    Positive values mean `ref` is ahead (faster); negative values mean `cmp` is ahead.
    """
    ref_d = tel_ref["Distance"].to_numpy(dtype=float)
    ref_t = tel_ref["Time"].dt.total_seconds().to_numpy(dtype=float)
    cmp_d = tel_cmp["Distance"].to_numpy(dtype=float)
    cmp_t = tel_cmp["Time"].dt.total_seconds().to_numpy(dtype=float)

    # Normalize each lap's telemetry clock to start at 0s
    ref_t = ref_t - ref_t[0]
    cmp_t = cmp_t - cmp_t[0]

    # Ensure strictly increasing distance for interpolation
    ref_order = np.argsort(ref_d)
    cmp_order = np.argsort(cmp_d)
    ref_d, ref_t = ref_d[ref_order], ref_t[ref_order]
    cmp_d, cmp_t = cmp_d[cmp_order], cmp_t[cmp_order]

    max_dist = min(ref_d[-1], cmp_d[-1])
    min_dist = max(ref_d[0], cmp_d[0])
    grid = np.linspace(min_dist, max_dist, 600)

    t_ref_interp = np.interp(grid, ref_d, ref_t)
    t_cmp_interp = np.interp(grid, cmp_d, cmp_t)
    delta_sec = t_cmp_interp - t_ref_interp
    return grid, delta_sec


def rotate_xy(x: np.ndarray, y: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate track X/Y coordinates by angle_deg (from circuit_info.rotation)."""
    rad = np.deg2rad(angle_deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    rx = x * cos_a - y * sin_a
    ry = x * sin_a + y * cos_a
    return rx, ry
