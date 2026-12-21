"""Pure Python FastF1 backend with disk caching and fast two-stage session loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import fastf1
import fastf1.plotting
from fastf1.internals.f1account import clear_token, get_token, token_manager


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

_schedule_cache: dict[int, pd.DataFrame] = {}
_session_cache: dict[tuple[int, str, str], fastf1.core.Session] = {}
_telemetry_loaded: set[tuple[int, str, str]] = set()


def init_cache() -> Path:
    """Enable local FastF1 disk cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    else:
        fastf1.Cache.enable_cache(str(CACHE_DIR))
    return CACHE_DIR


def has_valid_f1_auth() -> bool:
    """Return True if a valid stored F1 token or env credentials exist."""
    try:
        tok = token_manager.get_stored()
        if tok is not None and tok.is_valid():
            return True
    except Exception:
        pass
    return bool(os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))


def sign_in_f1(email: str, password: str) -> None:
    """Authenticate with Formula 1 account and persist the token via FastF1."""
    os.environ["F1_USERNAME"] = email.strip()
    os.environ["F1_PASSWORD"] = password
    try:
        get_token(force_renew=True)
    finally:
        os.environ.pop("F1_PASSWORD", None)


def sign_out_f1() -> None:
    """Clear stored F1 authentication token."""
    os.environ.pop("F1_USERNAME", None)
    os.environ.pop("F1_PASSWORD", None)
    clear_token()


def get_season_schedule(year: int) -> pd.DataFrame:
    """Fetch and cache the official F1 schedule for a season."""
    if year in _schedule_cache:
        return _schedule_cache[year]
    init_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    if "RoundNumber" in schedule.columns:
        schedule = schedule[schedule["RoundNumber"] > 0].copy()
    schedule = schedule.reset_index(drop=True)
    _schedule_cache[year] = schedule
    return schedule


def get_available_sessions(event_row: pd.Series) -> list[str]:
    """Return available session identifiers for an event row."""
    sessions: list[str] = []
    for idx in range(5, 0, -1):
        val = event_row.get(f"Session{idx}")
        if pd.notna(val) and str(val).strip() and str(val) != "None":
            sessions.append(str(val).strip())
    return sessions or ["Race", "Qualifying", "Practice 3", "Practice 2", "Practice 1"]


def load_session_fast(year: int, event_name: str, session_name: str) -> fastf1.core.Session:
    """Stage 1: load laps, results, weather, and messages (fast, skips heavy car telemetry)."""
    key = (year, event_name, session_name)
    if key in _session_cache:
        return _session_cache[key]
    init_cache()
    session = fastf1.get_session(year, event_name, session_name)
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    _session_cache[key] = session
    return session


def ensure_telemetry_loaded(year: int, event_name: str, session_name: str) -> fastf1.core.Session:
    """Load full session (laps, telemetry, weather, messages) in a single pass."""
    key = (year, event_name, session_name)
    if key in _session_cache and key in _telemetry_loaded:
        return _session_cache[key]
    init_cache()
    session = _session_cache.get(key) or fastf1.get_session(year, event_name, session_name)
    session.load(laps=True, telemetry=True, weather=True, messages=True)
    _session_cache[key] = session
    _telemetry_loaded.add(key)
    return session


def is_telemetry_loaded(year: int, event_name: str, session_name: str) -> bool:
    return (year, event_name, session_name) in _telemetry_loaded


def get_driver_list(session: fastf1.core.Session) -> list[str]:
    if session.results is not None and not session.results.empty:
        abbrs = [
            str(x) for x in session.results["Abbreviation"].dropna().tolist() if str(x).strip()
        ]
        if abbrs:
            return abbrs
    if session.laps is not None and not session.laps.empty:
        return sorted(session.laps["Driver"].dropna().unique().tolist())
    return []


def get_driver_color_safe(driver: str, session: fastf1.core.Session) -> str:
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
    try:
        return session.get_circuit_info()
    except Exception:
        return None


def format_laptime(td: Any) -> str:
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


def get_lap_telemetry(lap: fastf1.core.Lap) -> pd.DataFrame | None:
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
    """Distance-aligned time delta (cmp_time - ref_time) in seconds."""
    ref_d = tel_ref["Distance"].to_numpy(dtype=float)
    ref_t = tel_ref["Time"].dt.total_seconds().to_numpy(dtype=float)
    cmp_d = tel_cmp["Distance"].to_numpy(dtype=float)
    cmp_t = tel_cmp["Time"].dt.total_seconds().to_numpy(dtype=float)

    ref_t = ref_t - ref_t[0]
    cmp_t = cmp_t - cmp_t[0]

    ref_order = np.argsort(ref_d)
    cmp_order = np.argsort(cmp_d)
    ref_d, ref_t = ref_d[ref_order], ref_t[ref_order]
    cmp_d, cmp_t = cmp_d[cmp_order], cmp_t[cmp_order]

    max_dist = min(ref_d[-1], cmp_d[-1])
    min_dist = max(ref_d[0], cmp_d[0])
    grid = np.linspace(min_dist, max_dist, 600)

    t_ref_interp = np.interp(grid, ref_d, ref_t)
    t_cmp_interp = np.interp(grid, cmp_d, cmp_t)
    return grid, (t_cmp_interp - t_ref_interp)


def get_power_unit_for_team(team_name: str) -> str:
    """Map an F1 constructor name to its Power Unit manufacturer."""
    t = team_name.lower()
    if any(k in t for k in ("red bull", "rb", "alphatauri", "toro rosso", "racing bulls")):
        return "HONDA RBPT"
    if any(k in t for k in ("ferrari", "haas", "sauber", "alfa romeo")):
        return "FERRARI"
    if any(k in t for k in ("alpine", "renault")):
        return "RENAULT"
    return "MERCEDES"


def rotate_xy(x: np.ndarray, y: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    return x * cos_a - y * sin_a, x * sin_a + y * cos_a
