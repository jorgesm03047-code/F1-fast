"""Vectorized 60-FPS race replay engine powered by FastF1 + NumPy.

Pre-computes all 20 cars' 3D coordinates (X, Y, Z), car telemetry (Speed,
Throttle, Brake, Gear, DRS), track centerline geometry, and per-frame timing
tower state in a background thread so real-time playback runs in <0.5 ms/frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.backend import (
    get_circuit_info_safe,
    get_compound_color_safe,
    get_driver_color_safe,
    get_driver_list,
    get_lap_telemetry,
    rotate_xy,
)


@dataclass
class ReplayData:
    """Compact, pre-interpolated race replay package for 60 FPS playback."""

    event_name: str
    year: int
    session_name: str
    drivers: list[str]
    driver_colors: dict[str, str]
    driver_teams: dict[str, str]
    driver_headshots: dict[str, str]

    # Timeline in seconds from session start (shape: [T])
    times: np.ndarray
    t_start: float
    t_end: float

    # Telemetry tensor shape: [T, N_drivers, 10]
    # Channels: 0:X, 1:Y, 2:Z, 3:Speed, 4:Throttle, 5:Brake, 6:Gear, 7:DRS, 8:Yaw(rad), 9:RPM
    frames: np.ndarray
    # Active mask shape: [T, N_drivers] (True when car has valid position)
    active: np.ndarray

    # Per-frame lap number [T, N_drivers] and compound index [T, N_drivers]
    lap_numbers: np.ndarray
    compound_names: list[str]
    compound_idx: np.ndarray
    positions: np.ndarray  # [T, N_drivers] official/estimated race position (1..20)

    # Normalized 3D track centerline [M, 3] & reference lap speed [M] for GPU mesh rendering
    track_xyz: np.ndarray
    track_speed: np.ndarray
    # Corner markers: list of (x, y, z, label)
    corners_3d: list[tuple[float, float, float, str]]

    # Pre-extracted fastest lap telemetry per driver for zero-lag H2H tab
    fastest_laps: dict[str, tuple[pd.DataFrame, Any]]
    circuit_info: Any | None
    total_laps: int


def _normalize_xyz(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cx: float,
    cy: float,
    zmin: float,
    scale: float,
    z_exaggeration: float = 2.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx = (x - cx) * scale
    ny = (y - cy) * scale
    nz = (z - zmin) * scale * z_exaggeration
    return nx, ny, nz


def build_replay_data(
    session: Any,
    year: int,
    session_name: str,
    sample_hz: float = 4.0,
) -> ReplayData:
    """Build a compact ReplayData tensor from a loaded FastF1 session (with telemetry)."""
    drivers = get_driver_list(session)
    circuit_info = get_circuit_info_safe(session)
    rotation = float(getattr(circuit_info, "rotation", 0.0) or 0.0)

    driver_colors = {d: get_driver_color_safe(d, session) for d in drivers}
    driver_teams: dict[str, str] = {}
    driver_headshots: dict[str, str] = {}
    if session.results is not None and not session.results.empty:
        for _, r in session.results.iterrows():
            abbr = str(r.get("Abbreviation", "")).strip()
            if abbr:
                driver_teams[abbr] = str(r.get("TeamName", ""))
                hs = str(r.get("HeadshotUrl", "") or "").strip()
                if hs.startswith("http"):
                    driver_headshots[abbr] = hs

    # 1. Pre-extract fastest lap telemetry for each driver + build master track geometry
    fastest_laps: dict[str, tuple[pd.DataFrame, Any]] = {}
    ref_track_tel: pd.DataFrame | None = None

    for drv in drivers:
        try:
            dlaps = session.laps.pick_drivers(drv)
            fl = dlaps.pick_fastest()
            if fl is not None:
                tel = get_lap_telemetry(fl)
                if tel is not None and not tel.empty:
                    fastest_laps[drv] = (tel, fl)
                    if ref_track_tel is None and "X" in tel.columns and "Y" in tel.columns:
                        ref_track_tel = tel
        except Exception:
            continue

    # Compute normalization transform from the reference lap
    if ref_track_tel is not None:
        rx, ry = rotate_xy(
            ref_track_tel["X"].to_numpy(dtype=float),
            ref_track_tel["Y"].to_numpy(dtype=float),
            rotation,
        )
        rz = (
            ref_track_tel["Z"].to_numpy(dtype=float)
            if "Z" in ref_track_tel.columns
            else np.zeros_like(rx)
        )
        cx = float((np.nanmin(rx) + np.nanmax(rx)) * 0.5)
        cy = float((np.nanmin(ry) + np.nanmax(ry)) * 0.5)
        zmin = float(np.nanmin(rz)) if np.isfinite(np.nanmin(rz)) else 0.0
        span = max(float(np.nanmax(rx) - np.nanmin(rx)), float(np.nanmax(ry) - np.nanmin(ry)), 1.0)
        scale = 200.0 / span

        tx, ty, tz = _normalize_xyz(rx, ry, rz, cx, cy, zmin, scale)
        # Close the loop cleanly
        track_xyz = np.column_stack([np.append(tx, tx[0]), np.append(ty, ty[0]), np.append(tz, tz[0])]).astype(
            np.float32
        )
        if "Speed" in ref_track_tel.columns:
            sp = ref_track_tel["Speed"].to_numpy(dtype=np.float32)
            track_speed = np.append(sp, sp[0]).astype(np.float32)
        else:
            track_speed = np.full(len(track_xyz), 200.0, dtype=np.float32)
    else:
        cx = cy = zmin = 0.0
        scale = 0.02
        track_xyz = np.zeros((2, 3), dtype=np.float32)
        track_speed = np.zeros(2, dtype=np.float32)

    # Corner 3D markers
    corners_3d: list[tuple[float, float, float, str]] = []
    if circuit_info is not None and hasattr(circuit_info, "corners") and not circuit_info.corners.empty:
        c_df = circuit_info.corners
        crx, cry = rotate_xy(
            c_df["X"].to_numpy(dtype=float),
            c_df["Y"].to_numpy(dtype=float),
            rotation,
        )
        cnx, cny, _ = _normalize_xyz(crx, cry, np.zeros_like(crx), cx, cy, zmin, scale)
        for x_val, y_val, num, let in zip(cnx, cny, c_df["Number"], c_df["Letter"]):
            # Find nearest track Z for corner height
            if len(track_xyz) > 2:
                d2 = (track_xyz[:, 0] - x_val) ** 2 + (track_xyz[:, 1] - y_val) ** 2
                z_val = float(track_xyz[int(np.argmin(d2)), 2]) + 1.8
            else:
                z_val = 1.8
            corners_3d.append((float(x_val), float(y_val), z_val, f"T{int(num)}{str(let)}"))

    # 2. Determine global replay timeline [t_start, t_end] anchored to SessionTime (seconds)
    # Start right at lights-out / Lap 1 start (skipping dead pre-race grid wait)
    laps_df = session.laps
    if laps_df is not None and not laps_df.empty and "LapStartTime" in laps_df.columns:
        lap1 = laps_df[laps_df["LapNumber"] == 1]["LapStartTime"].dropna()
        valid_starts = lap1 if not lap1.empty else laps_df["LapStartTime"].dropna()
        valid_ends = laps_df["Time"].dropna()
        t_start = float(valid_starts.min().total_seconds()) if not valid_starts.empty else 0.0
        t_end = float(valid_ends.max().total_seconds()) if not valid_ends.empty else t_start + 3600.0
    else:
        t_start, t_end = 0.0, 600.0

    if t_end <= t_start:
        t_end = t_start + 300.0

    # High-resolution 6 Hz master timeline for frame-accurate sync between map, data, and sound
    duration = t_end - t_start
    n_frames = int(np.clip(duration * max(sample_hz, 6.0), 180, 36000))
    times = np.linspace(t_start, t_end, n_frames, dtype=np.float64)

    n_drv = len(drivers)
    frames = np.zeros((n_frames, n_drv, 10), dtype=np.float32)
    active = np.zeros((n_frames, n_drv), dtype=bool)
    lap_numbers = np.zeros((n_frames, n_drv), dtype=np.int16)
    positions = np.full((n_frames, n_drv), n_drv, dtype=np.int16)

    compound_names = ["UNKNOWN", "SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
    comp_to_idx = {c: i for i, c in enumerate(compound_names)}
    compound_idx = np.zeros((n_frames, n_drv), dtype=np.int8)

    # Map driver abbreviation -> driver number (keys of session.pos_data / session.car_data)
    abbr_to_num: dict[str, str] = {}
    if session.results is not None and not session.results.empty:
        for drv_num, row in session.results.iterrows():
            abbr = str(row.get("Abbreviation", "")).strip()
            if abbr:
                abbr_to_num[abbr] = str(drv_num)

    pos_dict = getattr(session, "pos_data", {}) or {}
    car_dict = getattr(session, "car_data", {}) or {}

    for d_idx, drv in enumerate(drivers):
        drv_num = abbr_to_num.get(drv)
        if not drv_num:
            dl = laps_df.pick_drivers(drv) if laps_df is not None else pd.DataFrame()
            if not dl.empty and "DriverNumber" in dl.columns:
                drv_num = str(dl["DriverNumber"].iloc[0])

        # Position data (X, Y, Z) — prefer SessionTime so pos_data & car_data share exact clock
        p_df = pos_dict.get(drv_num) if drv_num else None
        p_tcol = "SessionTime" if (p_df is not None and "SessionTime" in p_df.columns) else "Time"
        if p_df is not None and not p_df.empty and p_tcol in p_df.columns:
            p_clean = p_df.dropna(subset=[p_tcol, "X", "Y"])
            if len(p_clean) >= 2:
                pt = p_clean[p_tcol].dt.total_seconds().to_numpy(dtype=np.float64)
                order = np.argsort(pt)
                pt = pt[order]
                px = p_clean["X"].to_numpy(dtype=np.float64)[order]
                py = p_clean["Y"].to_numpy(dtype=np.float64)[order]
                pz = (
                    p_clean["Z"].to_numpy(dtype=np.float64)[order]
                    if "Z" in p_clean.columns
                    else np.zeros_like(px)
                )
                rx, ry = rotate_xy(px, py, rotation)
                nx, ny, nz = _normalize_xyz(rx, ry, pz, cx, cy, zmin, scale)

                ix = np.interp(times, pt, nx)
                iy = np.interp(times, pt, ny)
                iz = np.interp(times, pt, nz)
                frames[:, d_idx, 0] = ix
                frames[:, d_idx, 1] = iy
                frames[:, d_idx, 2] = iz
                active[:, d_idx] = (times >= pt[0]) & (times <= pt[-1])

                # Compute smooth heading yaw (radians) along trajectory
                dx = np.gradient(ix)
                dy = np.gradient(iy)
                moving = (dx * dx + dy * dy) > 1e-6
                yaw = np.arctan2(dy, dx)
                if moving.any():
                    yaw_series = pd.Series(np.where(moving, yaw, np.nan)).ffill().bfill().fillna(0.0)
                    frames[:, d_idx, 8] = yaw_series.to_numpy(dtype=np.float32)

        # Car telemetry (Speed, Throttle, Brake, Gear, DRS, RPM) — same SessionTime clock!
        c_df = car_dict.get(drv_num) if drv_num else None
        c_tcol = "SessionTime" if (c_df is not None and "SessionTime" in c_df.columns) else "Time"
        if c_df is not None and not c_df.empty and c_tcol in c_df.columns:
            c_clean = c_df.dropna(subset=[c_tcol])
            if len(c_clean) >= 2:
                ct = c_clean[c_tcol].dt.total_seconds().to_numpy(dtype=np.float64)
                order = np.argsort(ct)
                ct = ct[order]
                if "Speed" in c_clean.columns:
                    frames[:, d_idx, 3] = np.interp(times, ct, c_clean["Speed"].to_numpy(dtype=np.float64)[order])
                if "Throttle" in c_clean.columns:
                    frames[:, d_idx, 4] = np.interp(times, ct, c_clean["Throttle"].to_numpy(dtype=np.float64)[order])
                if "Brake" in c_clean.columns:
                    frames[:, d_idx, 5] = np.interp(
                        times, ct, c_clean["Brake"].astype(float).to_numpy(dtype=np.float64)[order] * 100.0
                    )
                if "nGear" in c_clean.columns:
                    # Nearest-neighbor step for discrete gear
                    idx_g = np.clip(np.searchsorted(ct, times, side="right") - 1, 0, len(ct) - 1)
                    frames[:, d_idx, 6] = c_clean["nGear"].to_numpy(dtype=np.float32)[order][idx_g]
                if "DRS" in c_clean.columns:
                    idx_d = np.clip(np.searchsorted(ct, times, side="right") - 1, 0, len(ct) - 1)
                    drs_raw = c_clean["DRS"].to_numpy(dtype=np.float32)[order][idx_d]
                    frames[:, d_idx, 7] = (drs_raw >= 10).astype(np.float32)
                if "RPM" in c_clean.columns:
                    frames[:, d_idx, 9] = np.interp(times, ct, c_clean["RPM"].to_numpy(dtype=np.float64)[order])

        # Per-lap metadata (LapNumber, Compound, Position)
        if laps_df is not None and not laps_df.empty:
            dl = laps_df.pick_drivers(drv).dropna(subset=["LapStartTime"]).sort_values("LapStartTime")
            if not dl.empty:
                lt = dl["LapStartTime"].dt.total_seconds().to_numpy(dtype=np.float64)
                idx_l = np.clip(np.searchsorted(lt, times, side="right") - 1, 0, len(lt) - 1)
                before_start = times < lt[0]

                lnums = dl["LapNumber"].fillna(1).to_numpy(dtype=np.int16)[idx_l]
                lnums[before_start] = 1
                lap_numbers[:, d_idx] = lnums

                comps = [
                    comp_to_idx.get(str(c).upper().strip(), 0)
                    for c in dl["Compound"].fillna("UNKNOWN").tolist()
                ]
                compound_idx[:, d_idx] = np.array(comps, dtype=np.int8)[idx_l]

                if "Position" in dl.columns and dl["Position"].notna().any():
                    pos_vals = dl["Position"].ffill().bfill().fillna(d_idx + 1).to_numpy(dtype=np.int16)[idx_l]
                    positions[:, d_idx] = pos_vals
                else:
                    positions[:, d_idx] = d_idx + 1

    total_laps = int(getattr(session, "total_laps", 0) or (lap_numbers.max() if lap_numbers.size else 0))

    return ReplayData(
        event_name=str(session.event["EventName"]),
        year=year,
        session_name=session_name,
        drivers=drivers,
        driver_colors=driver_colors,
        driver_teams=driver_teams,
        driver_headshots=driver_headshots,
        times=times,
        t_start=t_start,
        t_end=t_end,
        frames=frames,
        active=active,
        lap_numbers=lap_numbers,
        compound_names=compound_names,
        compound_idx=compound_idx,
        positions=positions,
        track_xyz=track_xyz,
        track_speed=track_speed,
        corners_3d=corners_3d,
        fastest_laps=fastest_laps,
        circuit_info=circuit_info,
        total_laps=total_laps,
    )


def sample_replay_frame(replay: ReplayData, t_sec: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Return linearly interpolated (frame [N_drv, 8], active [N_drv], nearest_idx) at time t_sec."""
    times = replay.times
    if t_sec <= times[0]:
        return replay.frames[0], replay.active[0], 0
    if t_sec >= times[-1]:
        idx = len(times) - 1
        return replay.frames[idx], replay.active[idx], idx

    hi = int(np.searchsorted(times, t_sec, side="right"))
    lo = max(hi - 1, 0)
    hi = min(hi, len(times) - 1)
    dt = times[hi] - times[lo]
    alpha = float((t_sec - times[lo]) / dt) if dt > 1e-9 else 0.0

    f_lo = replay.frames[lo]
    f_hi = replay.frames[hi]
    interp = f_lo + alpha * (f_hi - f_lo)
    # Keep discrete gear & DRS crisp, and interpolate yaw across -pi/pi wrap cleanly
    interp[:, 6] = f_lo[:, 6]
    interp[:, 7] = f_lo[:, 7]
    dyaw = np.arctan2(np.sin(f_hi[:, 8] - f_lo[:, 8]), np.cos(f_hi[:, 8] - f_lo[:, 8]))
    interp[:, 8] = f_lo[:, 8] + alpha * dyaw
    return interp, replay.active[lo], lo
