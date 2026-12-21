"""Real sample-based F1 engine audio engine (Assetto Corsa style steady-grain pitch shifting).

Extracts the cleanest steady-RPM audio grain (~0.45 s, zero random gear shifts)
from each real YouTube F1 onboard WAV (RB21 Honda, Ferrari, Mercedes, Renault)
and plays the REAL recorded audio samples pitch-shifted 1:1 by the car's live
FastF1 RPM, crossfading to the real off-throttle RB21 recording on braking/lift-off
and triggering ignition cuts on live upshifts and blips on live downshifts.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import QIODevice
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

from app.backend import CACHE_DIR

SAMPLE_RATE = 44100
AUDIO_DIR = CACHE_DIR / "audio"

PU_FILE_MAP: dict[str, str] = {
    "HONDA RBPT": "honda.wav",
    "FERRARI": "ferrari.wav",
    "MERCEDES": "mercedes.wav",
    "RENAULT": "renault.wav",
}


def get_power_unit_for_team(team_name: str) -> str:
    t = team_name.lower()
    if any(k in t for k in ("red bull", "rb", "alphatauri", "toro rosso", "racing bulls")):
        return "HONDA RBPT"
    if any(k in t for k in ("ferrari", "haas", "sauber", "alfa romeo")):
        return "FERRARI"
    if any(k in t for k in ("alpine", "renault")):
        return "RENAULT"
    return "MERCEDES"


def _extract_steady_grain(path: Path, prefer_high_rpm: bool = True) -> tuple[np.ndarray, float] | None:
    """Find the cleanest ~0.45s steady-RPM window inside a real F1 WAV and make a seamless loop.

    Returns (loop_samples_float32, estimated_base_rpm).
    """
    if not path.exists() or path.stat().st_size < 16000:
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if wf.getnchannels() == 2:
                data = data.reshape(-1, 2).mean(axis=1)
    except Exception:
        return None

    win_len = int(SAMPLE_RATE * 0.55)
    hop = int(SAMPLE_RATE * 0.15)
    if len(data) < win_len + 1000:
        return None

    best_score = -1e9
    best_start = 0
    best_rpm = 10500.0

    # Scan windows to find loudest, steadiest-pitch engine note (no gear shift inside!)
    sub_n = int(SAMPLE_RATE * 0.12)
    for start in range(0, len(data) - win_len, hop):
        seg = data[start : start + win_len]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.04:
            continue

        # Measure dominant V6 peak in 3 sub-slices to verify pitch is steady (no shift)
        peaks = []
        for s_off in (0, win_len // 2 - sub_n // 2, win_len - sub_n):
            chunk = seg[s_off : s_off + sub_n] * np.hanning(sub_n)
            spec = np.abs(np.fft.rfft(chunk))
            freqs = np.fft.rfftfreq(sub_n, 1.0 / SAMPLE_RATE)
            band = (freqs >= 240.0) & (freqs <= 720.0)
            if np.any(band):
                peaks.append(float(freqs[band][int(np.argmax(spec[band]))]))
        if len(peaks) < 3:
            continue
        p_mean = float(np.mean(peaks))
        p_std = float(np.std(peaks))
        est_rpm = float(np.clip(p_mean * 20.0, 6500.0, 12800.0))

        # Prefer steady pitch (low std) + strong engine loudness
        rpm_bonus = (est_rpm / 12000.0) if prefer_high_rpm else (1.0 - abs(est_rpm - 8200.0) / 6000.0)
        score = rms * 2.5 + rpm_bonus * 0.6 - (p_std / max(p_mean, 1.0)) * 8.0
        if score > best_score:
            best_score = score
            best_start = start
            best_rpm = est_rpm

    grain = data[best_start : best_start + win_len].copy()
    peak_amp = float(np.max(np.abs(grain)))
    if peak_amp > 1e-4:
        grain = grain / peak_amp * 0.85

    # Seamless crossfade tail into head so looping has zero clicks!
    xfade = int(SAMPLE_RATE * 0.10)
    ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
    grain[:xfade] = grain[:xfade] * ramp + grain[-xfade:] * (1.0 - ramp)
    grain = grain[:-xfade]
    return grain, best_rpm


class F1AudioEngine:
    """Real recorded F1 onboard audio player with 1:1 live RPM pitch-shifting & on/off crossfade."""

    def __init__(self) -> None:
        self._enabled = True
        self._sink: QAudioSink | None = None
        self._io: QIODevice | None = None

        # pu -> (grain_float32, base_rpm)
        self._on_grains: dict[str, tuple[np.ndarray, float]] = {}
        self._off_grains: dict[str, tuple[np.ndarray, float]] = {}

        self._on_cursor = 0.0
        self._off_cursor = 0.0
        self._cur_rpm = 5500.0
        self._cur_thr = 0.0
        self._prev_gear = 1
        self._shift_cut = 0
        self._blip_samples = 0
        self._volume = 0.72
        self._load_all_grains()

    def _load_all_grains(self) -> None:
        for pu, fname in PU_FILE_MAP.items():
            on_res = _extract_steady_grain(AUDIO_DIR / fname, prefer_high_rpm=True)
            if on_res is not None:
                self._on_grains[pu] = on_res
            off_res = _extract_steady_grain(AUDIO_DIR / fname.replace(".wav", "_off.wav"), prefer_high_rpm=False)
            if off_res is not None:
                self._off_grains[pu] = off_res

    def has_real_sample(self, team_name: str) -> bool:
        return get_power_unit_for_team(team_name) in self._on_grains

    def start(self) -> None:
        if self._sink is not None:
            return
        try:
            out_dev = QMediaDevices.defaultAudioOutput()
            if out_dev.isNull():
                return
            fmt = QAudioFormat()
            fmt.setSampleRate(SAMPLE_RATE)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            self._sink = QAudioSink(out_dev, fmt)
            self._sink.setBufferSize(6144)
            self._io = self._sink.start()
        except Exception:
            self._sink = None
            self._io = None

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled and self._sink is not None:
            self._sink.suspend()
        elif enabled and self._sink is not None:
            self._sink.resume()

    @staticmethod
    def _sample_loop(grain: np.ndarray, cursor: float, rates: np.ndarray) -> tuple[np.ndarray, float]:
        n_len = len(grain)
        pos = (cursor + np.cumsum(rates)) % n_len
        idx0 = pos.astype(np.int64)
        idx1 = (idx0 + 1) % n_len
        frac = (pos - idx0).astype(np.float32)
        out = grain[idx0] * (1.0 - frac) + grain[idx1] * frac
        return out, float(pos[-1])

    def _render_chunk(
        self, n_samples: int, rpm: float, throttle: float, brake: float, gear: int, team_name: str
    ) -> bytes:
        pu = get_power_unit_for_team(team_name)
        on_entry = self._on_grains.get(pu)
        if on_entry is None and self._on_grains:
            on_entry = next(iter(self._on_grains.values()))
        if on_entry is None:
            return bytes(n_samples * 2)

        target_rpm = float(np.clip(rpm if rpm > 500 else 4500.0, 3800.0, 13600.0))
        target_thr = float(np.clip(throttle / 100.0, 0.0, 1.0))

        # Exact live gear-shift events (upshift cut / downshift blip)
        if gear != self._prev_gear and gear > 0 and self._prev_gear > 0:
            if gear > self._prev_gear:
                self._shift_cut = int(SAMPLE_RATE * 0.035)
            else:
                self._blip_samples = int(SAMPLE_RATE * 0.050)
        self._prev_gear = gear

        rpm_vec = np.linspace(self._cur_rpm, target_rpm, n_samples, dtype=np.float64)
        thr_vec = np.linspace(self._cur_thr, target_thr, n_samples, dtype=np.float32)
        self._cur_rpm = target_rpm
        self._cur_thr = target_thr

        if self._blip_samples > 0:
            bl = min(self._blip_samples, n_samples)
            rpm_vec[:bl] += 900.0
            thr_vec[:bl] = np.maximum(thr_vec[:bl], 0.50)
            self._blip_samples -= bl

        # Pitch-shift the REAL recorded engine grain 1:1 with live RPM!
        on_grain, on_base_rpm = on_entry
        on_rates = np.clip(rpm_vec / on_base_rpm, 0.42, 1.55)
        sig_on, self._on_cursor = self._sample_loop(on_grain, self._on_cursor, on_rates)

        # Crossfade smoothly to the REAL off-throttle RB21 recording when lifting/braking!
        off_entry = self._off_grains.get(pu)
        if off_entry is not None:
            off_grain, off_base_rpm = off_entry
            off_rates = np.clip(rpm_vec / off_base_rpm, 0.42, 1.45)
            sig_off, self._off_cursor = self._sample_loop(off_grain, self._off_cursor, off_rates)
            blend = np.clip(thr_vec * 1.6, 0.0, 1.0)
            sig = sig_on * blend + sig_off * (1.0 - blend)
        else:
            sig = sig_on

        gain = (0.45 + 0.55 * thr_vec) * self._volume
        sig = sig * gain

        if self._shift_cut > 0:
            cut = min(self._shift_cut, n_samples)
            sig[:cut] *= 0.16
            self._shift_cut -= cut

        out = np.clip(sig, -0.95, 0.95)
        return (out * 32767.0).astype(np.int16).tobytes()

    def update(
        self,
        rpm: float,
        throttle: float,
        brake: float,
        gear: int,
        team_name: str,
        playing: bool,
        speed_mult: float = 1.0,
    ) -> None:
        active = self._enabled and playing and speed_mult <= 4.0
        if not active:
            if self._sink is not None:
                self._sink.suspend()
            return
        if self._sink is None:
            self.start()
        if self._sink is None or self._io is None:
            return
        self._sink.resume()
        free = self._sink.bytesFree()
        if free >= 1024:
            n_samples = min(free // 2, 1536)
            pcm = self._render_chunk(n_samples, rpm, throttle, brake, gear, team_name)
            self._io.write(pcm)

    def stop(self) -> None:
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            self._sink = None
            self._io = None
