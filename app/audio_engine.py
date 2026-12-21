"""Glitch-free real F1 engine audio powered by PortAudio (sounddevice) + real YouTube WAVs.

Plays real steady-RPM loops extracted from YouTube F1 onboard recordings
(Red Bull RB21 Honda, Ferrari, Mercedes, Renault) through a dedicated CoreAudio
stream (sounddevice.OutputStream) with 1:1 live RPM pitch-shifting, on/off-throttle
crossfade, and live gear-shift ignition cuts / downshift blips — completely
isolated from Qt OpenGL rendering so it never stutters or underruns.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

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


def _extract_seamless_loop(path: Path, prefer_high_rpm: bool = True) -> tuple[np.ndarray, float] | None:
    """Extract a clean ~1.4s steady-RPM segment from a real F1 WAV with equal-power loop crossfade."""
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

    win_len = int(SAMPLE_RATE * 1.45)
    hop = int(SAMPLE_RATE * 0.25)
    if len(data) < win_len + 1000:
        win_len = max(int(len(data) * 0.8), 10000)

    best_score = -1e9
    best_start = 0
    best_rpm = 10500.0
    sub_n = int(SAMPLE_RATE * 0.15)

    for start in range(0, max(1, len(data) - win_len), hop):
        seg = data[start : start + win_len]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.03:
            continue
        peaks = []
        for frac in (0.15, 0.50, 0.85):
            s_off = int((win_len - sub_n) * frac)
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
        est_rpm = float(np.clip(p_mean * 20.0, 6500.0, 12600.0))

        rpm_bonus = (est_rpm / 12000.0) if prefer_high_rpm else (1.0 - abs(est_rpm - 8000.0) / 6000.0)
        score = rms * 2.5 + rpm_bonus * 0.6 - (p_std / max(p_mean, 1.0)) * 9.0
        if score > best_score:
            best_score = score
            best_start = start
            best_rpm = est_rpm

    loop = data[best_start : best_start + win_len].copy()
    peak_amp = float(np.max(np.abs(loop)))
    if peak_amp > 1e-4:
        loop = loop / peak_amp * 0.82

    # Smooth 220ms equal-power cosine crossfade so the loop seam is completely inaudible
    xfade = min(int(SAMPLE_RATE * 0.22), len(loop) // 4)
    theta = np.linspace(0.0, np.pi * 0.5, xfade, dtype=np.float32)
    fade_in = np.sin(theta)
    fade_out = np.cos(theta)
    loop[:xfade] = loop[:xfade] * fade_in + loop[-xfade:] * fade_out
    loop = loop[:-xfade]
    return loop.astype(np.float32), best_rpm


class F1AudioEngine:
    """Dedicated CoreAudio (PortAudio) F1 engine sound player with 1:1 RPM pitch-shifting."""

    def __init__(self) -> None:
        self._enabled = True
        self._stream: sd.OutputStream | None = None

        self._on_loops: dict[str, tuple[np.ndarray, float]] = {}
        self._off_loops: dict[str, tuple[np.ndarray, float]] = {}

        # Atomic telemetry state read by PortAudio callback
        self._playing = False
        self._target_rpm = 5500.0
        self._target_thr = 0.0
        self._active_pu = "HONDA RBPT"

        # Audio-thread state
        self._on_cursor = 0.0
        self._off_cursor = 0.0
        self._cur_rpm = 5500.0
        self._cur_thr = 0.0
        self._cur_gain = 0.0
        self._prev_gear = 1
        self._shift_cut = 0
        self._blip_samples = 0
        self._volume = 0.68

        self._load_all_loops()

    def _load_all_loops(self) -> None:
        for pu, fname in PU_FILE_MAP.items():
            on_res = _extract_seamless_loop(AUDIO_DIR / fname, prefer_high_rpm=True)
            if on_res is not None:
                self._on_loops[pu] = on_res
            off_res = _extract_seamless_loop(AUDIO_DIR / fname.replace(".wav", "_off.wav"), prefer_high_rpm=False)
            if off_res is not None:
                self._off_loops[pu] = off_res

    def has_real_sample(self, team_name: str) -> bool:
        return get_power_unit_for_team(team_name) in self._on_loops

    @staticmethod
    def _sample_loop(loop: np.ndarray, cursor: float, rates: np.ndarray) -> tuple[np.ndarray, float]:
        n_len = len(loop)
        pos = (cursor + np.cumsum(rates)) % n_len
        idx0 = pos.astype(np.int64)
        idx1 = (idx0 + 1) % n_len
        frac = (pos - idx0).astype(np.float32)
        out = loop[idx0] * (1.0 - frac) + loop[idx1] * frac
        return out, float(pos[-1])

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        target_gain = self._volume if (self._enabled and self._playing) else 0.0
        gain_vec = np.linspace(self._cur_gain, target_gain, frames, dtype=np.float32)
        self._cur_gain = target_gain

        if target_gain <= 1e-4 and float(gain_vec[0]) <= 1e-4:
            outdata.fill(0.0)
            return

        pu = self._active_pu
        on_entry = self._on_loops.get(pu)
        if on_entry is None and self._on_loops:
            on_entry = next(iter(self._on_loops.values()))
        if on_entry is None:
            outdata.fill(0.0)
            return

        # Smooth RPM & throttle glide per block (zero zipper noise!)
        next_rpm = self._cur_rpm + (self._target_rpm - self._cur_rpm) * 0.45
        next_thr = self._cur_thr + (self._target_thr - self._cur_thr) * 0.45
        rpm_vec = np.linspace(self._cur_rpm, next_rpm, frames, dtype=np.float64)
        thr_vec = np.linspace(self._cur_thr, next_thr, frames, dtype=np.float32)
        self._cur_rpm = next_rpm
        self._cur_thr = next_thr

        if self._blip_samples > 0:
            bl = min(self._blip_samples, frames)
            rpm_vec[:bl] += 850.0
            thr_vec[:bl] = np.maximum(thr_vec[:bl], 0.55)
            self._blip_samples -= bl

        on_loop, on_base_rpm = on_entry
        on_rates = np.clip(rpm_vec / on_base_rpm, 0.45, 1.50)
        sig_on, self._on_cursor = self._sample_loop(on_loop, self._on_cursor, on_rates)

        off_entry = self._off_loops.get(pu)
        if off_entry is not None:
            off_loop, off_base_rpm = off_entry
            off_rates = np.clip(rpm_vec / off_base_rpm, 0.45, 1.45)
            sig_off, self._off_cursor = self._sample_loop(off_loop, self._off_cursor, off_rates)
            blend = np.clip(thr_vec * 1.5, 0.0, 1.0)
            sig = sig_on * blend + sig_off * (1.0 - blend)
        else:
            sig = sig_on

        if self._shift_cut > 0:
            cut = min(self._shift_cut, frames)
            sig[:cut] *= 0.18
            self._shift_cut -= cut

        out = np.clip(sig * (0.48 + 0.52 * thr_vec) * gain_vec, -0.95, 0.95)
        outdata[:, 0] = out

    def start(self) -> None:
        if self._stream is not None:
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=1024,
                latency="low",
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception:
            self._stream = None

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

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
        should_play = self._enabled and playing and speed_mult <= 4.0
        self._playing = should_play
        if should_play and self._stream is None:
            self.start()

        self._active_pu = get_power_unit_for_team(team_name)
        self._target_rpm = float(np.clip(rpm if rpm > 500 else 4500.0, 3800.0, 13600.0))
        self._target_thr = float(np.clip(throttle / 100.0, 0.0, 1.0))

        if should_play and gear != self._prev_gear and gear > 0 and self._prev_gear > 0:
            if gear > self._prev_gear:
                self._shift_cut = int(SAMPLE_RATE * 0.035)
            else:
                self._blip_samples = int(SAMPLE_RATE * 0.050)
        self._prev_gear = gear

    def stop(self) -> None:
        self._playing = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
