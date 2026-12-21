"""Real YouTube-extracted F1 onboard engine audio engine with live RPM pitch-shifting.

Loads real 44.1 kHz WAV samples extracted from YouTube for each Power Unit
(Honda RBPT, Ferrari, Mercedes, Renault) and dynamically pitch-shifts &
modulates them in real time using the focused car's live FastF1 RPM, Throttle,
and Gear via crash-proof push-mode QtMultimedia QAudioSink.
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


def _load_wav_float(path: Path) -> np.ndarray | None:
    if not path.exists() or path.stat().st_size < 4096:
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if wf.getnchannels() == 2:
                samples = samples.reshape(-1, 2).mean(axis=1)
            # Normalize peak loudness & apply smooth loop crossfade (last 0.15s blended into start)
            peak = float(np.max(np.abs(samples)))
            if peak > 1e-4:
                samples = samples / peak * 0.85
            fade = min(int(SAMPLE_RATE * 0.15), len(samples) // 6)
            if fade > 10:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                samples[:fade] = samples[:fade] * ramp + samples[-fade:] * (1.0 - ramp)
                samples = samples[:-fade]
            return samples
    except Exception:
        return None


class F1AudioEngine:
    """Push-mode QtMultimedia player using real YouTube F1 engine WAVs + live RPM pitch shift."""

    def __init__(self) -> None:
        self._enabled = True
        self._sink: QAudioSink | None = None
        self._io: QIODevice | None = None
        self._samples: dict[str, np.ndarray] = {}
        self._off_samples: dict[str, np.ndarray] = {}
        self._cursor: float = 0.0
        self._off_cursor: float = 0.0
        self._cur_rate: float = 1.0
        self._prev_gear: int = 1
        self._shift_cut: int = 0
        self._volume: float = 0.60
        self._synth_phase: float = 0.0
        self._load_all_samples()

    def _load_all_samples(self) -> None:
        for pu, fname in PU_FILE_MAP.items():
            arr = _load_wav_float(AUDIO_DIR / fname)
            if arr is not None and len(arr) > SAMPLE_RATE:
                self._samples[pu] = arr
            off_arr = _load_wav_float(AUDIO_DIR / fname.replace(".wav", "_off.wav"))
            if off_arr is not None and len(off_arr) > SAMPLE_RATE:
                self._off_samples[pu] = off_arr

    def has_real_sample(self, team_name: str) -> bool:
        return get_power_unit_for_team(team_name) in self._samples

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
            self._sink.setBufferSize(8192)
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

    def _render_chunk(self, n_samples: int, rpm: float, throttle: float, gear: int, team_name: str) -> bytes:
        pu = get_power_unit_for_team(team_name)
        rpm_clamped = float(np.clip(rpm if rpm > 500 else 5000.0, 4000.0, 13500.0))
        thr = float(np.clip(throttle / 100.0, 0.0, 1.0))

        if gear != self._prev_gear and gear > 0 and self._prev_gear > 0:
            self._shift_cut = int(SAMPLE_RATE * 0.03)
        self._prev_gear = gear

        sample = self._samples.get(pu)
        if sample is None and self._samples:
            sample = next(iter(self._samples.values()))

        if sample is not None:
            # Dynamic playback rate tracks live RPM (1.0x around 10,000 RPM)
            target_rate = float(np.clip(rpm_clamped / 10000.0, 0.55, 1.45))
            rates = np.linspace(self._cur_rate, target_rate, n_samples, dtype=np.float64)
            self._cur_rate = target_rate

            n_len = len(sample)
            positions = (self._cursor + np.cumsum(rates)) % n_len
            self._cursor = float(positions[-1])

            idx0 = positions.astype(np.int64)
            idx1 = (idx0 + 1) % n_len
            frac = (positions - idx0).astype(np.float32)
            sig_on = sample[idx0] * (1.0 - frac) + sample[idx1] * frac

            # Crossfade with real off-throttle / downshift recording when lifting off!
            off_sample = self._off_samples.get(pu)
            if off_sample is not None:
                o_len = len(off_sample)
                o_pos = (self._off_cursor + np.cumsum(rates * 0.92)) % o_len
                self._off_cursor = float(o_pos[-1])
                oi0 = o_pos.astype(np.int64)
                oi1 = (oi0 + 1) % o_len
                ofrac = (o_pos - oi0).astype(np.float32)
                sig_off = off_sample[oi0] * (1.0 - ofrac) + off_sample[oi1] * ofrac
                blend = float(np.clip(thr * 1.4, 0.0, 1.0))
                sig = sig_on * blend + sig_off * (1.0 - blend)
            else:
                sig = sig_on

            gain = (0.48 + 0.52 * thr) * self._volume
            sig = sig * gain
        else:
            # Fallback V6 synth if no WAV cached
            crank_hz = rpm_clamped / 60.0
            phases = self._synth_phase + np.cumsum(np.full(n_samples, 2.0 * np.pi * crank_hz / SAMPLE_RATE))
            self._synth_phase = float(phases[-1] % (2.0 * np.pi))
            sig = np.tanh(0.7 * np.sin(phases * 3.0) + 0.3 * np.sin(phases * 6.0)) * (0.3 + 0.7 * thr) * self._volume * 0.4

        if self._shift_cut > 0:
            cut = min(self._shift_cut, n_samples)
            sig[:cut] *= 0.25
            self._shift_cut -= cut

        out = np.clip(sig, -0.95, 0.95)
        return (out * 32767.0).astype(np.int16).tobytes()

    def update(self, rpm: float, throttle: float, gear: int, team_name: str, playing: bool) -> None:
        if not self._enabled or not playing:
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
            n_samples = min(free // 2, 2048)
            pcm = self._render_chunk(n_samples, rpm, throttle, gear, team_name)
            self._io.write(pcm)

    def stop(self) -> None:
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            self._sink = None
            self._io = None
