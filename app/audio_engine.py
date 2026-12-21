"""Crash-proof push-mode F1 V6 Turbo Hybrid engine audio synthesizer (QtMultimedia).

Uses QAudioSink in push mode (writing PCM buffers from the Qt main thread) so
Python code never executes on CoreAudio's C++ audio callback thread.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QIODevice
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices


SAMPLE_RATE = 44100

PU_PROFILES: dict[str, dict] = {
    "HONDA RBPT": {
        "harmonics": [0.42, 0.32, 0.72, 0.28, 0.22, 0.30],
        "turbo_gain": 0.14,
        "overrun_growl": 0.55,
        "brightness": 1.08,
    },
    "FERRARI": {
        "harmonics": [0.35, 0.28, 0.80, 0.34, 0.30, 0.38],
        "turbo_gain": 0.18,
        "overrun_growl": 0.32,
        "brightness": 1.15,
    },
    "MERCEDES": {
        "harmonics": [0.40, 0.34, 0.70, 0.30, 0.24, 0.26],
        "turbo_gain": 0.21,
        "overrun_growl": 0.28,
        "brightness": 1.02,
    },
    "RENAULT": {
        "harmonics": [0.48, 0.38, 0.66, 0.32, 0.20, 0.22],
        "turbo_gain": 0.13,
        "overrun_growl": 0.45,
        "brightness": 0.94,
    },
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


class F1AudioEngine:
    """Push-mode QtMultimedia F1 V6 Turbo Hybrid engine synthesizer."""

    def __init__(self) -> None:
        self._enabled = True
        self._sink: QAudioSink | None = None
        self._io: QIODevice | None = None

        self._phase = 0.0
        self._turbo_phase = 0.0
        self._growl_phase = 0.0
        self._cur_rpm = 4500.0
        self._prev_gear = 1
        self._shift_cut_samples = 0
        self._volume = 0.38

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

    def _synthesize(self, n_samples: int, target_rpm: float, throttle: float, gear: int, team_name: str) -> bytes:
        pu = PU_PROFILES[get_power_unit_for_team(team_name)]
        target_rpm = float(np.clip(target_rpm if target_rpm > 500 else 4200.0, 3500.0, 13800.0))
        thr = float(np.clip(throttle / 100.0, 0.0, 1.0))

        if gear != self._prev_gear and gear > 0 and self._prev_gear > 0:
            self._shift_cut_samples = int(SAMPLE_RATE * 0.035)
        self._prev_gear = gear

        rpm_vec = np.linspace(self._cur_rpm, target_rpm, n_samples, dtype=np.float64)
        self._cur_rpm = target_rpm

        crank_hz = rpm_vec / 60.0
        phases = self._phase + np.cumsum((2.0 * np.pi * crank_hz) / SAMPLE_RATE)
        self._phase = float(phases[-1] % (2.0 * np.pi))

        load = 0.35 + 0.65 * thr
        sig = np.zeros(n_samples, dtype=np.float64)
        for order, w in zip((1.0, 1.5, 3.0, 4.5, 6.0, 9.0), pu["harmonics"]):
            sig += w * np.sin(phases * order)

        sig = np.tanh(sig * (1.2 + 1.1 * load) * pu["brightness"])

        turbo_hz = 1600.0 + (rpm_vec - 3500.0) * 0.36
        t_phases = self._turbo_phase + np.cumsum((2.0 * np.pi * turbo_hz) / SAMPLE_RATE)
        self._turbo_phase = float(t_phases[-1] % (2.0 * np.pi))
        sig += pu["turbo_gain"] * (0.25 + 0.75 * thr) * np.sin(t_phases)

        if thr < 0.15 and self._cur_rpm > 6500.0:
            g_phases = self._growl_phase + np.cumsum((2.0 * np.pi * crank_hz * 0.5) / SAMPLE_RATE)
            self._growl_phase = float(g_phases[-1] % (2.0 * np.pi))
            growl_mod = 0.5 + 0.5 * np.sign(np.sin(g_phases))
            sig = sig * (1.0 - pu["overrun_growl"] * 0.5 * growl_mod) + 0.18 * pu["overrun_growl"] * np.sin(g_phases)

        if self._shift_cut_samples > 0:
            cut = min(self._shift_cut_samples, n_samples)
            sig[:cut] *= 0.18
            self._shift_cut_samples -= cut

        out = np.clip(sig * load * self._volume * 0.45, -0.95, 0.95)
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
            pcm = self._synthesize(n_samples, rpm, throttle, gear, team_name)
            self._io.write(pcm)

    def stop(self) -> None:
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            self._sink = None
            self._io = None
