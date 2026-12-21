"""Real-time physics-driven F1 V6 Turbo Hybrid engine audio synthesizer (QtMultimedia)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QIODevice
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices


SAMPLE_RATE = 44100

# Acoustic profiles per F1 Power Unit manufacturer:
# (harmonic_weights[6], turbo_gain, overrun_growl, brightness, label)
PU_PROFILES: dict[str, dict] = {
    "HONDA RBPT": {
        "harmonics": [0.42, 0.32, 0.72, 0.28, 0.22, 0.30],
        "turbo_gain": 0.14,
        "overrun_growl": 0.55,  # Iconic Honda off-throttle cylinder-cut growl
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
        "turbo_gain": 0.21,  # Prominent MGU-H / turbo spool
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
    """Map an F1 constructor name to its Power Unit manufacturer."""
    t = team_name.lower()
    if any(k in t for k in ("red bull", "rb", "alphatauri", "toro rosso", "racing bulls")):
        return "HONDA RBPT"
    if any(k in t for k in ("ferrari", "haas", "sauber", "alfa romeo")):
        return "FERRARI"
    if any(k in t for k in ("alpine", "renault")):
        return "RENAULT"
    return "MERCEDES"


class _F1SynthDevice(QIODevice):
    """Continuous 44.1 kHz PCM generator driven by live F1 RPM, Throttle, Gear, and PU profile."""

    def __init__(self) -> None:
        super().__init__()
        self._phase = 0.0
        self._turbo_phase = 0.0
        self._growl_phase = 0.0

        self._target_rpm = 4500.0
        self._cur_rpm = 4500.0
        self._throttle = 0.0
        self._gear = 1
        self._prev_gear = 1
        self._shift_cut_samples = 0
        self._active = False
        self._volume = 0.38
        self._pu = PU_PROFILES["HONDA RBPT"]

    def set_telemetry(self, rpm: float, throttle: float, gear: int, team_name: str, playing: bool) -> None:
        self._pu = PU_PROFILES[get_power_unit_for_team(team_name)]
        self._target_rpm = float(np.clip(rpm if rpm > 500 else 4200.0, 3500.0, 13800.0))
        self._throttle = float(np.clip(throttle / 100.0, 0.0, 1.0))
        if gear != self._prev_gear and gear > 0 and self._prev_gear > 0:
            # Brief 35ms ignition-cut pop on gear shift
            self._shift_cut_samples = int(SAMPLE_RATE * 0.035)
        self._prev_gear = gear
        self._gear = gear
        self._active = playing

    def set_volume(self, vol: float) -> None:
        self._volume = float(np.clip(vol, 0.0, 1.0))

    def bytesAvailable(self) -> int:
        return 4096 + super().bytesAvailable()

    def readData(self, maxlen: int) -> bytes:
        n_samples = max(maxlen // 2, 1)
        if not self._active or self._volume <= 0.001:
            return bytes(n_samples * 2)

        # Smooth RPM glide across buffer to prevent clicks
        rpm_vec = np.linspace(self._cur_rpm, self._target_rpm, n_samples, dtype=np.float64)
        self._cur_rpm = self._target_rpm

        # 4-stroke V6 firing frequency: (RPM / 60) * 3 = RPM / 20 Hz (fundamental crank = RPM / 60)
        crank_hz = rpm_vec / 60.0
        dphase = (2.0 * np.pi * crank_hz) / SAMPLE_RATE
        phases = self._phase + np.cumsum(dphase)
        self._phase = float(phases[-1] % (2.0 * np.pi))

        # Additive V6 harmonics (crank order 1, 1.5, 3 [primary V6], 4.5, 6, 9)
        orders = (1.0, 1.5, 3.0, 4.5, 6.0, 9.0)
        weights = self._pu["harmonics"]
        load = 0.35 + 0.65 * self._throttle
        sig = np.zeros(n_samples, dtype=np.float64)
        for order, w in zip(orders, weights):
            sig += w * np.sin(phases * order)

        # Soft exhaust waveshaper for authentic motorsport rasp
        sig = np.tanh(sig * (1.2 + 1.1 * load) * self._pu["brightness"])

        # MGU-H / Turbocharger whine (high frequency rising with RPM & throttle)
        turbo_hz = 1600.0 + (rpm_vec - 3500.0) * 0.36
        dturbo = (2.0 * np.pi * turbo_hz) / SAMPLE_RATE
        t_phases = self._turbo_phase + np.cumsum(dturbo)
        self._turbo_phase = float(t_phases[-1] % (2.0 * np.pi))
        sig += self._pu["turbo_gain"] * (0.25 + 0.75 * self._throttle) * np.sin(t_phases)

        # Off-throttle overrun / cylinder-cut growl (especially iconic on Honda RBPT & Renault)
        if self._throttle < 0.15 and self._cur_rpm > 6500.0:
            growl_hz = crank_hz * 0.5
            dgrowl = (2.0 * np.pi * growl_hz) / SAMPLE_RATE
            g_phases = self._growl_phase + np.cumsum(dgrowl)
            self._growl_phase = float(g_phases[-1] % (2.0 * np.pi))
            growl_mod = 0.5 + 0.5 * np.sign(np.sin(g_phases))
            sig = sig * (1.0 - self._pu["overrun_growl"] * 0.5 * growl_mod)
            sig += 0.18 * self._pu["overrun_growl"] * np.sin(g_phases)

        # Gear-shift ignition cut
        if self._shift_cut_samples > 0:
            cut = min(self._shift_cut_samples, n_samples)
            sig[:cut] *= 0.18
            self._shift_cut_samples -= cut

        # Final gain & int16 PCM conversion
        out = np.clip(sig * load * self._volume * 0.45, -0.95, 0.95)
        return (out * 32767.0).astype(np.int16).tobytes()

    def writeData(self, data: bytes) -> int:
        return 0


class F1AudioEngine:
    """Safe wrapper around QtMultimedia QAudioSink for live F1 engine sound."""

    def __init__(self) -> None:
        self._enabled = True
        self._device: _F1SynthDevice | None = None
        self._sink: QAudioSink | None = None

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

            self._device = _F1SynthDevice()
            self._device.open(QIODevice.OpenModeFlag.ReadOnly)
            self._sink = QAudioSink(out_dev, fmt)
            self._sink.setBufferSize(4096)
            self._sink.start(self._device)
        except Exception:
            self._sink = None
            self._device = None

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if self._device is not None and not enabled:
            self._device.set_telemetry(4500.0, 0.0, 1, "", False)

    def update(self, rpm: float, throttle: float, gear: int, team_name: str, playing: bool) -> None:
        if self._sink is None and self._enabled and playing:
            self.start()
        if self._device is not None:
            self._device.set_telemetry(rpm, throttle, gear, team_name, playing and self._enabled)

    def stop(self) -> None:
        if self._device is not None:
            self._device.set_telemetry(4500.0, 0.0, 1, "", False)
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            self._sink = None
        if self._device is not None:
            self._device.close()
            self._device = None
