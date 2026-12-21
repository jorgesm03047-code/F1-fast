"""1:1 RPM-locked F1 V6 Turbo Hybrid audio engine calibrated from real YouTube WAV spectra.

Instead of looping a multi-second YouTube clip (whose own accelerations and
shifts would desync from the telemetry), this engine extracts the real harmonic
spectral fingerprint from each YouTube power-unit WAV (RB21 Honda, Ferrari,
Mercedes, Renault) and drives every single sample directly from the focused
car's live FastF1 RPM, Throttle, Brake, and Gear on the exact same frame clock.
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

# Fallback harmonic weights if WAVs are not present
DEFAULT_HARMONICS: dict[str, list[float]] = {
    "HONDA RBPT": [0.38, 0.28, 0.85, 0.34, 0.42, 0.30, 0.22, 0.16],
    "FERRARI":    [0.30, 0.25, 0.88, 0.38, 0.50, 0.36, 0.28, 0.20],
    "MERCEDES":   [0.36, 0.32, 0.82, 0.30, 0.40, 0.26, 0.20, 0.14],
    "RENAULT":    [0.44, 0.36, 0.78, 0.34, 0.36, 0.24, 0.18, 0.12],
}

HARMONIC_ORDERS = (1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 7.5, 9.0)


def get_power_unit_for_team(team_name: str) -> str:
    t = team_name.lower()
    if any(k in t for k in ("red bull", "rb", "alphatauri", "toro rosso", "racing bulls")):
        return "HONDA RBPT"
    if any(k in t for k in ("ferrari", "haas", "sauber", "alfa romeo")):
        return "FERRARI"
    if any(k in t for k in ("alpine", "renault")):
        return "RENAULT"
    return "MERCEDES"


def _extract_spectral_profile(path: Path, fallback: list[float]) -> np.ndarray:
    """Measure real harmonic balance from the extracted YouTube WAV via FFT."""
    if not path.exists() or path.stat().st_size < 16000:
        return np.array(fallback, dtype=np.float64)
    try:
        with wave.open(str(path), "rb") as wf:
            raw = wf.readframes(min(wf.getnframes(), SAMPLE_RATE * 6))
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
            if wf.getnchannels() == 2:
                data = data.reshape(-1, 2).mean(axis=1)
        win = np.hanning(len(data))
        spec = np.abs(np.fft.rfft(data * win))
        freqs = np.fft.rfftfreq(len(data), 1.0 / SAMPLE_RATE)

        # Find dominant V6 firing peak between 300 Hz and 700 Hz (9,000–13,000 RPM)
        band = (freqs >= 300.0) & (freqs <= 700.0)
        if not np.any(band):
            return np.array(fallback, dtype=np.float64)
        f_v6 = float(freqs[band][int(np.argmax(spec[band]))])
        f_crank = f_v6 / 3.0

        weights = []
        for order in HARMONIC_ORDERS:
            target = f_crank * order
            m = (freqs >= target * 0.92) & (freqs <= target * 1.08)
            val = float(np.max(spec[m])) if np.any(m) else 0.0
            weights.append(val)
        arr = np.array(weights, dtype=np.float64)
        mx = float(np.max(arr))
        if mx > 1e-6:
            arr = arr / mx
            # Blend 65% real YouTube FFT spectrum + 35% clean V6 baseline for crispness
            return 0.65 * arr + 0.35 * np.array(fallback, dtype=np.float64)
    except Exception:
        pass
    return np.array(fallback, dtype=np.float64)


class F1AudioEngine:
    """Frame-locked push-mode F1 V6 engine synthesizer calibrated from real YouTube WAVs."""

    def __init__(self) -> None:
        self._enabled = True
        self._sink: QAudioSink | None = None
        self._io: QIODevice | None = None
        self._profiles: dict[str, np.ndarray] = {}
        self._has_wav: set[str] = set()

        self._phase = 0.0
        self._turbo_phase = 0.0
        self._growl_phase = 0.0
        self._cur_rpm = 5000.0
        self._cur_thr = 0.0
        self._prev_gear = 1
        self._shift_cut = 0
        self._blip_samples = 0
        self._volume = 0.42
        self._load_profiles()

    def _load_profiles(self) -> None:
        for pu, fname in PU_FILE_MAP.items():
            p = AUDIO_DIR / fname
            if p.exists() and p.stat().st_size > 16000:
                self._has_wav.add(pu)
            self._profiles[pu] = _extract_spectral_profile(p, DEFAULT_HARMONICS[pu])

    def has_real_sample(self, team_name: str) -> bool:
        return get_power_unit_for_team(team_name) in self._has_wav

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
            self._sink.setBufferSize(6144)  # Tight ~70ms max latency for instant sync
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

    def _render_chunk(
        self, n_samples: int, rpm: float, throttle: float, brake: float, gear: int, team_name: str
    ) -> bytes:
        pu = get_power_unit_for_team(team_name)
        weights = self._profiles.get(pu, np.array(DEFAULT_HARMONICS["HONDA RBPT"]))

        target_rpm = float(np.clip(rpm if rpm > 500 else 4200.0, 3800.0, 13600.0))
        target_thr = float(np.clip(throttle / 100.0, 0.0, 1.0))

        # Exact gear shift detection locked to telemetry frame!
        if gear != self._prev_gear and gear > 0 and self._prev_gear > 0:
            if gear > self._prev_gear:
                # Upshift: crisp 32ms ignition cut
                self._shift_cut = int(SAMPLE_RATE * 0.032)
            else:
                # Downshift: sharp 45ms throttle blip
                self._blip_samples = int(SAMPLE_RATE * 0.045)
        self._prev_gear = gear

        rpm_vec = np.linspace(self._cur_rpm, target_rpm, n_samples, dtype=np.float64)
        thr_vec = np.linspace(self._cur_thr, target_thr, n_samples, dtype=np.float64)
        self._cur_rpm = target_rpm
        self._cur_thr = target_thr

        # Downshift blip raises RPM briefly right on the downshift
        if self._blip_samples > 0:
            bl = min(self._blip_samples, n_samples)
            rpm_vec[:bl] += 950.0
            thr_vec[:bl] = np.maximum(thr_vec[:bl], 0.55)
            self._blip_samples -= bl

        # 4-stroke V6 firing frequency locked 1:1 to live RPM
        crank_hz = rpm_vec / 60.0
        phases = self._phase + np.cumsum((2.0 * np.pi * crank_hz) / SAMPLE_RATE)
        self._phase = float(phases[-1] % (2.0 * np.pi))

        sig = np.zeros(n_samples, dtype=np.float64)
        for order, w in zip(HARMONIC_ORDERS, weights):
            sig += float(w) * np.sin(phases * order)

        load = 0.28 + 0.72 * thr_vec
        sig = np.tanh(sig * (1.1 + 1.25 * load))

        # MGU-H / Turbocharger whine locked to live RPM & throttle
        turbo_hz = 1650.0 + (rpm_vec - 3800.0) * 0.38
        t_phases = self._turbo_phase + np.cumsum((2.0 * np.pi * turbo_hz) / SAMPLE_RATE)
        self._turbo_phase = float(t_phases[-1] % (2.0 * np.pi))
        sig += 0.16 * (0.20 + 0.80 * thr_vec) * np.sin(t_phases)

        # Authentic Honda RBPT / Renault off-throttle cylinder-cut growl when braking/coasting
        if target_thr < 0.18 and target_rpm > 6200.0:
            growl_strength = 0.52 if pu in ("HONDA RBPT", "RENAULT") else 0.26
            g_phases = self._growl_phase + np.cumsum((2.0 * np.pi * crank_hz * 0.5) / SAMPLE_RATE)
            self._growl_phase = float(g_phases[-1] % (2.0 * np.pi))
            mod = 0.5 + 0.5 * np.sign(np.sin(g_phases))
            sig = sig * (1.0 - growl_strength * 0.45 * mod) + 0.16 * growl_strength * np.sin(g_phases)

        if self._shift_cut > 0:
            cut = min(self._shift_cut, n_samples)
            sig[:cut] *= 0.14
            self._shift_cut -= cut

        out = np.clip(sig * load * self._volume * 0.48, -0.95, 0.95)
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
        # Automatically mute during extreme fast-forward (>4x) so sound never turns to noise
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
