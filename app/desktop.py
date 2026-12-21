"""PITWALL // F1 3D Race Replay & Telemetry Workstation (PySide6 + OpenGL + PyQtGraph)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import PySide6

# Qt 6.12+ on macOS ignores plugins inside dot-prefixed folders like `.venv`.
_qt_platforms = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins" / "platforms"
if _qt_platforms.exists():
    _safe_platforms = Path(tempfile.gettempdir()) / "f1_pitwall_qt_platforms"
    _safe_platforms.mkdir(parents=True, exist_ok=True)
    for _plugin in _qt_platforms.iterdir():
        _dst = _safe_platforms / _plugin.name
        if not _dst.exists() and not _dst.is_symlink():
            _dst.symlink_to(_plugin)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(_safe_platforms)

import pandas as pd
import scipy.interpolate  # Preload on main thread (8MB stack) so QThread never overflows importing scipy
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.audio_engine import F1AudioEngine, get_power_unit_for_team
from app.backend import (
    ensure_telemetry_loaded,
    format_laptime,
    get_available_sessions,
    get_compound_color_safe,
    get_driver_color_safe,
    get_season_schedule,
    has_valid_f1_auth,
    init_cache,
    sign_in_f1,
    sign_out_f1,
)
from app.media_cache import fetch_driver_headshot, fetch_team_car_image
from app.replay_engine import ReplayData, build_replay_data, sample_replay_frame
from app.viewport3d import Circuit3DViewport
from app.widgets import (
    PositionChartWidget,
    TelemetryComparisonWidget,
    TyreStrategyWidget,
    WeatherChartWidget,
)

WORKSTATION_QSS = """
QMainWindow, QWidget {
    background-color: #08090C;
    color: #E2E8F0;
    font-family: "Helvetica Neue", "SF Pro Display", Arial, sans-serif;
    font-size: 12px;
}
QFrame#HeaderBar {
    background-color: #0E1016;
    border-bottom: 1px solid #1E222E;
}
QFrame#Panel {
    background-color: #0E1016;
    border: 1px solid #1E222E;
    border-radius: 4px;
}
QFrame#HudBar {
    background-color: #0C0E14;
    border-top: 1px solid #1E222E;
}
QLabel#BrandWordmark {
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 2px;
}
QLabel#BrandSlash {
    color: #E10600;
    font-size: 14px;
    font-weight: 900;
}
QLabel#SectionTag {
    color: #64748B;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.2px;
}
QLabel#HudBigNum {
    color: #FFFFFF;
    font-family: "Menlo", "Monaco", monospace;
    font-size: 26px;
    font-weight: 700;
}
QLabel#HudGear {
    color: #E10600;
    font-family: "Menlo", "Monaco", monospace;
    font-size: 26px;
    font-weight: 800;
}
QLabel#HudMeta {
    color: #94A3B8;
    font-family: "Menlo", "Monaco", monospace;
    font-size: 11px;
}
QLabel#DrsOff {
    background-color: #161922;
    color: #475569;
    border: 1px solid #232836;
    border-radius: 3px;
    padding: 3px 8px;
    font-family: "Menlo", monospace;
    font-size: 10px;
    font-weight: 700;
}
QLabel#DrsOn {
    background-color: #14532D;
    color: #4ADE80;
    border: 1px solid #22C55E;
    border-radius: 3px;
    padding: 3px 8px;
    font-family: "Menlo", monospace;
    font-size: 10px;
    font-weight: 700;
}
QComboBox, QLineEdit {
    background-color: #141720;
    border: 1px solid #252A38;
    border-radius: 3px;
    padding: 4px 8px;
    color: #E2E8F0;
    min-height: 20px;
}
QComboBox:hover, QLineEdit:hover {
    border-color: #3E475E;
}
QPushButton {
    background-color: #141720;
    border: 1px solid #252A38;
    border-radius: 3px;
    padding: 5px 11px;
    color: #CBD5E1;
    font-weight: 600;
    font-size: 11px;
    letter-spacing: 0.4px;
}
QPushButton:hover {
    background-color: #1C212E;
    border-color: #3E475E;
    color: #FFFFFF;
}
QPushButton:checked {
    background-color: #1E2433;
    border-color: #E10600;
    color: #FFFFFF;
}
QPushButton#NavBtn {
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 10px 14px;
    color: #7C889B;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton#NavBtn:hover {
    color: #E2E8F0;
}
QPushButton#NavBtn:checked {
    color: #FFFFFF;
    border-bottom: 2px solid #E10600;
    background-color: transparent;
}
QPushButton#LoadBtn {
    background-color: #E10600;
    border: 1px solid #E10600;
    color: #FFFFFF;
    font-weight: 700;
    letter-spacing: 0.8px;
}
QPushButton#LoadBtn:hover {
    background-color: #FF1C14;
}
QPushButton#LoadBtn:disabled {
    background-color: #3F1515;
    border-color: #3F1515;
    color: #7F8EA3;
}
QPushButton#PlayBtn {
    background-color: #E10600;
    border: none;
    color: #FFFFFF;
    font-weight: 800;
    min-width: 74px;
}
QPushButton#PlayBtn:hover {
    background-color: #FF1C14;
}
QTableWidget {
    background-color: #0C0E14;
    alternate-background-color: #10131B;
    gridline-color: #191D28;
    border: none;
    selection-background-color: #1E2638;
    font-family: "Menlo", "Monaco", monospace;
    font-size: 11px;
}
QHeaderView::section {
    background-color: #11141D;
    color: #64748B;
    padding: 5px 6px;
    border: none;
    border-bottom: 1px solid #1E222E;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
}
QSlider::groove:horizontal {
    background: #1A1E29;
    height: 4px;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #E10600;
    height: 4px;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QProgressBar#PedalThrottle {
    background-color: #151922;
    border: 1px solid #222836;
    border-radius: 2px;
    height: 8px;
}
QProgressBar#PedalThrottle::chunk {
    background-color: #22C55E;
}
QProgressBar#PedalBrake {
    background-color: #151922;
    border: 1px solid #222836;
    border-radius: 2px;
    height: 8px;
}
QProgressBar#PedalBrake::chunk {
    background-color: #E10600;
}
QProgressBar#BusyBar {
    background-color: #141720;
    border: none;
    height: 3px;
}
QProgressBar#BusyBar::chunk {
    background-color: #E10600;
}
"""


class AsyncWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.setStackSize(8 * 1024 * 1024)  # 8 MB stack on macOS to prevent parser stack overflow
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            self.finished_ok.emit(self._fn(*self._args, **self._kwargs))
        except Exception as exc:
            self.failed.emit(str(exc))


class F1LoginDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Formula 1 Account Authentication")
        self.setMinimumWidth(390)

        lay = QVBoxLayout(self)
        info = QLabel(
            "FastF1 v3.10+ requires a Formula 1 account to fetch official timing "
            "and 3D telemetry. Your session token is cached locally."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #94A3B8; margin-bottom: 10px;")
        lay.addWidget(info)

        form = QFormLayout()
        self.inp_email = QLineEdit()
        self.inp_email.setPlaceholderText("email@example.com")
        self.inp_pass = QLineEdit()
        self.inp_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.inp_pass.setPlaceholderText("Password")
        form.addRow("Email", self.inp_email)
        form.addRow("Password", self.inp_pass)
        lay.addLayout(form)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("SIGN IN")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def credentials(self) -> tuple[str, str]:
        return self.inp_email.text().strip(), self.inp_pass.text()


def _format_race_clock(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class PitWallWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PITWALL // 3D Telemetry Workstation")
        self.resize(1460, 900)

        init_cache()
        self.schedule_df = pd.DataFrame()
        self.session: Any | None = None
        self.replay: ReplayData | None = None
        self.rcm_df = pd.DataFrame()
        self._workers: list[AsyncWorker] = []

        # Playback state (60 FPS timer)
        self._playing = False
        self._t_current = 0.0
        self._speed_mult = 10.0
        self._focused_idx = 0
        self._last_tick = time.perf_counter()
        self._last_tower_update = 0.0
        self._scrubbing = False
        self._camera_mode = "orbit"
        self._media_loaded_for: str = ""
        self._pixmap_cache: dict[str, QPixmap] = {}
        self._load_seq: int = 0
        self.audio_engine = F1AudioEngine()

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_playback_tick)

        self._build_ui()
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_play)
        self._load_schedule_async(2024)

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Minimal Broadcast Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(48)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(14, 0, 14, 0)
        hl.setSpacing(10)

        lbl_brand = QLabel("PITWALL")
        lbl_brand.setObjectName("BrandWordmark")
        lbl_slash = QLabel("//")
        lbl_slash.setObjectName("BrandSlash")
        hl.addWidget(lbl_brand)
        hl.addWidget(lbl_slash)

        # Segmented Navigation
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_btns: list[QPushButton] = []
        for idx, title in enumerate(["3D REPLAY", "TELEMETRY", "STRATEGY", "RACE CONTROL"]):
            b = QPushButton(title)
            b.setObjectName("NavBtn")
            b.setCheckable(True)
            if idx == 0:
                b.setChecked(True)
            b.clicked.connect(lambda _=False, i=idx: self.pages.setCurrentIndex(i))
            self._nav_group.addButton(b, idx)
            self._nav_btns.append(b)
            hl.addWidget(b)

        hl.addStretch(1)

        # Compact Session Selector
        self.cmb_year = QComboBox()
        self.cmb_year.setFixedWidth(74)
        for y in range(2025, 2017, -1):
            self.cmb_year.addItem(str(y), y)
        self.cmb_year.setCurrentText("2024")
        self.cmb_year.currentIndexChanged.connect(self._on_year_changed)
        hl.addWidget(self.cmb_year)

        self.cmb_event = QComboBox()
        self.cmb_event.setMinimumWidth(195)
        self.cmb_event.currentIndexChanged.connect(self._on_event_changed)
        hl.addWidget(self.cmb_event)

        self.cmb_session = QComboBox()
        self.cmb_session.setFixedWidth(135)
        hl.addWidget(self.cmb_session)

        self.btn_load = QPushButton("LOAD")
        self.btn_load.setObjectName("LoadBtn")
        self.btn_load.clicked.connect(self._on_load_clicked)
        hl.addWidget(self.btn_load)

        self.btn_auth = QPushButton()
        self.btn_auth.clicked.connect(self._on_auth_clicked)
        hl.addWidget(self.btn_auth)
        self._update_auth_button()

        root.addWidget(header)

        # Thin surgical loading progress line
        self.busy_bar = QProgressBar()
        self.busy_bar.setObjectName("BusyBar")
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setRange(0, 1)
        self.busy_bar.setValue(0)
        self.busy_bar.setVisible(False)
        root.addWidget(self.busy_bar)

        # 2. Stacked Workstation Views
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)

        self._build_replay_page()
        self._build_telemetry_page()
        self._build_strategy_page()
        self._build_race_control_page()

        # 3. Ultra-thin status footer
        footer = QFrame()
        footer.setFixedHeight(26)
        footer.setStyleSheet("background-color: #0B0D12; border-top: 1px solid #181C26;")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(14, 0, 14, 0)
        self.lbl_status = QLabel("READY  |  Select a Grand Prix and press LOAD  (Space = Play/Pause)")
        self.lbl_status.setStyleSheet("color: #64748B; font-family: Menlo, monospace; font-size: 10px;")
        fl.addWidget(self.lbl_status)
        fl.addStretch(1)
        self.lbl_session_tag = QLabel("NO SESSION")
        self.lbl_session_tag.setStyleSheet("color: #94A3B8; font-family: Menlo, monospace; font-size: 10px; font-weight: 700;")
        fl.addWidget(self.lbl_session_tag)
        root.addWidget(footer)

    def _build_replay_page(self) -> None:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Live F1 Broadcast Timing Tower
        tower_frame = QFrame()
        tower_frame.setObjectName("Panel")
        tower_frame.setMinimumWidth(270)
        tower_frame.setMaximumWidth(340)
        tl = QVBoxLayout(tower_frame)
        tl.setContentsMargins(8, 8, 8, 8)
        tl.setSpacing(6)

        top_t = QHBoxLayout()
        lbl_t = QLabel("LIVE TIMING TOWER")
        lbl_t.setObjectName("SectionTag")
        self.lbl_lap_counter = QLabel("LAP — / —")
        self.lbl_lap_counter.setStyleSheet("color: #FFFFFF; font-family: Menlo, monospace; font-weight: 700; font-size: 11px;")
        top_t.addWidget(lbl_t)
        top_t.addStretch(1)
        top_t.addWidget(self.lbl_lap_counter)
        tl.addLayout(top_t)

        self.tbl_tower = QTableWidget(0, 5)
        self.tbl_tower.setHorizontalHeaderLabels(["POS", "DRV", "TYRE", "KM/H", "LAP"])
        self.tbl_tower.verticalHeader().setVisible(False)
        self.tbl_tower.setAlternatingRowColors(True)
        self.tbl_tower.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_tower.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_tower.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.tbl_tower.cellClicked.connect(self._on_tower_row_clicked)
        hdr = self.tbl_tower.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_tower.setColumnWidth(0, 38)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl_tower.setColumnWidth(2, 46)
        tl.addWidget(self.tbl_tower, 1)

        # Quick Load Presets inside tower footer
        preset_lbl = QLabel("QUICK LOAD")
        preset_lbl.setObjectName("SectionTag")
        tl.addWidget(preset_lbl)
        pr = QHBoxLayout()
        pr.setSpacing(4)
        for text, p in [
            ("SPAIN 24", (2024, "Spanish Grand Prix", "Race")),
            ("MONZA 24", (2024, "Italian Grand Prix", "Race")),
            ("MONACO 24", (2024, "Monaco Grand Prix", "Race")),
        ]:
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, preset=p: self._load_session_async(*preset))
            pr.addWidget(b)
        tl.addLayout(pr)

        splitter.addWidget(tower_frame)

        # Center: GPU OpenGL 3D Circuit Viewport + Onboard Real Car Broadcast Overlay
        self.viewport3d = Circuit3DViewport()
        self._build_onboard_overlay()
        splitter.addWidget(self.viewport3d)
        splitter.setSizes([295, 1165])
        vbox.addWidget(splitter, 1)

        # Bottom: Live Car Telemetry HUD + Replay Transport Bar
        hud = QFrame()
        hud.setObjectName("HudBar")
        hud.setFixedHeight(114)
        hl = QVBoxLayout(hud)
        hl.setContentsMargins(16, 8, 16, 8)
        hl.setSpacing(6)

        # Row 1: Scrubber + Play + Speed + Camera
        tr = QHBoxLayout()
        tr.setSpacing(8)

        self.btn_play = QPushButton("PLAY")
        self.btn_play.setObjectName("PlayBtn")
        self.btn_play.clicked.connect(self._toggle_play)
        tr.addWidget(self.btn_play)

        self.lbl_clock = QLabel("00:00:00")
        self.lbl_clock.setObjectName("HudMeta")
        self.lbl_clock.setFixedWidth(64)
        tr.addWidget(self.lbl_clock)

        self.scrubber = QSlider(Qt.Orientation.Horizontal)
        self.scrubber.setRange(0, 10000)
        self.scrubber.sliderPressed.connect(self._on_scrub_start)
        self.scrubber.sliderReleased.connect(self._on_scrub_end)
        self.scrubber.valueChanged.connect(self._on_scrub_move)
        tr.addWidget(self.scrubber, 1)

        # Speed buttons
        self._spd_group = QButtonGroup(self)
        self._spd_group.setExclusive(True)
        for mult in (1, 2, 5, 10, 25, 50):
            sb = QPushButton(f"{mult}x")
            sb.setCheckable(True)
            sb.setFixedWidth(38)
            if mult == 10:
                sb.setChecked(True)
            sb.clicked.connect(lambda _=False, m=float(mult): self._set_speed(m))
            self._spd_group.addButton(sb)
            tr.addWidget(sb)

        # Camera mode buttons
        cam_sep = QLabel("|")
        cam_sep.setStyleSheet("color: #252A38;")
        tr.addWidget(cam_sep)

        self._cam_group = QButtonGroup(self)
        self._cam_group.setExclusive(True)
        for label, mode in [
            ("ORBIT", "orbit"),
            ("TOP", "top"),
            ("FOLLOW", "follow"),
            ("CHASE", "chase"),
            ("ONBOARD", "onboard"),
        ]:
            cb = QPushButton(label)
            cb.setCheckable(True)
            if mode == "orbit":
                cb.setChecked(True)
            cb.clicked.connect(lambda _=False, m=mode: self._set_camera_mode(m))
            self._cam_group.addButton(cb)
            tr.addWidget(cb)

        ov_sep = QLabel("|")
        ov_sep.setStyleSheet("color: #252A38;")
        tr.addWidget(ov_sep)

        self.btn_line = QPushButton("LINE")
        self.btn_line.setCheckable(True)
        self.btn_line.setChecked(True)
        self.btn_line.clicked.connect(lambda checked: self.viewport3d.set_show_racing_line(checked))
        tr.addWidget(self.btn_line)

        self.btn_tags = QPushButton("TAGS")
        self.btn_tags.setCheckable(True)
        self.btn_tags.setChecked(True)
        self.btn_tags.clicked.connect(lambda checked: self.viewport3d.set_show_labels(checked))
        tr.addWidget(self.btn_tags)

        self.btn_audio = QPushButton("SOUND")
        self.btn_audio.setCheckable(True)
        self.btn_audio.setChecked(True)
        self.btn_audio.clicked.connect(self._on_audio_toggled)
        tr.addWidget(self.btn_audio)

        hl.addLayout(tr)

        # Row 2: Live Focused Car Telemetry HUD
        hud_row = QHBoxLayout()
        hud_row.setSpacing(20)

        self.lbl_hud_driver = QLabel("FOCUS: —")
        self.lbl_hud_driver.setStyleSheet("color: #FFFFFF; font-weight: 800; font-size: 14px; letter-spacing: 1px;")
        self.lbl_hud_driver.setFixedWidth(160)
        hud_row.addWidget(self.lbl_hud_driver)

        # Speed
        spd_box = QHBoxLayout()
        spd_box.setSpacing(6)
        self.lbl_hud_speed = QLabel("000")
        self.lbl_hud_speed.setObjectName("HudBigNum")
        lbl_kmh = QLabel("KM/H")
        lbl_kmh.setObjectName("SectionTag")
        spd_box.addWidget(self.lbl_hud_speed)
        spd_box.addWidget(lbl_kmh)
        hud_row.addLayout(spd_box)

        # Gear
        gear_box = QHBoxLayout()
        gear_box.setSpacing(6)
        lbl_g = QLabel("GEAR")
        lbl_g.setObjectName("SectionTag")
        self.lbl_hud_gear = QLabel("N")
        self.lbl_hud_gear.setObjectName("HudGear")
        gear_box.addWidget(lbl_g)
        gear_box.addWidget(self.lbl_hud_gear)
        hud_row.addLayout(gear_box)

        # Throttle / Brake bars
        pedals = QVBoxLayout()
        pedals.setSpacing(4)
        self.bar_throttle = QProgressBar()
        self.bar_throttle.setObjectName("PedalThrottle")
        self.bar_throttle.setRange(0, 100)
        self.bar_throttle.setTextVisible(False)
        self.bar_throttle.setFixedWidth(220)

        self.bar_brake = QProgressBar()
        self.bar_brake.setObjectName("PedalBrake")
        self.bar_brake.setRange(0, 100)
        self.bar_brake.setTextVisible(False)
        self.bar_brake.setFixedWidth(220)

        pedals.addWidget(self.bar_throttle)
        pedals.addWidget(self.bar_brake)
        hud_row.addLayout(pedals)

        self.lbl_drs = QLabel("DRS OFF")
        self.lbl_drs.setObjectName("DrsOff")
        hud_row.addWidget(self.lbl_drs)

        # Live RPM & Power Unit badge
        rpm_box = QVBoxLayout()
        rpm_box.setSpacing(2)
        self.lbl_hud_rpm = QLabel("00000 RPM")
        self.lbl_hud_rpm.setStyleSheet("color: #CBD5E1; font-family: Menlo, monospace; font-size: 11px; font-weight: 700;")
        self.lbl_hud_pu = QLabel("PU: —")
        self.lbl_hud_pu.setStyleSheet("color: #64748B; font-family: Menlo, monospace; font-size: 9px; font-weight: 700;")
        rpm_box.addWidget(self.lbl_hud_rpm)
        rpm_box.addWidget(self.lbl_hud_pu)
        hud_row.addLayout(rpm_box)

        hud_row.addStretch(1)

        # Real F1 Car Studio Render Thumbnail right inside the HUD
        self.lbl_hud_car_img = QLabel()
        self.lbl_hud_car_img.setFixedSize(190, 52)
        self.lbl_hud_car_img.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        hud_row.addWidget(self.lbl_hud_car_img)

        hl.addLayout(hud_row)
        vbox.addWidget(hud)
        self.pages.addWidget(page)

    def _build_onboard_overlay(self) -> None:
        """F1 TV-style Onboard Broadcast Halo Telemetry Overlay (bottom-center of 3D viewport)."""
        self.onboard_card = QFrame(self.viewport3d)
        self.onboard_card.setStyleSheet(
            "QFrame#OnboardHalo { background-color: rgba(8, 10, 15, 225); "
            "border: 1px solid #2A3142; border-top: 3px solid #E10600; border-radius: 12px; }"
            "QLabel { background: transparent; border: none; }"
        )
        self.onboard_card.setObjectName("OnboardHalo")
        self.onboard_card.setFixedSize(560, 128)
        self.onboard_card.move(24, 20)
        self.onboard_card.setVisible(False)

        lay = QVBoxLayout(self.onboard_card)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)

        # Row 1: 15 Live F1 TV Steering-Wheel RPM Shift Light LEDs
        led_row = QHBoxLayout()
        led_row.setSpacing(4)
        self._rpm_leds: list[QFrame] = []
        for _ in range(15):
            led = QFrame()
            led.setFixedHeight(6)
            led.setStyleSheet("background-color: #1B202D; border-radius: 3px;")
            self._rpm_leds.append(led)
            led_row.addWidget(led)
        lay.addLayout(led_row)

        # Row 2: F1 TV Broadcast Telemetry Cluster (Driver Headshot | Speed & Gear | Throttle/Brake | Real Car)
        mid = QHBoxLayout()
        mid.setSpacing(12)

        self.lbl_ob_headshot = QLabel()
        self.lbl_ob_headshot.setFixedSize(54, 54)
        self.lbl_ob_headshot.setScaledContents(True)
        mid.addWidget(self.lbl_ob_headshot)

        drv_col = QVBoxLayout()
        drv_col.setSpacing(2)
        self.lbl_ob_driver = QLabel("VER // P1")
        self.lbl_ob_driver.setStyleSheet("color: #FFFFFF; font-weight: 800; font-size: 14px; letter-spacing: 0.6px;")
        self.lbl_ob_team = QLabel("RED BULL RACING · HONDA RBPT")
        self.lbl_ob_team.setStyleSheet("color: #94A3B8; font-family: Menlo, monospace; font-size: 9px; font-weight: 700;")
        self.lbl_ob_rpm = QLabel("11,450 RPM  ·  DRS OFF")
        self.lbl_ob_rpm.setStyleSheet("color: #E2E8F0; font-family: Menlo, monospace; font-size: 10px;")
        drv_col.addWidget(self.lbl_ob_driver)
        drv_col.addWidget(self.lbl_ob_team)
        drv_col.addWidget(self.lbl_ob_rpm)
        mid.addLayout(drv_col, 1)

        # Center Big Broadcast Speed + Gear
        self.lbl_ob_speed = QLabel("312")
        self.lbl_ob_speed.setStyleSheet("color: #FFFFFF; font-family: Menlo, monospace; font-size: 28px; font-weight: 800;")
        mid.addWidget(self.lbl_ob_speed)

        self.lbl_ob_gear = QLabel("8")
        self.lbl_ob_gear.setStyleSheet(
            "background-color: #E10600; color: #FFFFFF; font-family: Menlo, monospace; "
            "font-size: 20px; font-weight: 900; padding: 4px 10px; border-radius: 4px;"
        )
        mid.addWidget(self.lbl_ob_gear)

        # Real official F1 car studio PNG
        self.lbl_ob_car = QLabel()
        self.lbl_ob_car.setFixedSize(165, 52)
        self.lbl_ob_car.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        mid.addWidget(self.lbl_ob_car)

        lay.addLayout(mid)

        # Row 3: Dual Throttle (green) & Brake (red) broadcast bars
        bars = QHBoxLayout()
        bars.setSpacing(8)
        self.ob_bar_thr = QProgressBar()
        self.ob_bar_thr.setObjectName("PedalThrottle")
        self.ob_bar_thr.setRange(0, 100)
        self.ob_bar_thr.setTextVisible(False)
        self.ob_bar_brk = QProgressBar()
        self.ob_bar_brk.setObjectName("PedalBrake")
        self.ob_bar_brk.setRange(0, 100)
        self.ob_bar_brk.setTextVisible(False)
        bars.addWidget(self.ob_bar_thr, 1)
        bars.addWidget(self.ob_bar_brk, 1)
        lay.addLayout(bars)

    def _build_telemetry_page(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("DRIVER A"))
        self.cmb_tel_d1 = QComboBox()
        self.cmb_tel_d1.currentIndexChanged.connect(self._refresh_telemetry_plot)
        ctrl.addWidget(self.cmb_tel_d1)

        ctrl.addWidget(QLabel("DRIVER B"))
        self.cmb_tel_d2 = QComboBox()
        self.cmb_tel_d2.currentIndexChanged.connect(self._refresh_telemetry_plot)
        ctrl.addWidget(self.cmb_tel_d2)

        self.lbl_tel_summary = QLabel("Load a session to compare fastest-lap telemetry.")
        self.lbl_tel_summary.setStyleSheet("color: #94A3B8; font-family: Menlo, monospace; margin-left: 12px;")
        ctrl.addWidget(self.lbl_tel_summary, 1)
        lay.addLayout(ctrl)

        self.tel_chart = TelemetryComparisonWidget()
        lay.addWidget(self.tel_chart, 1)
        self.pages.addWidget(page)

    def _build_strategy_page(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.tyre_chart = TyreStrategyWidget()
        self.pos_chart = PositionChartWidget()
        splitter.addWidget(self.tyre_chart)
        splitter.addWidget(self.pos_chart)
        splitter.setSizes([720, 720])
        lay.addWidget(splitter)
        self.pages.addWidget(page)

    def _build_race_control_page(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.weather_chart = WeatherChartWidget()
        splitter.addWidget(self.weather_chart)

        rc_box = QWidget()
        rc_lay = QVBoxLayout(rc_box)
        rc_lay.setContentsMargins(0, 6, 0, 0)
        self.inp_rc_filter = QLineEdit()
        self.inp_rc_filter.setPlaceholderText("Filter Race Control (SAFETY CAR, PENALTY, TRACK LIMITS, FLAG...)")
        self.inp_rc_filter.textChanged.connect(self._filter_rc_messages)
        rc_lay.addWidget(self.inp_rc_filter)

        self.tbl_rc = QTableWidget()
        self.tbl_rc.setAlternatingRowColors(True)
        self.tbl_rc.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_rc.verticalHeader().setVisible(False)
        rc_lay.addWidget(self.tbl_rc, 1)

        splitter.addWidget(rc_box)
        splitter.setSizes([420, 320])
        lay.addWidget(splitter)
        self.pages.addWidget(page)

    # ------------------------------------------------------------------
    # Async & Auth
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool, msg: str) -> None:
        self.lbl_status.setText(msg)
        self.btn_load.setEnabled(not busy)
        if busy:
            self.busy_bar.setRange(0, 0)
            self.busy_bar.setVisible(True)
        else:
            self.busy_bar.setRange(0, 1)
            self.busy_bar.setValue(1)
            self.busy_bar.setVisible(False)

    def _run_async(self, fn: Callable[..., Any], on_ok: Callable[[Any], None], *args: Any) -> None:
        worker = AsyncWorker(fn, *args)
        self._workers.append(worker)

        def _cleanup() -> None:
            if worker in self._workers:
                self._workers.remove(worker)

        worker.finished_ok.connect(on_ok)
        worker.failed.connect(self._on_worker_error)
        worker.finished.connect(_cleanup)
        worker.start()

    def _on_worker_error(self, err: str) -> None:
        self._set_busy(False, f"ERROR: {err}")
        QMessageBox.warning(self, "Error", err)

    def _update_auth_button(self) -> None:
        if has_valid_f1_auth():
            self.btn_auth.setText("F1 AUTH: ON")
            self.btn_auth.setStyleSheet("border-color: #166534; color: #4ADE80;")
        else:
            self.btn_auth.setText("F1 LOGIN")
            self.btn_auth.setStyleSheet("border-color: #B45309; color: #FBBF24;")

    def _on_auth_clicked(self) -> None:
        if has_valid_f1_auth():
            if QMessageBox.question(self, "F1 Auth", "Sign out of Formula 1 account?") == QMessageBox.StandardButton.Yes:
                sign_out_f1()
                self._update_auth_button()
            return
        self._prompt_login_and_then(None)

    def _prompt_login_and_then(self, pending: tuple[int, str, str] | None) -> None:
        dlg = F1LoginDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        email, pwd = dlg.credentials()
        if not email or not pwd:
            return
        self._set_busy(True, "Signing in to Formula 1...")

        def _done(_: Any) -> None:
            self._update_auth_button()
            self._set_busy(False, "F1 authentication active.")
            if pending is not None:
                self._load_session_async(*pending)

        self._run_async(sign_in_f1, _done, email, pwd)

    # ------------------------------------------------------------------
    # Schedule & Full 3D Session Load
    # ------------------------------------------------------------------
    def _on_year_changed(self) -> None:
        y = self.cmb_year.currentData()
        if y:
            self._load_schedule_async(int(y))

    def _load_schedule_async(self, year: int) -> None:
        self._set_busy(True, f"Loading {year} calendar...")
        self._run_async(get_season_schedule, self._on_schedule_loaded, year)

    def _on_schedule_loaded(self, df: pd.DataFrame) -> None:
        self.schedule_df = df
        self.cmb_event.blockSignals(True)
        self.cmb_event.clear()
        for name in df["EventName"].tolist():
            self.cmb_event.addItem(name, name)
        self.cmb_event.blockSignals(False)
        self._on_event_changed()
        self._set_busy(False, f"READY  |  {len(df)} Grands Prix loaded. Select a session or click SPAIN 24 / MONZA 24.")

        # Auto-load a session immediately on first launch if F1 auth is already active
        if self.replay is None and has_valid_f1_auth() and not df.empty:
            self._load_session_async(2024, "Bahrain Grand Prix", "Race")

    def _on_event_changed(self) -> None:
        if self.schedule_df.empty:
            return
        ev = self.cmb_event.currentData()
        if not ev:
            return
        row = self.schedule_df[self.schedule_df["EventName"] == ev].iloc[0]
        self.cmb_session.clear()
        for s in get_available_sessions(row):
            self.cmb_session.addItem(s, s)

    def _on_load_clicked(self) -> None:
        y = self.cmb_year.currentData()
        ev = self.cmb_event.currentData()
        s = self.cmb_session.currentData()
        if y and ev and s:
            self._load_session_async(int(y), str(ev), str(s))

    def _load_session_async(self, year: int, event_name: str, session_name: str) -> None:
        if not has_valid_f1_auth():
            self._prompt_login_and_then((year, event_name, session_name))
            return

        self._pause()
        self.audio_engine.stop()
        self._load_seq += 1
        req_seq = self._load_seq
        self._set_busy(True, f"Loading & building 3D telemetry tensor for {event_name} {year} ({session_name})...")

        def _worker_load() -> tuple[int, Any, ReplayData]:
            sess = ensure_telemetry_loaded(year, event_name, session_name)
            rep = build_replay_data(sess, year, session_name, sample_hz=4.0)
            return req_seq, sess, rep

        self._run_async(_worker_load, self._on_replay_ready)

    def _on_replay_ready(self, payload: tuple[int, Any, ReplayData]) -> None:
        req_seq, session, replay = payload
        if req_seq != self._load_seq:
            return
        self.session = session
        self.replay = replay
        self._t_current = replay.t_start
        self._focused_idx = 0
        self._media_loaded_for = ""

        self.lbl_session_tag.setText(f"{replay.event_name.upper()} {replay.year} // {replay.session_name.upper()}")
        self.setWindowTitle(f"PITWALL // {replay.event_name} {replay.year} ({replay.session_name})")

        # Populate 3D Viewport
        self.viewport3d.load_replay(replay)
        self._init_timing_tower(replay)
        self._populate_telemetry_combos(replay)

        # Populate Strategy, Position, Weather, Race Control
        self.tyre_chart.update_data(session)
        self.pos_chart.update_data(session)
        self.weather_chart.update_data(session)
        self.rcm_df = session.race_control_messages.copy() if session.race_control_messages is not None else pd.DataFrame()
        self._filter_rc_messages()

        # Render frame 0 and start playing automatically!
        self._render_current_frame(force_tower=True)
        self._set_busy(False, f"LIVE 3D READY  |  {replay.event_name} {replay.year}  ·  {len(replay.times):,} frames @ 60 FPS")
        self._play()

    # ------------------------------------------------------------------
    # 60 FPS Replay Playback Loop
    # ------------------------------------------------------------------
    def _play(self) -> None:
        if self.replay is None:
            return
        self._playing = True
        self.btn_play.setText("PAUSE")
        self._last_tick = time.perf_counter()
        self._timer.start()

    def _pause(self) -> None:
        self._playing = False
        self.btn_play.setText("PLAY")
        self._timer.stop()
        self.audio_engine.update(4500.0, 0.0, 1, "", False)

    def _toggle_play(self) -> None:
        if self._playing:
            self._pause()
        else:
            self._play()

    def _set_speed(self, mult: float) -> None:
        self._speed_mult = mult

    def _set_camera_mode(self, mode: str) -> None:
        self._camera_mode = mode
        self.viewport3d.set_camera_mode(mode)
        self.onboard_card.setVisible(mode == "onboard" and self.replay is not None)
        if mode == "onboard":
            self.onboard_card.raise_()

    def _on_audio_toggled(self, checked: bool) -> None:
        self.audio_engine.set_enabled(checked)
        self.btn_audio.setText("SOUND" if checked else "MUTED")

    def _load_focused_media_async(self, drv: str, team: str, year: int, headshot_url: str) -> None:
        cache_key = f"{year}:{drv}:{team}"
        if cache_key == self._media_loaded_for:
            return
        self._media_loaded_for = cache_key

        def _fetch() -> tuple[str, Path | None, Path | None]:
            return cache_key, fetch_team_car_image(team, year), fetch_driver_headshot(drv, headshot_url)

        def _apply(res: tuple[str, Path | None, Path | None]) -> None:
            key, car_path, hs_path = res
            if key != self._media_loaded_for:
                return
            if car_path and car_path.exists():
                pm = QPixmap(str(car_path))
                if not pm.isNull():
                    self.lbl_hud_car_img.setPixmap(
                        pm.scaled(190, 52, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
                    self.lbl_ob_car.setPixmap(
                        pm.scaled(165, 52, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
            if hs_path and hs_path.exists():
                pm_h = QPixmap(str(hs_path))
                if not pm_h.isNull():
                    self.lbl_ob_headshot.setPixmap(pm_h)

        self._run_async(_fetch, _apply)

    def _on_scrub_start(self) -> None:
        self._scrubbing = True

    def _on_scrub_end(self) -> None:
        self._scrubbing = False

    def _on_scrub_move(self, val: int) -> None:
        if self.replay is None or not self._scrubbing:
            return
        frac = val / 10000.0
        self._t_current = self.replay.t_start + frac * (self.replay.t_end - self.replay.t_start)
        self._render_current_frame(force_tower=True)

    def _on_playback_tick(self) -> None:
        if self.replay is None or not self._playing:
            return
        now = time.perf_counter()
        dt = min(now - self._last_tick, 0.1)
        self._last_tick = now

        self._t_current += dt * self._speed_mult
        if self._t_current >= self.replay.t_end:
            self._t_current = self.replay.t_end
            self._pause()

        if not self._scrubbing:
            frac = (self._t_current - self.replay.t_start) / max(self.replay.t_end - self.replay.t_start, 1e-6)
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(int(frac * 10000))
            self.scrubber.blockSignals(False)

        force_tower = (now - self._last_tower_update) >= 0.25
        if force_tower:
            self._last_tower_update = now
        self._render_current_frame(force_tower=force_tower)

    def _render_current_frame(self, force_tower: bool = False) -> None:
        rep = self.replay
        if rep is None:
            return

        frame, active, idx = sample_replay_frame(rep, self._t_current)
        self.viewport3d.update_cars(frame, active)

        # Update HUD for focused car
        f_idx = min(self._focused_idx, len(rep.drivers) - 1)
        drv = rep.drivers[f_idx]
        team = rep.driver_teams.get(drv, "")
        pu_name = get_power_unit_for_team(team)
        col = rep.driver_colors.get(drv, "#FFFFFF")
        spd = int(round(float(frame[f_idx, 3])))
        thr = int(round(float(frame[f_idx, 4])))
        brk = int(round(float(frame[f_idx, 5])))
        gear = int(round(float(frame[f_idx, 6])))
        drs = bool(frame[f_idx, 7] >= 0.5)
        rpm = float(frame[f_idx, 9]) if frame.shape[1] > 9 else 0.0
        if rpm < 1000.0 and spd > 10:
            rpm = 5500.0 + spd * 22.0

        self.lbl_hud_driver.setText(f"{drv}  ·  {team[:14]}")
        self.lbl_hud_driver.setStyleSheet(f"color: {col}; font-weight: 800; font-size: 13px;")
        self.lbl_hud_speed.setText(f"{spd:03d}")
        self.lbl_hud_gear.setText(str(gear) if gear > 0 else "N")
        self.bar_throttle.setValue(max(0, min(100, thr)))
        self.bar_brake.setValue(max(0, min(100, brk)))
        self.lbl_drs.setText("DRS ON" if drs else "DRS OFF")
        self.lbl_drs.setObjectName("DrsOn" if drs else "DrsOff")
        self.lbl_drs.style().unpolish(self.lbl_drs)
        self.lbl_drs.style().polish(self.lbl_drs)
        self.lbl_hud_rpm.setText(f"{int(round(rpm)):05d} RPM")
        self.lbl_hud_pu.setText(f"PU: {pu_name}")

        # Real-time V6 Turbo Hybrid engine sound for focused car
        self.audio_engine.update(rpm, float(thr), gear, team, self._playing and bool(active[f_idx]))

        # Load real official car & driver photo when focused car changes
        self._load_focused_media_async(drv, team, rep.year, rep.driver_headshots.get(drv, ""))

        # Update F1 TV Onboard Broadcast Halo Overlay & 15 RPM shift-light LEDs
        if self._camera_mode == "onboard":
            if not self.onboard_card.isVisible():
                self.onboard_card.setVisible(True)
                self.onboard_card.raise_()
            # Keep centered horizontally near bottom of 3D viewport like F1 TV!
            cx = max(12, (self.viewport3d.width() - self.onboard_card.width()) // 2)
            cy = max(12, self.viewport3d.height() - self.onboard_card.height() - 16)
            self.onboard_card.move(cx, cy)

            pos_now = int(rep.positions[idx, f_idx]) if rep.positions.size else (f_idx + 1)
            self.lbl_ob_driver.setText(f"P{pos_now}  {drv}  //  ONBOARD T-CAM")
            self.lbl_ob_driver.setStyleSheet(f"color: {col}; font-weight: 800; font-size: 14px;")
            self.lbl_ob_team.setText(f"{team.upper()}  ·  {pu_name}")
            self.lbl_ob_rpm.setText(f"{int(round(rpm)):,} RPM  ·  {'DRS ACTIVE' if drs else 'DRS OFF'}")
            self.lbl_ob_speed.setText(f"{spd:03d}")
            self.lbl_ob_gear.setText(str(gear) if gear > 0 else "N")
            self.ob_bar_thr.setValue(max(0, min(100, thr)))
            self.ob_bar_brk.setValue(max(0, min(100, brk)))

            lit = int(max(0, min(15, (rpm - 6800.0) / 340.0)))
            for i_led, led in enumerate(self._rpm_leds):
                if i_led < lit:
                    lcol = "#22C55E" if i_led < 5 else ("#E10600" if i_led < 10 else "#A855F7")
                else:
                    lcol = "#1B202D"
                led.setStyleSheet(f"background-color: {lcol}; border-radius: 3px;")

        self.lbl_clock.setText(_format_race_clock(self._t_current - rep.t_start))

        leader_lap = int(rep.lap_numbers[idx].max()) if rep.lap_numbers.size else 0
        self.lbl_lap_counter.setText(f"LAP {leader_lap} / {rep.total_laps or '—'}")

        if force_tower:
            self._update_timing_tower(rep, frame, idx)

    # ------------------------------------------------------------------
    # Timing Tower & Secondary Views
    # ------------------------------------------------------------------
    def _init_timing_tower(self, rep: ReplayData) -> None:
        self.tbl_tower.setRowCount(len(rep.drivers))
        self._tower_order: list[int] = list(range(len(rep.drivers)))

    def _update_timing_tower(self, rep: ReplayData, frame: Any, idx: int) -> None:
        # Sort drivers by race position at current frame
        pos_arr = rep.positions[idx]
        order = sorted(range(len(rep.drivers)), key=lambda i: (int(pos_arr[i]), i))
        self._tower_order = order

        for row_i, d_idx in enumerate(order):
            drv = rep.drivers[d_idx]
            col = rep.driver_colors.get(drv, "#E2E8F0")
            comp = rep.compound_names[int(rep.compound_idx[idx, d_idx])]
            comp_short = comp[0] if comp != "UNKNOWN" else "—"
            comp_col = get_compound_color_safe(comp)
            spd = int(round(float(frame[d_idx, 3])))
            lap_n = int(rep.lap_numbers[idx, d_idx])

            items = [
                QTableWidgetItem(f"{row_i + 1:02d}"),
                QTableWidgetItem(drv),
                QTableWidgetItem(comp_short),
                QTableWidgetItem(f"{spd}"),
                QTableWidgetItem(f"L{lap_n}"),
            ]
            items[0].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            items[1].setForeground(QColor(col))
            items[1].setFont(QFont("Menlo", 11, QFont.Weight.Bold))
            items[2].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            items[2].setForeground(QColor(comp_col))
            items[2].setFont(QFont("Menlo", 11, QFont.Weight.Bold))
            items[3].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            items[4].setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            for c_i, it in enumerate(items):
                self.tbl_tower.setItem(row_i, c_i, it)

    def _on_tower_row_clicked(self, row: int, _col: int) -> None:
        if hasattr(self, "_tower_order") and 0 <= row < len(self._tower_order):
            self._focused_idx = self._tower_order[row]
            self.viewport3d.set_focused_driver(self._focused_idx)
            self._render_current_frame(force_tower=False)

    def _populate_telemetry_combos(self, rep: ReplayData) -> None:
        avail = [d for d in rep.drivers if d in rep.fastest_laps]
        for cmb in (self.cmb_tel_d1, self.cmb_tel_d2):
            cmb.blockSignals(True)
            cmb.clear()
            for d in avail:
                cmb.addItem(d, d)
        if len(avail) >= 2:
            self.cmb_tel_d1.setCurrentIndex(0)
            self.cmb_tel_d2.setCurrentIndex(1)
        for cmb in (self.cmb_tel_d1, self.cmb_tel_d2):
            cmb.blockSignals(False)
        self._refresh_telemetry_plot()

    def _refresh_telemetry_plot(self) -> None:
        if self.replay is None:
            return
        d1 = self.cmb_tel_d1.currentData()
        d2 = self.cmb_tel_d2.currentData()
        if not d1 or not d2 or d1 not in self.replay.fastest_laps or d2 not in self.replay.fastest_laps:
            return
        t1, l1 = self.replay.fastest_laps[d1]
        t2, l2 = self.replay.fastest_laps[d2]
        diff_s = (l2["LapTime"] - l1["LapTime"]).total_seconds()
        self.lbl_tel_summary.setText(
            f"{d1} {format_laptime(l1['LapTime'])} ({t1['Speed'].max():.0f} km/h)   VS   "
            f"{d2} {format_laptime(l2['LapTime'])} ({t2['Speed'].max():.0f} km/h)   |   DELTA {diff_s:+.3f}s"
        )
        self.tel_chart.update_comparison(
            t1,
            t2,
            d1,
            d2,
            self.replay.driver_colors.get(d1, "#E10600"),
            self.replay.driver_colors.get(d2, "#38BDF8"),
            circuit_info=self.replay.circuit_info,
        )

    def _filter_rc_messages(self) -> None:
        df = self.rcm_df
        if df is None or df.empty:
            self.tbl_rc.setRowCount(0)
            return
        q = self.inp_rc_filter.text().strip()
        if q and "Message" in df.columns:
            df = df[df["Message"].astype(str).str.contains(q, case=False, na=False)]
        cols = [c for c in ["Time", "Lap", "Category", "Flag", "Message"] if c in df.columns]
        self.tbl_rc.setColumnCount(len(cols))
        self.tbl_rc.setHorizontalHeaderLabels([c.upper() for c in cols])
        self.tbl_rc.setRowCount(len(df))
        for r_i, (_, row) in enumerate(df.iterrows()):
            for c_i, col in enumerate(cols):
                val = row[col]
                self.tbl_rc.setItem(r_i, c_i, QTableWidgetItem("" if pd.isna(val) else str(val)))
        self.tbl_rc.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_rc.horizontalHeader().setStretchLastSection(True)

    def closeEvent(self, event: Any) -> None:
        self._timer.stop()
        self.audio_engine.stop()
        for w in list(self._workers):
            if w.isRunning():
                w.quit()
                w.wait(500)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyleSheet(WORKSTATION_QSS)
    win = PitWallWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
