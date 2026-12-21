"""F1 Pit Wall Studio — Native Desktop Application (PySide6 + PyQtGraph + FastF1)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import PySide6

# Qt 6.12+ on macOS skips plugins inside dot-prefixed folders like `.venv`.
# Symlink platform plugins into a non-hidden temp folder so `cocoa` always loads.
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
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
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
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.backend import (
    SESSION_LABELS,
    ensure_telemetry_loaded,
    format_laptime,
    get_available_sessions,
    get_circuit_info_safe,
    get_driver_color_safe,
    get_driver_list,
    get_lap_telemetry,
    get_season_schedule,
    has_valid_f1_auth,
    init_cache,
    is_telemetry_loaded,
    load_session_fast,
    sign_in_f1,
    sign_out_f1,
)
from app.widgets import (
    PositionChartWidget,
    TelemetryComparisonWidget,
    TrackMapWidget,
    TyreStrategyWidget,
    WeatherChartWidget,
)

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0D1117;
    color: #E6EDF3;
    font-family: -apple-system, "SF Pro Text", Inter, sans-serif;
    font-size: 13px;
}
QFrame#TopBar {
    background-color: #141923;
    border-bottom: 2px solid #E10600;
}
QFrame#KpiCard {
    background-color: #141923;
    border: 1px solid #232B3A;
    border-radius: 8px;
}
QLabel#KpiLabel {
    color: #8B949E;
    font-size: 11px;
    font-weight: 600;
}
QLabel#KpiValue {
    color: #F8FAFC;
    font-size: 17px;
    font-weight: 700;
}
QLabel#KpiSub {
    color: #94A3B8;
    font-size: 11px;
}
QComboBox, QLineEdit {
    background-color: #1C2331;
    border: 1px solid #2D3748;
    border-radius: 6px;
    padding: 5px 10px;
    color: #E6EDF3;
    min-height: 22px;
}
QComboBox:hover, QLineEdit:hover {
    border-color: #475569;
}
QPushButton {
    background-color: #1C2331;
    border: 1px solid #2D3748;
    border-radius: 6px;
    padding: 6px 12px;
    color: #E6EDF3;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #263145;
    border-color: #475569;
}
QPushButton#PrimaryBtn {
    background-color: #E10600;
    border: 1px solid #E10600;
    color: #FFFFFF;
}
QPushButton#PrimaryBtn:hover {
    background-color: #FF1E17;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #4A1B1A;
    border-color: #4A1B1A;
    color: #94A3B8;
}
QTabWidget::pane {
    border: 1px solid #232B3A;
    border-radius: 6px;
    background-color: #11161F;
}
QTabBar::tab {
    background-color: #141923;
    color: #94A3B8;
    padding: 8px 16px;
    margin-right: 3px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1C2331;
    color: #FFFFFF;
    border-bottom: 2px solid #E10600;
}
QTableWidget {
    background-color: #11161F;
    alternate-background-color: #151C28;
    gridline-color: #232B3A;
    border: none;
    selection-background-color: #263449;
}
QHeaderView::section {
    background-color: #18202D;
    color: #CBD5E1;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #2D3748;
    font-weight: 700;
}
QProgressBar {
    background-color: #1C2331;
    border: 1px solid #2D3748;
    border-radius: 4px;
    height: 10px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #E10600;
    border-radius: 3px;
}
"""


class AsyncWorker(QThread):
    """Generic background thread so FastF1 network/cache I/O never freezes the UI."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            res = self._fn(*self._args, **self._kwargs)
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class KpiCard(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("KpiCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        self.lbl_title = QLabel(title)
        self.lbl_title.setObjectName("KpiLabel")
        self.lbl_val = QLabel("—")
        self.lbl_val.setObjectName("KpiValue")
        self.lbl_sub = QLabel("")
        self.lbl_sub.setObjectName("KpiSub")
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_val)
        lay.addWidget(self.lbl_sub)

    def set_values(self, value: str, sub: str = "") -> None:
        self.lbl_val.setText(value)
        self.lbl_sub.setText(sub)


class F1LoginDialog(QDialog):
    """Native dialog to authenticate with a Formula 1 account (required by FastF1 v3.10+)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Iniciar sesión en Formula 1")
        self.setMinimumWidth(400)

        lay = QVBoxLayout(self)
        info = QLabel(
            "FastF1 v3.10+ requiere una cuenta gratuita de Formula 1 para descargar "
            "telemetría y tiempos oficiales de livetiming.formula1.com.\n"
            "El token se guarda localmente: solo necesitas iniciar sesión una vez."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #94A3B8; margin-bottom: 8px;")
        lay.addWidget(info)

        form = QFormLayout()
        self.inp_email = QLineEdit()
        self.inp_email.setPlaceholderText("tu-correo@ejemplo.com")
        self.inp_pass = QLineEdit()
        self.inp_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.inp_pass.setPlaceholderText("Contraseña de tu cuenta F1")
        form.addRow("Email F1:", self.inp_email)
        form.addRow("Contraseña:", self.inp_pass)
        lay.addLayout(form)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("Iniciar sesión")
        btns.button(QDialogButtonBox.StandardButton.Cancel).setText("Cancelar")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def credentials(self) -> tuple[str, str]:
        return self.inp_email.text().strip(), self.inp_pass.text()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("F1 Pit Wall Studio — Native FastF1 Desktop")
        self.resize(1380, 860)

        init_cache()
        self.schedule_df = pd.DataFrame()
        self.session: Any | None = None
        self.session_key: tuple[int, str, str] | None = None
        self.circuit_info: Any | None = None
        self.drivers: list[str] = []
        self.rcm_df = pd.DataFrame()
        self._workers: list[AsyncWorker] = []

        self._build_ui()
        self._load_schedule_async(2024)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top Toolbar
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(14, 10, 14, 10)
        tb.setSpacing(10)

        brand = QLabel("🏎️ F1 PIT WALL")
        brand.setFont(QFont("Inter", 14, QFont.Weight.Bold))
        brand.setStyleSheet("color: #FFFFFF; letter-spacing: 0.5px;")
        tb.addWidget(brand)

        self.cmb_year = QComboBox()
        for y in range(2025, 2017, -1):
            self.cmb_year.addItem(str(y), y)
        self.cmb_year.setCurrentText("2024")
        self.cmb_year.currentIndexChanged.connect(self._on_year_changed)
        tb.addWidget(self.cmb_year)

        self.cmb_event = QComboBox()
        self.cmb_event.setMinimumWidth(220)
        self.cmb_event.currentIndexChanged.connect(self._on_event_changed)
        tb.addWidget(self.cmb_event)

        self.cmb_session = QComboBox()
        self.cmb_session.setMinimumWidth(175)
        tb.addWidget(self.cmb_session)

        self.btn_load = QPushButton("⚡ Cargar sesión")
        self.btn_load.setObjectName("PrimaryBtn")
        self.btn_load.clicked.connect(self._on_load_clicked)
        tb.addWidget(self.btn_load)

        tb.addStretch(1)

        # Quick presets
        for label, preset in [
            ("🇮🇹 Monza 24", (2024, "Italian Grand Prix", "Race")),
            ("🇲🇨 Mónaco 24 Q", (2024, "Monaco Grand Prix", "Qualifying")),
            ("🇬🇧 Silverstone 24", (2024, "British Grand Prix", "Race")),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, p=preset: self._load_session_async(*p))
            tb.addWidget(btn)

        self.btn_auth = QPushButton()
        self.btn_auth.clicked.connect(self._on_auth_clicked)
        tb.addWidget(self.btn_auth)
        self._update_auth_button()

        root.addWidget(top_bar)

        # Body container
        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(14, 12, 14, 10)
        body_lay.setSpacing(10)

        # KPI Strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.kpi_p1 = KpiCard("P1 DE LA SESIÓN")
        self.kpi_fast = KpiCard("VUELTA MÁS RÁPIDA")
        self.kpi_temp = KpiCard("TEMP. PISTA / CLIMA")
        self.kpi_laps = KpiCard("VUELTAS / PILOTOS")
        for card in (self.kpi_p1, self.kpi_fast, self.kpi_temp, self.kpi_laps):
            kpi_row.addWidget(card)
        body_lay.addLayout(kpi_row)

        # Main Tabs
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        body_lay.addWidget(self.tabs, 1)

        self._build_results_tab()
        self._build_telemetry_tab()
        self._build_track_tab()
        self._build_strategy_tab()
        self._build_weather_tab()

        # Bottom Status Strip
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("Listo. Selecciona un Gran Premio o usa un acceso rápido arriba.")
        self.lbl_status.setStyleSheet("color: #94A3B8;")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        status_row.addWidget(self.lbl_status, 1)
        status_row.addWidget(self.progress)
        body_lay.addLayout(status_row)

        root.addWidget(body, 1)

    def _build_results_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.tbl_results = QTableWidget()
        self.tbl_results.setAlternatingRowColors(True)
        self.tbl_results.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_results.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_results.verticalHeader().setVisible(False)

        self.pos_chart = PositionChartWidget()
        splitter.addWidget(self.tbl_results)
        splitter.addWidget(self.pos_chart)
        splitter.setSizes([580, 740])

        lay.addWidget(splitter)
        self.tabs.addTab(tab, "🏁 Resultados y Carrera")

    def _build_telemetry_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Piloto 1:"))
        self.cmb_tel_d1 = QComboBox()
        self.cmb_tel_d1.currentIndexChanged.connect(self._refresh_telemetry_plot)
        ctrl.addWidget(self.cmb_tel_d1)

        ctrl.addWidget(QLabel("Piloto 2:"))
        self.cmb_tel_d2 = QComboBox()
        self.cmb_tel_d2.currentIndexChanged.connect(self._refresh_telemetry_plot)
        ctrl.addWidget(self.cmb_tel_d2)

        self.lbl_tel_summary = QLabel("Carga una sesión para comparar telemetría de vuelta rápida.")
        self.lbl_tel_summary.setStyleSheet("color: #CBD5E1; font-weight: 600; margin-left: 12px;")
        ctrl.addWidget(self.lbl_tel_summary, 1)

        lay.addLayout(ctrl)
        self.tel_chart = TelemetryComparisonWidget()
        lay.addWidget(self.tel_chart, 1)
        self.tabs.addTab(tab, "📈 Telemetría Head-to-Head")

    def _build_track_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Modo:"))
        self.cmb_map_mode = QComboBox()
        self.cmb_map_mode.addItem("Dominancia (2 pilotos)", "dominance")
        self.cmb_map_mode.addItem("Velocidad (1 piloto)", "Speed")
        self.cmb_map_mode.addItem("Marcha (1 piloto)", "nGear")
        self.cmb_map_mode.addItem("Acelerador (1 piloto)", "Throttle")
        self.cmb_map_mode.currentIndexChanged.connect(self._refresh_track_map)
        ctrl.addWidget(self.cmb_map_mode)

        ctrl.addWidget(QLabel("Piloto A:"))
        self.cmb_map_d1 = QComboBox()
        self.cmb_map_d1.currentIndexChanged.connect(self._refresh_track_map)
        ctrl.addWidget(self.cmb_map_d1)

        ctrl.addWidget(QLabel("Piloto B:"))
        self.cmb_map_d2 = QComboBox()
        self.cmb_map_d2.currentIndexChanged.connect(self._refresh_track_map)
        ctrl.addWidget(self.cmb_map_d2)

        ctrl.addWidget(QLabel("Mini-sectores:"))
        self.sld_ms = QSlider(Qt.Orientation.Horizontal)
        self.sld_ms.setRange(10, 40)
        self.sld_ms.setValue(25)
        self.sld_ms.setFixedWidth(130)
        self.sld_ms.valueChanged.connect(self._refresh_track_map)
        ctrl.addWidget(self.sld_ms)
        ctrl.addStretch(1)

        lay.addLayout(ctrl)
        self.track_chart = TrackMapWidget()
        lay.addWidget(self.track_chart, 1)
        self.tabs.addTab(tab, "🗺️ Mapa del Circuito")

    def _build_strategy_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        self.tyre_chart = TyreStrategyWidget()
        lay.addWidget(self.tyre_chart, 1)
        self.tabs.addTab(tab, "🛞 Estrategia de Neumáticos")

    def _build_weather_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.weather_chart = WeatherChartWidget()
        splitter.addWidget(self.weather_chart)

        rc_box = QWidget()
        rc_lay = QVBoxLayout(rc_box)
        rc_lay.setContentsMargins(0, 6, 0, 0)
        self.inp_rc_filter = QLineEdit()
        self.inp_rc_filter.setPlaceholderText("Filtrar mensajes de Dirección de Carrera (SAFETY CAR, PENALTY, TRACK LIMITS...)")
        self.inp_rc_filter.textChanged.connect(self._filter_rc_messages)
        rc_lay.addWidget(self.inp_rc_filter)

        self.tbl_rc = QTableWidget()
        self.tbl_rc.setAlternatingRowColors(True)
        self.tbl_rc.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_rc.verticalHeader().setVisible(False)
        rc_lay.addWidget(self.tbl_rc, 1)

        splitter.addWidget(rc_box)
        splitter.setSizes([420, 300])
        lay.addWidget(splitter)
        self.tabs.addTab(tab, "🌦️ Clima y Dirección de Carrera")

    # ------------------------------------------------------------------
    # Async Worker Helpers
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool, message: str) -> None:
        self.lbl_status.setText(message)
        self.btn_load.setEnabled(not busy)
        if busy:
            self.progress.setRange(0, 0)
            self.progress.setVisible(True)
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.progress.setVisible(False)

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
        self._set_busy(False, f"Error: {err}")
        QMessageBox.warning(self, "Error al cargar datos", err)

    # ------------------------------------------------------------------
    # Schedule & Session Loading
    # ------------------------------------------------------------------
    def _on_year_changed(self) -> None:
        year = self.cmb_year.currentData()
        if year:
            self._load_schedule_async(int(year))

    def _load_schedule_async(self, year: int) -> None:
        self._set_busy(True, f"Cargando calendario F1 {year}...")
        self._run_async(get_season_schedule, self._on_schedule_loaded, year)

    def _on_schedule_loaded(self, df: pd.DataFrame) -> None:
        self.schedule_df = df
        self.cmb_event.blockSignals(True)
        self.cmb_event.clear()
        for name in df["EventName"].tolist():
            self.cmb_event.addItem(name, name)
        self.cmb_event.blockSignals(False)
        self._on_event_changed()
        self._set_busy(False, f"Calendario listo ({len(df)} Grandes Premios). Elige uno y pulsa ⚡ Cargar sesión.")

    def _on_event_changed(self) -> None:
        if self.schedule_df.empty:
            return
        ev = self.cmb_event.currentData()
        if not ev:
            return
        row = self.schedule_df[self.schedule_df["EventName"] == ev].iloc[0]
        sessions = get_available_sessions(row)
        self.cmb_session.clear()
        for s in sessions:
            self.cmb_session.addItem(SESSION_LABELS.get(s, s), s)

    def _on_load_clicked(self) -> None:
        year = self.cmb_year.currentData()
        ev = self.cmb_event.currentData()
        sess = self.cmb_session.currentData()
        if year and ev and sess:
            self._load_session_async(int(year), str(ev), str(sess))

    def _update_auth_button(self) -> None:
        if has_valid_f1_auth():
            self.btn_auth.setText("🔓 F1 Conectado")
            self.btn_auth.setStyleSheet("border-color: #22C55E; color: #86EFAC;")
        else:
            self.btn_auth.setText("🔑 Login F1")
            self.btn_auth.setStyleSheet("border-color: #F59E0B; color: #FDE68A;")

    def _on_auth_clicked(self) -> None:
        if has_valid_f1_auth():
            reply = QMessageBox.question(
                self,
                "Cuenta Formula 1",
                "Ya tienes una sesión de Formula 1 activa. ¿Quieres cerrar sesión?",
            )
            if reply == QMessageBox.StandardButton.Yes:
                sign_out_f1()
                self._update_auth_button()
                self.lbl_status.setText("Sesión de Formula 1 cerrada.")
            return
        self._prompt_login_and_then(None)

    def _prompt_login_and_then(self, pending_session: tuple[int, str, str] | None) -> None:
        dlg = F1LoginDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        email, password = dlg.credentials()
        if not email or not password:
            QMessageBox.warning(self, "Credenciales incompletas", "Ingresa tu email y contraseña de Formula 1.")
            return

        self._set_busy(True, "Iniciando sesión en Formula 1...")

        def _after_login(_: Any) -> None:
            self._update_auth_button()
            self._set_busy(False, "✅ Sesión de Formula 1 iniciada correctamente.")
            if pending_session is not None:
                self._load_session_async(*pending_session)

        self._run_async(sign_in_f1, _after_login, email, password)

    def _load_session_async(self, year: int, event_name: str, session_name: str) -> None:
        if not has_valid_f1_auth():
            self._prompt_login_and_then((year, event_name, session_name))
            return
        self.session_key = (year, event_name, session_name)
        self._set_busy(True, f"Cargando {event_name} {year} ({session_name})...")
        self._run_async(load_session_fast, self._on_session_fast_loaded, year, event_name, session_name)

    def closeEvent(self, event: Any) -> None:
        for w in list(self._workers):
            if w.isRunning():
                w.quit()
                w.wait(500)
        super().closeEvent(event)

    def _on_session_fast_loaded(self, session: Any) -> None:
        self.session = session
        self.circuit_info = get_circuit_info_safe(session)
        self.drivers = get_driver_list(session)

        self._update_kpis()
        self._populate_results_table()
        self.pos_chart.update_data(session)
        self.tyre_chart.update_data(session)
        self.weather_chart.update_data(session)
        self._populate_rc_table()
        self._populate_driver_combos()

        ev_name = session.event["EventName"]
        self.setWindowTitle(f"F1 Pit Wall Studio — {ev_name} {self.session_key[0]} ({self.session_key[2]})")

        # Immediately preload telemetry in background so Telemetry & Track Map are instant
        if self.session_key and not is_telemetry_loaded(*self.session_key):
            self._set_busy(True, f"{ev_name} cargado. Descargando telemetría en segundo plano...")
            self._run_async(ensure_telemetry_loaded, self._on_telemetry_ready, *self.session_key)
        else:
            self._on_telemetry_ready(session)

    def _on_telemetry_ready(self, session: Any) -> None:
        self.session = session
        self.circuit_info = get_circuit_info_safe(session)
        self._set_busy(False, f"✅ {session.event['EventName']} listo (telemetría completa cargada).")
        self._refresh_telemetry_plot()
        self._refresh_track_map()

    def _on_tab_changed(self, _idx: int) -> None:
        if self.session is None or self.session_key is None:
            return
        if is_telemetry_loaded(*self.session_key):
            self._refresh_telemetry_plot()
            self._refresh_track_map()

    # ------------------------------------------------------------------
    # Populate Views
    # ------------------------------------------------------------------
    def _update_kpis(self) -> None:
        s = self.session
        p1, team = "—", ""
        if s.results is not None and not s.results.empty:
            top = s.results.iloc[0]
            p1 = str(top.get("FullName") or top.get("Abbreviation") or "—")
            team = str(top.get("TeamName") or "")
        self.kpi_p1.set_values(p1, team)

        fast_val, fast_sub = "—", ""
        if s.laps is not None and not s.laps.empty:
            try:
                fl = s.laps.pick_fastest()
                if fl is not None and pd.notna(fl.get("LapTime")):
                    fast_val = format_laptime(fl["LapTime"])
                    fast_sub = f"{fl['Driver']} · Vuelta {int(fl['LapNumber'])}"
            except Exception:
                pass
        self.kpi_fast.set_values(fast_val, fast_sub)

        temp_val, rain_sub = "—", "Sin datos"
        if s.weather_data is not None and not s.weather_data.empty:
            temp_val = f"{s.weather_data['TrackTemp'].mean():.1f} °C"
            rain = "🌧️ Lluvia" if ("Rainfall" in s.weather_data.columns and s.weather_data["Rainfall"].any()) else "☀️ Seco"
            rain_sub = f"Aire {s.weather_data['AirTemp'].mean():.1f} °C · {rain}"
        self.kpi_temp.set_values(temp_val, rain_sub)

        laps_n = int(s.total_laps) if getattr(s, "total_laps", None) else (
            int(s.laps["LapNumber"].max()) if s.laps is not None and not s.laps.empty else 0
        )
        self.kpi_laps.set_values(str(laps_n) if laps_n else "—", f"{len(self.drivers)} pilotos")

    def _populate_results_table(self) -> None:
        res = self.session.results
        if res is None or res.empty:
            self.tbl_results.setRowCount(0)
            return
        cols = [
            c for c in ["Position", "Abbreviation", "FullName", "TeamName", "GridPosition", "Time", "Status", "Points"]
            if c in res.columns
        ]
        self.tbl_results.setColumnCount(len(cols))
        self.tbl_results.setHorizontalHeaderLabels(cols)
        self.tbl_results.setRowCount(len(res))

        for r_idx, (_, row) in enumerate(res.iterrows()):
            for c_idx, col in enumerate(cols):
                val = row[col]
                if col == "Time":
                    txt = format_laptime(val)
                elif pd.isna(val):
                    txt = "—"
                elif isinstance(val, float) and val.is_integer():
                    txt = str(int(val))
                else:
                    txt = str(val)
                self.tbl_results.setItem(r_idx, c_idx, QTableWidgetItem(txt))

        self.tbl_results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_results.horizontalHeader().setStretchLastSection(True)

    def _populate_driver_combos(self) -> None:
        combos = [self.cmb_tel_d1, self.cmb_tel_d2, self.cmb_map_d1, self.cmb_map_d2]
        for cmb in combos:
            cmb.blockSignals(True)
            cmb.clear()
            for d in self.drivers:
                cmb.addItem(d, d)
        if len(self.drivers) >= 2:
            self.cmb_tel_d1.setCurrentIndex(0)
            self.cmb_tel_d2.setCurrentIndex(1)
            self.cmb_map_d1.setCurrentIndex(0)
            self.cmb_map_d2.setCurrentIndex(1)
        for cmb in combos:
            cmb.blockSignals(False)

    def _refresh_telemetry_plot(self) -> None:
        if self.session is None or self.session_key is None or not is_telemetry_loaded(*self.session_key):
            return
        d1 = self.cmb_tel_d1.currentData()
        d2 = self.cmb_tel_d2.currentData()
        if not d1 or not d2:
            return
        l1 = self.session.laps.pick_drivers(d1).pick_fastest()
        l2 = self.session.laps.pick_drivers(d2).pick_fastest()
        if l1 is None or l2 is None:
            return
        t1, t2 = get_lap_telemetry(l1), get_lap_telemetry(l2)
        if t1 is None or t2 is None:
            return

        diff_s = (l2["LapTime"] - l1["LapTime"]).total_seconds()
        self.lbl_tel_summary.setText(
            f"{d1}: {format_laptime(l1['LapTime'])} ({t1['Speed'].max():.0f} km/h)   |   "
            f"{d2}: {format_laptime(l2['LapTime'])} ({t2['Speed'].max():.0f} km/h)   |   "
            f"Δ: {diff_s:+.3f}s"
        )
        self.tel_chart.update_comparison(
            t1,
            t2,
            d1,
            d2,
            get_driver_color_safe(d1, self.session),
            get_driver_color_safe(d2, self.session),
            circuit_info=self.circuit_info,
        )

    def _refresh_track_map(self) -> None:
        if self.session is None or self.session_key is None or not is_telemetry_loaded(*self.session_key):
            return
        mode = self.cmb_map_mode.currentData()
        d1 = self.cmb_map_d1.currentData()
        d2 = self.cmb_map_d2.currentData()
        if not d1:
            return
        l1 = self.session.laps.pick_drivers(d1).pick_fastest()
        t1 = get_lap_telemetry(l1) if l1 is not None else None
        if t1 is None:
            return

        if mode == "dominance" and d2:
            l2 = self.session.laps.pick_drivers(d2).pick_fastest()
            t2 = get_lap_telemetry(l2) if l2 is not None else None
            if t2 is not None:
                self.track_chart.plot_dominance(
                    t1,
                    t2,
                    d1,
                    d2,
                    get_driver_color_safe(d1, self.session),
                    get_driver_color_safe(d2, self.session),
                    circuit_info=self.circuit_info,
                    n_minisectors=self.sld_ms.value(),
                )
        else:
            self.track_chart.plot_single_metric(t1, d1, metric=str(mode), circuit_info=self.circuit_info)

    def _populate_rc_table(self) -> None:
        rcm = self.session.race_control_messages
        self.rcm_df = rcm.copy() if rcm is not None else pd.DataFrame()
        self._filter_rc_messages()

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
        self.tbl_rc.setHorizontalHeaderLabels(cols)
        self.tbl_rc.setRowCount(len(df))
        for r_idx, (_, row) in enumerate(df.iterrows()):
            for c_idx, col in enumerate(cols):
                val = row[col]
                self.tbl_rc.setItem(r_idx, c_idx, QTableWidgetItem("" if pd.isna(val) else str(val)))
        self.tbl_rc.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_rc.horizontalHeader().setStretchLastSection(True)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
