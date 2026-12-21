"""High-FPS native desktop plotting widgets built with PySide6 + PyQtGraph."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.backend import (
    compute_telemetry_delta,
    get_compound_color_safe,
    get_driver_color_safe,
    rotate_xy,
)

pg.setConfigOptions(antialias=True, background="#11161F", foreground="#D6DEE8")

GRID_ALPHA = 0.18
F1_RED = "#E10600"


def _distinct_colors(c1: str, c2: str) -> tuple[str, str]:
    if c1.lower() == c2.lower():
        return c1, "#F59E0B" if c1.lower() != "#f59e0b" else "#38BDF8"
    return c1, c2


def _style_plot(plot: pg.PlotItem, title: str = "", y_label: str = "", x_label: str = "") -> None:
    if title:
        plot.setTitle(title, color="#E6EDF3", size="11pt")
    if y_label:
        plot.setLabel("left", y_label, color="#94A3B8")
    if x_label:
        plot.setLabel("bottom", x_label, color="#94A3B8")
    plot.showGrid(x=True, y=True, alpha=GRID_ALPHA)
    for axis_name in ("left", "bottom"):
        ax = plot.getAxis(axis_name)
        ax.setPen(pg.mkPen("#2D3748"))
        ax.setTextPen(pg.mkPen("#94A3B8"))


class PositionChartWidget(QWidget):
    """Lap-by-lap race position chart."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pw = pg.PlotWidget()
        layout.addWidget(self.pw)
        _style_plot(self.pw.getPlotItem(), "Evolución de posiciones vuelta a vuelta", "Posición", "Vuelta")

    def update_data(self, session: Any, max_drivers: int = 10) -> None:
        self.pw.clear()
        plot = self.pw.getPlotItem()
        _style_plot(plot, "Evolución de posiciones (Top 10)", "Posición", "Vuelta")
        plot.invertY(True)

        laps = session.laps
        if laps is None or laps.empty or "Position" not in laps.columns:
            return

        legend = plot.addLegend(offset=(10, 10))
        legend.setBrush(pg.mkBrush(17, 22, 31, 200))

        drivers: list[str] = []
        if session.results is not None and not session.results.empty:
            drivers = session.results["Abbreviation"].dropna().tolist()[:max_drivers]
        if not drivers:
            drivers = laps["Driver"].dropna().unique().tolist()[:max_drivers]

        used: dict[str, int] = {}
        for drv in drivers:
            dlaps = laps.pick_drivers(drv).dropna(subset=["LapNumber", "Position"]).sort_values("LapNumber")
            if dlaps.empty:
                continue
            color = get_driver_color_safe(drv, session)
            cnt = used.get(color.lower(), 0)
            used[color.lower()] = cnt + 1
            style = Qt.PenStyle.DashLine if cnt % 2 == 1 else Qt.PenStyle.SolidLine
            pen = pg.mkPen(color=color, width=2.2, style=style)
            plot.plot(
                dlaps["LapNumber"].to_numpy(dtype=float),
                dlaps["Position"].to_numpy(dtype=float),
                pen=pen,
                name=drv,
            )


class TelemetryComparisonWidget(QWidget):
    """4 synchronized 60 FPS telemetry plots (Delta, Speed, Throttle/Brake, Gear)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        layout.addWidget(self.glw)

        self.p_delta = self.glw.addPlot(row=0, col=0)
        self.p_speed = self.glw.addPlot(row=1, col=0)
        self.p_pedals = self.glw.addPlot(row=2, col=0)
        self.p_gear = self.glw.addPlot(row=3, col=0)

        # Link X axes so zooming/panning one zooms all 4 simultaneously
        self.p_speed.setXLink(self.p_delta)
        self.p_pedals.setXLink(self.p_delta)
        self.p_gear.setXLink(self.p_delta)

        self.glw.ci.layout.setRowStretchFactor(0, 2)
        self.glw.ci.layout.setRowStretchFactor(1, 4)
        self.glw.ci.layout.setRowStretchFactor(2, 2)
        self.glw.ci.layout.setRowStretchFactor(3, 2)

        _style_plot(self.p_delta, "Delta de tiempo (s)", "Δ (s)")
        _style_plot(self.p_speed, "Velocidad (km/h)", "km/h")
        _style_plot(self.p_pedals, "Acelerador (%) y Freno (punteado)", "%")
        _style_plot(self.p_gear, "Marcha (Gear)", "Gear", "Distancia (m)")

    def clear_all(self) -> None:
        for p in (self.p_delta, self.p_speed, self.p_pedals, self.p_gear):
            p.clear()

    def update_comparison(
        self,
        tel1: pd.DataFrame,
        tel2: pd.DataFrame,
        d1: str,
        d2: str,
        c1: str,
        c2: str,
        circuit_info: Any | None = None,
    ) -> None:
        self.clear_all()
        c1, c2 = _distinct_colors(c1, c2)
        dist_grid, delta_sec = compute_telemetry_delta(tel1, tel2)

        # 1. Delta
        self.p_delta.setTitle(
            f"Delta (s) — Arriba de 0: {d1} más rápido | Abajo de 0: {d2} más rápido",
            color="#E6EDF3",
            size="10pt",
        )
        self.p_delta.addLine(y=0, pen=pg.mkPen("#64748B", style=Qt.PenStyle.DotLine, width=1))
        self.p_delta.plot(
            dist_grid,
            delta_sec,
            pen=pg.mkPen("#F8FAFC", width=2),
            fillLevel=0.0,
            brush=pg.mkBrush(225, 6, 0, 45),
        )

        # 2. Speed
        legend = self.p_speed.addLegend(offset=(10, 10))
        legend.setBrush(pg.mkBrush(17, 22, 31, 210))
        self.p_speed.plot(
            tel1["Distance"].to_numpy(dtype=float),
            tel1["Speed"].to_numpy(dtype=float),
            pen=pg.mkPen(c1, width=2.2),
            name=d1,
        )
        self.p_speed.plot(
            tel2["Distance"].to_numpy(dtype=float),
            tel2["Speed"].to_numpy(dtype=float),
            pen=pg.mkPen(c2, width=2.2),
            name=d2,
        )

        # Corner markers on Speed plot
        if circuit_info is not None and hasattr(circuit_info, "corners") and not circuit_info.corners.empty:
            max_spd = max(float(tel1["Speed"].max()), float(tel2["Speed"].max()))
            for _, corner in circuit_info.corners.iterrows():
                cdist = float(corner["Distance"])
                clabel = f"T{int(corner['Number'])}{corner.get('Letter', '')}"
                self.p_speed.addLine(
                    x=cdist, pen=pg.mkPen(148, 163, 184, 55, style=Qt.PenStyle.DotLine)
                )
                txt = pg.TextItem(clabel, color="#94A3B8", anchor=(0.5, 1.0))
                txt.setFont(QFont("Inter", 8))
                txt.setPos(cdist, max_spd + 10)
                self.p_speed.addItem(txt)

        # 3. Throttle & Brake
        for tel, col in ((tel1, c1), (tel2, c2)):
            dist = tel["Distance"].to_numpy(dtype=float)
            if "Throttle" in tel.columns:
                self.p_pedals.plot(dist, tel["Throttle"].to_numpy(dtype=float), pen=pg.mkPen(col, width=1.8))
            if "Brake" in tel.columns:
                brake = tel["Brake"].astype(float).to_numpy() * 100.0
                self.p_pedals.plot(
                    dist,
                    brake,
                    pen=pg.mkPen(col, width=1.2, style=Qt.PenStyle.DotLine),
                )
        self.p_pedals.setYRange(-5, 108)

        # 4. Gear
        for tel, col in ((tel1, c1), (tel2, c2)):
            if "nGear" in tel.columns:
                self.p_gear.plot(
                    tel["Distance"].to_numpy(dtype=float),
                    tel["nGear"].to_numpy(dtype=float),
                    pen=pg.mkPen(col, width=1.8),
                )
        self.p_gear.setYRange(0.5, 8.5)


class TrackMapWidget(QWidget):
    """Native rotated F1 track map: mini-sector dominance (2 drivers) or metric heat (1 driver)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pw = pg.PlotWidget()
        layout.addWidget(self.pw)
        plot = self.pw.getPlotItem()
        plot.setAspectLocked(True)
        plot.hideAxis("left")
        plot.hideAxis("bottom")

    def _draw_corners(self, circuit_info: Any | None, rotation: float) -> None:
        if circuit_info is None or not hasattr(circuit_info, "corners") or circuit_info.corners.empty:
            return
        corners = circuit_info.corners
        cx, cy = rotate_xy(
            corners["X"].to_numpy(dtype=float),
            corners["Y"].to_numpy(dtype=float),
            rotation,
        )
        plot = self.pw.getPlotItem()
        for x, y, num, let in zip(cx, cy, corners["Number"], corners["Letter"]):
            txt = pg.TextItem(f"{int(num)}{str(let)}", color="#CBD5E1", anchor=(0.5, 0.5))
            txt.setFont(QFont("Inter", 8, QFont.Weight.Bold))
            txt.setPos(float(x), float(y))
            plot.addItem(txt)

    def plot_dominance(
        self,
        tel1: pd.DataFrame,
        tel2: pd.DataFrame,
        d1: str,
        d2: str,
        c1: str,
        c2: str,
        circuit_info: Any | None = None,
        n_minisectors: int = 25,
    ) -> None:
        self.pw.clear()
        plot = self.pw.getPlotItem()
        if "X" not in tel1.columns or "Y" not in tel1.columns:
            plot.setTitle("Sin coordenadas X/Y disponibles", color="#94A3B8")
            return

        c1, c2 = _distinct_colors(c1, c2)
        rotation = float(getattr(circuit_info, "rotation", 0.0) or 0.0)

        t1, t2 = tel1.copy(), tel2.copy()
        max_dist = min(float(t1["Distance"].max()), float(t2["Distance"].max()))
        edges = np.linspace(0.0, max_dist, n_minisectors + 1)
        t1["MS"] = pd.cut(t1["Distance"], bins=edges, labels=False, include_lowest=True)
        t2["MS"] = pd.cut(t2["Distance"], bins=edges, labels=False, include_lowest=True)

        avg1 = t1.groupby("MS")["Speed"].mean()
        avg2 = t2.groupby("MS")["Speed"].mean()
        rx, ry = rotate_xy(t1["X"].to_numpy(dtype=float), t1["Y"].to_numpy(dtype=float), rotation)
        t1["RX"], t1["RY"] = rx, ry

        # Base dark track outline
        plot.plot(rx, ry, pen=pg.mkPen("#243044", width=11))

        legend = plot.addLegend(offset=(12, 12))
        legend.setBrush(pg.mkBrush(17, 22, 31, 210))
        shown_d1 = shown_d2 = False
        w1 = w2 = 0

        for ms in range(n_minisectors):
            seg = t1[t1["MS"] == ms]
            if seg.empty:
                continue
            if float(avg1.get(ms, 0.0)) >= float(avg2.get(ms, 0.0)):
                col, name = c1, (d1 if not shown_d1 else None)
                shown_d1 = True
                w1 += 1
            else:
                col, name = c2, (d2 if not shown_d2 else None)
                shown_d2 = True
                w2 += 1
            plot.plot(
                seg["RX"].to_numpy(dtype=float),
                seg["RY"].to_numpy(dtype=float),
                pen=pg.mkPen(col, width=5.5),
                name=name,
            )

        self._draw_corners(circuit_info, rotation)
        plot.setTitle(
            f"Dominancia en pista ({n_minisectors} mini-sectores) — {d1}: {w1} | {d2}: {w2}",
            color="#E6EDF3",
            size="11pt",
        )

    def plot_single_metric(
        self,
        tel: pd.DataFrame,
        driver: str,
        metric: str = "Speed",
        circuit_info: Any | None = None,
    ) -> None:
        self.pw.clear()
        plot = self.pw.getPlotItem()
        if "X" not in tel.columns or "Y" not in tel.columns:
            plot.setTitle("Sin coordenadas X/Y disponibles", color="#94A3B8")
            return

        rotation = float(getattr(circuit_info, "rotation", 0.0) or 0.0)
        rx, ry = rotate_xy(tel["X"].to_numpy(dtype=float), tel["Y"].to_numpy(dtype=float), rotation)
        vals = tel[metric].to_numpy(dtype=float) if metric in tel.columns else tel["Speed"].to_numpy(dtype=float)
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        norm = (vals - vmin) / max(vmax - vmin, 1e-6)

        cmap = pg.colormap.get("plasma")
        brushes = [pg.mkBrush(cmap.map(float(v), mode="qcolor")) for v in norm]

        plot.plot(rx, ry, pen=pg.mkPen("#243044", width=11))
        scatter = pg.ScatterPlotItem(x=rx, y=ry, size=6, brush=brushes, pen=None)
        plot.addItem(scatter)
        self._draw_corners(circuit_info, rotation)

        labels = {"Speed": "Velocidad (km/h)", "nGear": "Marcha (Gear)", "Throttle": "Acelerador (%)"}
        plot.setTitle(
            f"Mapa de telemetría — {driver} ({labels.get(metric, metric)}: {vmin:.0f} → {vmax:.0f})",
            color="#E6EDF3",
            size="11pt",
        )


class TyreStrategyWidget(QWidget):
    """Horizontal Pirelli tyre stint chart per driver."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pw = pg.PlotWidget()
        layout.addWidget(self.pw)
        _style_plot(self.pw.getPlotItem(), "Estrategia de neumáticos (stints)", "", "Vueltas")

    def update_data(self, session: Any) -> None:
        self.pw.clear()
        plot = self.pw.getPlotItem()
        _style_plot(plot, "Estrategia de neumáticos Pirelli por piloto", "", "Vueltas")

        laps = session.laps
        if laps is None or laps.empty or "Stint" not in laps.columns:
            return

        stints = (
            laps[["Driver", "Stint", "Compound", "LapNumber"]]
            .dropna(subset=["Driver", "Stint"])
            .groupby(["Driver", "Stint", "Compound"], as_index=False)
            .agg(StintLength=("LapNumber", "count"))
        )
        if stints.empty:
            return

        ordered: list[str] = []
        if session.results is not None and not session.results.empty:
            ordered = [
                d for d in session.results["Abbreviation"].dropna().tolist() if d in stints["Driver"].values
            ]
        for d in stints["Driver"].unique():
            if d not in ordered:
                ordered.append(d)

        plot.invertY(True)
        y_ticks = [(i, drv) for i, drv in enumerate(ordered)]
        plot.getAxis("left").setTicks([y_ticks])

        for y_idx, drv in enumerate(ordered):
            x_cursor = 0.0
            drv_stints = stints[stints["Driver"] == drv].sort_values("Stint")
            for _, row in drv_stints.iterrows():
                length = float(row["StintLength"])
                comp = str(row["Compound"]).upper()
                col = get_compound_color_safe(comp, session)

                bar = pg.BarGraphItem(
                    x0=x_cursor,
                    width=max(length - 0.2, 0.4),
                    y=y_idx,
                    height=0.68,
                    brush=pg.mkBrush(col),
                    pen=pg.mkPen("#11161F", width=1),
                )
                plot.addItem(bar)

                if length >= 3:
                    txt_col = "#111111" if comp in {"MEDIUM", "HARD"} else "#FFFFFF"
                    lbl = pg.TextItem(f"{comp[0]} {int(length)}", color=txt_col, anchor=(0.5, 0.5))
                    lbl.setFont(QFont("Inter", 8, QFont.Weight.Bold))
                    lbl.setPos(x_cursor + length / 2.0, y_idx)
                    plot.addItem(lbl)
                x_cursor += length


class WeatherChartWidget(QWidget):
    """Track vs Air temperature and Humidity/Wind over session time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        layout.addWidget(self.glw)

        self.p_temp = self.glw.addPlot(row=0, col=0)
        self.p_env = self.glw.addPlot(row=1, col=0)
        self.p_env.setXLink(self.p_temp)
        _style_plot(self.p_temp, "Temperatura de pista y ambiente (°C)", "°C")
        _style_plot(self.p_env, "Humedad (%) y Viento (m/s)", "% / m/s", "Minutos de sesión")

    def update_data(self, session: Any) -> None:
        self.p_temp.clear()
        self.p_env.clear()
        weather = session.weather_data
        if weather is None or weather.empty:
            return

        mins = (weather["Time"].dt.total_seconds() / 60.0).to_numpy(dtype=float)

        leg1 = self.p_temp.addLegend(offset=(10, 10))
        leg1.setBrush(pg.mkBrush(17, 22, 31, 200))
        self.p_temp.plot(mins, weather["TrackTemp"].to_numpy(dtype=float), pen=pg.mkPen(F1_RED, width=2.2), name="Pista °C")
        self.p_temp.plot(mins, weather["AirTemp"].to_numpy(dtype=float), pen=pg.mkPen("#38BDF8", width=2.0), name="Ambiente °C")

        if "Rainfall" in weather.columns and weather["Rainfall"].any():
            rain_mask = weather["Rainfall"].to_numpy(dtype=bool)
            self.p_temp.plot(
                mins[rain_mask],
                weather["TrackTemp"].to_numpy(dtype=float)[rain_mask],
                pen=None,
                symbol="d",
                symbolSize=7,
                symbolBrush="#60A5FA",
                name="Lluvia",
            )

        leg2 = self.p_env.addLegend(offset=(10, 10))
        leg2.setBrush(pg.mkBrush(17, 22, 31, 200))
        self.p_env.plot(mins, weather["Humidity"].to_numpy(dtype=float), pen=pg.mkPen("#34D399", width=2.0), name="Humedad %")
        self.p_env.plot(mins, weather["WindSpeed"].to_numpy(dtype=float), pen=pg.mkPen("#FBBF24", width=2.0), name="Viento m/s")
