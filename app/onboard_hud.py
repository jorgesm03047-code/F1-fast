"""Authentic F1 TV Broadcast T-Cam Cockpit, Halo & Telemetry Overlay (60 FPS QPainter)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from app.backend import get_compound_color_safe


class OnboardTVOverlay(QWidget):
    """Transparent foreground painted over the 3D OpenGL viewport in ONBOARD mode.

    Draws:
      - Authentic F1 TV T-Cam perspective: left/right steering Pirelli front tyres
        (with compound-colored sidewall rings), aero mirrors, team-livery nosecone,
        driver helmet, steering wheel with live RPM LEDs, and curved carbon Halo arch.
      - Official F1 TV bottom-left Driver/Sector timing box.
      - Sleek F1 TV Halo Telemetry Arc (Speed, Gear, RPM, Throttle, Brake, DRS).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.driver: str = "VER"
        self.full_name: str = "VERSTAPPEN"
        self.team: str = "RED BULL RACING"
        self.pu: str = "HONDA RBPT"
        self.team_color: QColor = QColor("#3671C6")
        self.compound: str = "SOFT"
        self.position: int = 1
        self.lap: int = 1
        self.total_laps: int = 57
        self.lap_clock: str = "00:00.0"
        self.speed: int = 0
        self.gear: int = 1
        self.rpm: float = 8000.0
        self.throttle: float = 0.0
        self.brake: float = 0.0
        self.drs: bool = False
        self.steer_deg: float = 0.0  # -18..+18 deg visual wheel steer

    def update_state(
        self,
        *,
        driver: str,
        team: str,
        pu: str,
        team_hex: str,
        compound: str,
        position: int,
        lap: int,
        total_laps: int,
        lap_clock: str,
        speed: int,
        gear: int,
        rpm: float,
        throttle: float,
        brake: float,
        drs: bool,
        steer_deg: float,
    ) -> None:
        self.driver = driver
        self.team = team.upper()
        self.pu = pu
        c = QColor(team_hex)
        self.team_color = c if c.isValid() else QColor("#3671C6")
        self.compound = compound.upper()
        self.position = position
        self.lap = lap
        self.total_laps = total_laps
        self.lap_clock = lap_clock
        self.speed = speed
        self.gear = gear
        self.rpm = rpm
        self.throttle = throttle
        self.brake = brake
        self.drs = drs
        self.steer_deg = max(-18.0, min(18.0, steer_deg))
        self.update()

    def paintEvent(self, _event) -> None:
        w = float(self.width())
        h = float(self.height())
        if w < 200 or h < 200:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        self._draw_cockpit_and_halo(p, w, h)
        self._draw_f1tv_driver_box(p, w, h)
        self._draw_f1tv_telemetry_arc(p, w, h)
        p.end()

    # ------------------------------------------------------------------
    # 1. T-Cam Cockpit, Steering Pirelli Tyres, Mirrors, Helmet & Halo
    # ------------------------------------------------------------------
    def _draw_cockpit_and_halo(self, p: QPainter, w: float, h: float) -> None:
        cx = w * 0.50
        comp_col = QColor(get_compound_color_safe(self.compound))
        livery_dark = self.team_color.darker(260)
        livery_mid = self.team_color.darker(145)

        # --- Left & Right Front Pirelli Tyres (steer smoothly with car yaw rate!) ---
        tyre_y = h * 0.70
        tyre_w = w * 0.105
        tyre_h = h * 0.255
        for side in (-1.0, 1.0):
            tx = cx + side * w * 0.275
            p.save()
            p.translate(tx, tyre_y)
            p.rotate(self.steer_deg * 0.85)

            # Tyre rubber body with 3D cylindrical shading
            tg = QLinearGradient(-tyre_w * 0.5, 0, tyre_w * 0.5, 0)
            tg.setColorAt(0.0, QColor(14, 15, 18))
            tg.setColorAt(0.35, QColor(42, 45, 52))
            tg.setColorAt(0.70, QColor(24, 26, 30))
            tg.setColorAt(1.0, QColor(10, 11, 13))
            p.setPen(QPen(QColor(60, 64, 74, 150), 1.5))
            p.setBrush(QBrush(tg))
            p.drawRoundedRect(
                QRectF(-tyre_w * 0.5, -tyre_h * 0.5, tyre_w, tyre_h),
                tyre_w * 0.26,
                tyre_w * 0.26,
            )

            # Pirelli compound colored sidewall ring (on inner/outer rim)
            ring_x = -tyre_w * 0.34 if side > 0 else tyre_w * 0.22
            p.setPen(QPen(comp_col, 3.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawLine(QPointF(ring_x, -tyre_h * 0.36), QPointF(ring_x, tyre_h * 0.36))

            # Carbon wheel wake deflector (aero brow over tyre)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(18, 20, 25))
            brow_x = -tyre_w * 0.56 if side > 0 else tyre_w * 0.42
            p.drawRoundedRect(QRectF(brow_x, -tyre_h * 0.48, tyre_w * 0.15, tyre_h * 0.44), 3, 3)
            p.restore()

        # --- Front Suspension Arms connecting tyres to nose ---
        p.setPen(QPen(QColor(22, 24, 30), max(4.0, h * 0.008)))
        p.drawLine(QPointF(cx - w * 0.23, h * 0.72), QPointF(cx - w * 0.09, h * 0.69))
        p.drawLine(QPointF(cx + w * 0.23, h * 0.72), QPointF(cx + w * 0.09, h * 0.69))

        # --- Sculpted Nosecone & Chassis Deck (team livery gradient) ---
        nose = QPainterPath()
        nose.moveTo(cx - w * 0.14, h * 0.63)
        nose.lineTo(cx + w * 0.14, h * 0.63)
        nose.lineTo(cx + w * 0.29, h * 1.02)
        nose.lineTo(cx - w * 0.29, h * 1.02)
        nose.closeSubpath()

        ng = QLinearGradient(cx, h * 0.62, cx, h * 1.0)
        ng.setColorAt(0.0, livery_mid)
        ng.setColorAt(0.35, livery_dark)
        ng.setColorAt(1.0, QColor(9, 11, 16))
        p.setPen(QPen(self.team_color, 1.5))
        p.setBrush(QBrush(ng))
        p.drawPath(nose)

        # Team color racing stripe down nose center
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self.team_color.red(), self.team_color.green(), self.team_color.blue(), 190))
        stripe = QPainterPath()
        stripe.moveTo(cx - w * 0.025, h * 0.635)
        stripe.lineTo(cx + w * 0.025, h * 0.635)
        stripe.lineTo(cx + w * 0.055, h * 0.80)
        stripe.lineTo(cx - w * 0.055, h * 0.80)
        stripe.closeSubpath()
        p.drawPath(stripe)

        # --- Left & Right Aero Side Mirrors ---
        for side in (-1.0, 1.0):
            mx = cx + side * w * 0.255
            my = h * 0.785
            p.setPen(QPen(QColor(55, 62, 76), 1.2))
            p.setBrush(livery_dark)
            p.drawRoundedRect(QRectF(mx - w * 0.036, my - h * 0.022, w * 0.072, h * 0.042), 5, 5)

        # --- Cockpit Cavity & Steering Wheel with Live RPM Shift LEDs ---
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(6, 7, 10, 245))
        p.drawEllipse(QPointF(cx, h * 0.88), w * 0.13, h * 0.15)

        # Steering wheel silhouette + live RPM LEDs
        sw_w = w * 0.115
        sw_h = h * 0.068
        sw_y = h * 0.805
        p.save()
        p.translate(cx, sw_y)
        p.rotate(self.steer_deg * 1.4)
        p.setPen(QPen(QColor(60, 68, 84), 1.4))
        p.setBrush(QColor(16, 18, 24))
        p.drawRoundedRect(QRectF(-sw_w * 0.5, -sw_h * 0.5, sw_w, sw_h), 7, 7)

        # Mini steering wheel telemetry display
        p.setBrush(QColor(8, 12, 18))
        p.drawRect(QRectF(-sw_w * 0.28, -sw_h * 0.25, sw_w * 0.56, sw_h * 0.54))
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Menlo", max(7, int(h * 0.014)), QFont.Weight.Bold))
        p.drawText(
            QRectF(-sw_w * 0.28, -sw_h * 0.25, sw_w * 0.56, sw_h * 0.54),
            Qt.AlignmentFlag.AlignCenter,
            f"G{self.gear}",
        )

        # 9 Shift LEDs across top of steering wheel
        lit = int(max(0, min(9, (self.rpm - 7200.0) / 520.0)))
        for i in range(9):
            lx = -sw_w * 0.36 + i * (sw_w * 0.09)
            ly = -sw_h * 0.38
            if i < lit:
                c_led = QColor("#22C55E") if i < 3 else (QColor("#E10600") if i < 6 else QColor("#A855F7"))
            else:
                c_led = QColor("#262D3D")
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c_led)
            p.drawEllipse(QPointF(lx, ly), 2.5, 2.5)
        p.restore()

        # --- Driver Helmet (peeking bottom-center like real T-Cam!) ---
        hlm_r = w * 0.068
        hg = QRadialGradient(cx + hlm_r * 0.2, h * 0.94, hlm_r * 1.1)
        hg.setColorAt(0.0, QColor("#FFFFFF"))
        hg.setColorAt(0.55, self.team_color.lighter(115))
        hg.setColorAt(1.0, livery_dark)
        p.setPen(QPen(QColor(255, 255, 255, 90), 1.5))
        p.setBrush(QBrush(hg))
        p.drawEllipse(QPointF(cx + w * 0.035, h * 0.98), hlm_r * 1.05, hlm_r * 0.88)

        # --- Iconic Curved Carbon Halo Arch (exact T-Cam framing from F1 TV!) ---
        halo_path = QPainterPath()
        halo_path.moveTo(cx - w * 0.26, h * 1.02)
        halo_path.cubicTo(
            cx - w * 0.21, h * 0.62,
            cx - w * 0.09, h * 0.57,
            cx, h * 0.57,
        )
        halo_path.cubicTo(
            cx + w * 0.09, h * 0.57,
            cx + w * 0.21, h * 0.62,
            cx + w * 0.26, h * 1.02,
        )

        # Halo shadow / outer carbon rim
        halo_thick = max(24.0, w * 0.030)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(8, 9, 12, 245), halo_thick + 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(halo_path)

        # Halo glossy dark carbon sheen
        hg_pen = QLinearGradient(cx, h * 0.55, cx, h * 0.95)
        hg_pen.setColorAt(0.0, QColor(42, 46, 56))
        hg_pen.setColorAt(0.25, QColor(18, 20, 26))
        hg_pen.setColorAt(1.0, QColor(10, 11, 15))
        p.setPen(QPen(QBrush(hg_pen), halo_thick, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(halo_path)

        # Subtle top specular highlight along the Halo crown
        p.setPen(QPen(QColor(255, 255, 255, 45), 2.0))
        p.drawPath(halo_path)

        # Center Halo vertical titanium pillar down to chassis
        p.setPen(QPen(QColor(16, 18, 24), max(12.0, w * 0.014)))
        p.drawLine(QPointF(cx, h * 0.585), QPointF(cx, h * 0.725))

        # Subtle team brand accent on Halo crown
        p.setPen(QColor("#E2E8F0"))
        p.setFont(QFont("Helvetica Neue", max(8, int(w * 0.0085)), QFont.Weight.Bold))
        p.drawText(
            QRectF(cx - 110, h * 0.556, 220, 24),
            Qt.AlignmentFlag.AlignCenter,
            f"{self.driver}  //  {self.pu}",
        )

    # ------------------------------------------------------------------
    # 2. Official F1 TV Bottom-Left Driver & Sector Box
    # ------------------------------------------------------------------
    def _draw_f1tv_driver_box(self, p: QPainter, w: float, h: float) -> None:
        bw, bh = 258.0, 88.0
        bx, by = 22.0, h - bh - 20.0

        # Translucent dark F1 TV card
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(10, 12, 17, 222))
        p.drawRoundedRect(QRectF(bx, by, bw, bh), 4, 4)

        # Top header bar
        p.setBrush(QColor(22, 26, 35, 235))
        p.drawRoundedRect(QRectF(bx, by, bw, 30), 4, 4)

        # Position number
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Helvetica Neue", 13, QFont.Weight.Bold))
        p.drawText(QRectF(bx + 8, by + 2, 28, 26), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignCenter, str(self.position))

        # Team color bar
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.team_color)
        p.drawRect(QRectF(bx + 38, by + 6, 4, 18))

        # Driver code & Team
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Helvetica Neue", 13, QFont.Weight.ExtraBold))
        p.drawText(QRectF(bx + 48, by + 2, 165, 26), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{self.driver}  {self.team[:12]}")

        # Tyre compound badge (S / M / H / I / W)
        comp_col = QColor(get_compound_color_safe(self.compound))
        p.setPen(comp_col)
        p.setFont(QFont("Menlo", 13, QFont.Weight.Bold))
        p.drawText(QRectF(bx + bw - 30, by + 2, 24, 26), Qt.AlignmentFlag.AlignCenter, self.compound[0] if self.compound else "—")

        # Middle row: Lap clock + Lap count
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Menlo", 17, QFont.Weight.Bold))
        p.drawText(QRectF(bx + 12, by + 34, 130, 28), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.lap_clock)

        p.setPen(QColor("#94A3B8"))
        p.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
        p.drawText(
            QRectF(bx + 145, by + 36, 102, 24),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            f"LAP {self.lap}/{self.total_laps or '—'}",
        )

        # Bottom row: S1 | S2 | S3 sector bars
        sec_w = (bw - 24 - 8) / 3.0
        sy = by + bh - 12
        for i, label in enumerate(("S1", "S2", "S3")):
            sx = bx + 12 + i * (sec_w + 4)
            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Menlo", 8, QFont.Weight.Bold))
            p.drawText(QRectF(sx, sy - 12, sec_w, 11), Qt.AlignmentFlag.AlignCenter, label)
            p.setPen(Qt.PenStyle.NoPen)
            bar_col = QColor("#A855F7") if i == 0 else (QColor("#22C55E") if i == 1 else QColor("#334155"))
            p.setBrush(bar_col)
            p.drawRect(QRectF(sx, sy, sec_w, 4))

    # ------------------------------------------------------------------
    # 3. F1 TV Bottom-Right Live Telemetry Dial (Speed, Gear, Throttle/Brake, DRS)
    # ------------------------------------------------------------------
    def _draw_f1tv_telemetry_arc(self, p: QPainter, w: float, h: float) -> None:
        bw, bh = 264.0, 96.0
        bx, by = w - bw - 22.0, h - bh - 20.0

        p.setPen(QPen(QColor(38, 44, 60, 210), 1.0))
        p.setBrush(QColor(10, 12, 17, 222))
        p.drawRoundedRect(QRectF(bx, by, bw, bh), 6, 6)

        # Speed & KM/H
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Menlo", 26, QFont.Weight.Bold))
        p.drawText(QRectF(bx + 12, by + 8, 92, 38), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{self.speed:03d}")
        p.setPen(QColor("#64748B"))
        p.setFont(QFont("Menlo", 9, QFont.Weight.Bold))
        p.drawText(QRectF(bx + 14, by + 44, 60, 14), Qt.AlignmentFlag.AlignLeft, "KM/H")

        # Gear box
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E10600"))
        p.drawRoundedRect(QRectF(bx + 106, by + 12, 42, 42), 5, 5)
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Menlo", 22, QFont.Weight.ExtraBold))
        p.drawText(QRectF(bx + 106, by + 12, 42, 42), Qt.AlignmentFlag.AlignCenter, str(self.gear) if self.gear > 0 else "N")

        # RPM & DRS badge
        p.setPen(QColor("#CBD5E1"))
        p.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
        p.drawText(QRectF(bx + 158, by + 13, 96, 18), Qt.AlignmentFlag.AlignRight, f"{int(round(self.rpm)):,} RPM")

        drs_rect = QRectF(bx + 178, by + 35, 74, 19)
        p.setPen(QPen(QColor("#22C55E" if self.drs else "#334155"), 1.0))
        p.setBrush(QColor("#14532D" if self.drs else "#181C26"))
        p.drawRoundedRect(drs_rect, 3, 3)
        p.setPen(QColor("#4ADE80" if self.drs else "#64748B"))
        p.setFont(QFont("Menlo", 9, QFont.Weight.Bold))
        p.drawText(drs_rect, Qt.AlignmentFlag.AlignCenter, "DRS ON" if self.drs else "DRS OFF")

        # Throttle (emerald) & Brake (scarlet) dual telemetry bars
        bar_y = by + 68
        bar_w = (bw - 32) / 2.0
        # Throttle background + fill
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1B2130"))
        p.drawRoundedRect(QRectF(bx + 12, bar_y, bar_w, 8), 3, 3)
        p.setBrush(QColor("#22C55E"))
        p.drawRoundedRect(QRectF(bx + 12, bar_y, bar_w * (max(0.0, min(100.0, self.throttle)) / 100.0), 8), 3, 3)

        # Brake background + fill
        p.setBrush(QColor("#1B2130"))
        p.drawRoundedRect(QRectF(bx + 20 + bar_w, bar_y, bar_w, 8), 3, 3)
        p.setBrush(QColor("#E10600"))
        p.drawRoundedRect(QRectF(bx + 20 + bar_w, bar_y, bar_w * (max(0.0, min(100.0, self.brake)) / 100.0), 8), 3, 3)

        p.setPen(QColor("#64748B"))
        p.setFont(QFont("Menlo", 8, QFont.Weight.Bold))
        p.drawText(QRectF(bx + 12, bar_y + 10, bar_w, 12), Qt.AlignmentFlag.AlignLeft, "THROTTLE")
        p.drawText(QRectF(bx + 20 + bar_w, bar_y + 10, bar_w, 12), Qt.AlignmentFlag.AlignRight, "BRAKE")
