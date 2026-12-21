"""GPU-accelerated OpenGL 3D F1 Circuit & Live Cars Viewport (PySide6 + PyQtGraph OpenGL)."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtGui import QColor, QVector3D
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.replay_engine import ReplayData


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    c = QColor(hex_color)
    if not c.isValid():
        c = QColor("#38BDF8")
    return (c.redF(), c.greenF(), c.blueF(), alpha)


def _build_track_ribbon_mesh(track_xyz: np.ndarray, half_width: float = 2.4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 3D ribbon mesh (vertices, faces, left_edge, right_edge) from centerline [M, 3]."""
    pts = track_xyz.astype(np.float32)
    n = len(pts)
    if n < 3:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), pts, pts

    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[-2]
    tangents[-1] = tangents[0]

    # Perpendicular in XY plane
    normals = np.zeros_like(pts)
    normals[:, 0] = -tangents[:, 1]
    normals[:, 1] = tangents[:, 0]
    lengths = np.linalg.norm(normals[:, :2], axis=1, keepdims=True)
    lengths = np.maximum(lengths, 1e-6)
    normals[:, :2] /= lengths

    left_edge = pts + normals * half_width
    right_edge = pts - normals * half_width

    verts = np.empty((n * 2, 3), dtype=np.float32)
    verts[0::2] = left_edge
    verts[1::2] = right_edge

    faces = []
    for i in range(n - 1):
        v0, v1, v2, v3 = 2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1
        faces.append([v0, v1, v2])
        faces.append([v1, v3, v2])

    return verts, np.array(faces, dtype=np.int32), left_edge, right_edge


class Circuit3DViewport(QWidget):
    """Real-time OpenGL 3D F1 track + 20 moving cars + 3 camera modes (ORBIT / TOP / FOLLOW)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(QColor("#08090C"))
        self.view.setCameraPosition(distance=210, elevation=42, azimuth=-60)
        layout.addWidget(self.view)

        self._replay: ReplayData | None = None
        self._camera_mode: str = "orbit"  # "orbit", "top", "follow"
        self._focused_idx: int = 0
        self._car_colors_rgba: np.ndarray = np.zeros((0, 4), dtype=np.float32)

        self._car_scatter: gl.GLScatterPlotItem | None = None
        self._focus_ring: gl.GLScatterPlotItem | None = None
        self._trail_item: gl.GLLinePlotItem | None = None
        self._trail_buf: list[np.ndarray] = []

        self._add_base_grid()

    def _add_base_grid(self) -> None:
        grid = gl.GLGridItem()
        grid.setSize(280, 280)
        grid.setSpacing(20, 20)
        grid.setColor((34, 38, 51, 90))
        grid.translate(0, 0, -1.2)
        self.view.addItem(grid)

    def set_camera_mode(self, mode: str) -> None:
        self._camera_mode = mode
        if mode == "top":
            self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=235, elevation=89, azimuth=-90)
        elif mode == "orbit":
            self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=205, elevation=38, azimuth=-55)
        elif mode == "follow":
            self.view.setCameraPosition(distance=58, elevation=26)

    def set_focused_driver(self, driver_idx: int) -> None:
        if driver_idx != self._focused_idx:
            self._focused_idx = driver_idx
            self._trail_buf.clear()

    def load_replay(self, replay: ReplayData) -> None:
        """Build 3D circuit asphalt mesh, track borders, start/finish line, and car markers."""
        self.view.clear()
        self._add_base_grid()
        self._replay = replay
        self._trail_buf.clear()

        track = replay.track_xyz
        if len(track) >= 3:
            verts, faces, left_e, right_e = _build_track_ribbon_mesh(track, half_width=2.5)

            # Dark asphalt 3D ribbon
            asphalt = gl.GLMeshItem(
                vertexes=verts,
                faces=faces,
                color=(0.11, 0.13, 0.18, 0.96),
                smooth=True,
                drawEdges=False,
            )
            self.view.addItem(asphalt)

            # Crisp glowing track borders
            border_l = gl.GLLinePlotItem(pos=left_e + np.array([0, 0, 0.15], dtype=np.float32), color=(0.35, 0.42, 0.56, 0.75), width=1.6, antialias=True)
            border_r = gl.GLLinePlotItem(pos=right_e + np.array([0, 0, 0.15], dtype=np.float32), color=(0.35, 0.42, 0.56, 0.75), width=1.6, antialias=True)
            center = gl.GLLinePlotItem(pos=track + np.array([0, 0, 0.12], dtype=np.float32), color=(0.22, 0.26, 0.36, 0.45), width=1.0, antialias=True)
            self.view.addItem(border_l)
            self.view.addItem(border_r)
            self.view.addItem(center)

            # Elevation pillars every ~18 points to accentuate 3D height
            step = max(len(track) // 28, 1)
            pillar_pts = []
            for p in track[::step]:
                if p[2] > 0.6:
                    pillar_pts.append([p[0], p[1], -1.0])
                    pillar_pts.append([p[0], p[1], p[2]])
            if pillar_pts:
                pillars = gl.GLLinePlotItem(
                    pos=np.array(pillar_pts, dtype=np.float32),
                    mode="lines",
                    color=(0.25, 0.30, 0.42, 0.35),
                    width=1.0,
                )
                self.view.addItem(pillars)

            # Start/Finish scarlet line across the track
            sf_line = gl.GLLinePlotItem(
                pos=np.array([left_e[0] + [0, 0, 0.35], right_e[0] + [0, 0, 0.35]], dtype=np.float32),
                color=(0.88, 0.02, 0.0, 1.0),
                width=4.5,
                antialias=True,
            )
            self.view.addItem(sf_line)

        # Car colors array
        self._car_colors_rgba = np.array(
            [_hex_to_rgba(replay.driver_colors.get(d, "#38BDF8"), 1.0) for d in replay.drivers],
            dtype=np.float32,
        )

        # 20 Car 3D markers
        init_pos = np.zeros((len(replay.drivers), 3), dtype=np.float32)
        self._car_scatter = gl.GLScatterPlotItem(
            pos=init_pos,
            color=self._car_colors_rgba,
            size=14.0,
            pxMode=True,
        )
        self._car_scatter.setGLOptions("translucent")
        self.view.addItem(self._car_scatter)

        # Focused car highlight halo
        self._focus_ring = gl.GLScatterPlotItem(
            pos=np.zeros((1, 3), dtype=np.float32),
            color=np.array([[1.0, 1.0, 1.0, 0.95]], dtype=np.float32),
            size=24.0,
            pxMode=True,
        )
        self._focus_ring.setGLOptions("additive")
        self.view.addItem(self._focus_ring)

        # Focused car speed trail
        self._trail_item = gl.GLLinePlotItem(
            pos=np.zeros((2, 3), dtype=np.float32),
            color=(0.88, 0.02, 0.0, 0.85),
            width=3.0,
            antialias=True,
        )
        self.view.addItem(self._trail_item)

        self.set_camera_mode(self._camera_mode)

    def update_cars(self, frame: np.ndarray, active: np.ndarray) -> None:
        """Update all 20 car 3D positions in <0.2ms."""
        if self._car_scatter is None or self._replay is None:
            return

        pos = frame[:, :3].copy()
        pos[:, 2] += 1.0  # Lift cars slightly above asphalt

        # Hide inactive/retired cars below the floor
        sizes = np.where(active, 14.0, 0.0).astype(np.float32)
        self._car_scatter.setData(pos=pos, color=self._car_colors_rgba, size=sizes)

        # Focused car highlight + trail + follow camera
        idx = int(np.clip(self._focused_idx, 0, len(pos) - 1))
        if active[idx]:
            fp = pos[idx : idx + 1]
            if self._focus_ring is not None:
                c = self._car_colors_rgba[idx].copy()
                c[3] = 0.55
                self._focus_ring.setData(pos=fp, color=c.reshape(1, 4), size=26.0)

            self._trail_buf.append(pos[idx].copy())
            if len(self._trail_buf) > 45:
                self._trail_buf.pop(0)
            if self._trail_item is not None and len(self._trail_buf) >= 2:
                c_line = tuple(float(v) for v in self._car_colors_rgba[idx, :3]) + (0.85,)
                self._trail_item.setData(pos=np.array(self._trail_buf, dtype=np.float32), color=c_line)

            if self._camera_mode == "follow":
                target = QVector3D(float(pos[idx, 0]), float(pos[idx, 1]), float(pos[idx, 2]))
                self.view.opts["center"] = target
                self.view.update()
