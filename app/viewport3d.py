"""GPU-accelerated OpenGL 3D F1 Circuit & Articulated 3D F1 Cars Viewport."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtGui import QColor, QFont, QVector3D
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.models3d import (
    build_f1_car_template,
    build_kerbs_mesh,
    build_ribbon,
    build_start_gantry_mesh,
    build_track_barriers_mesh,
    compute_track_frame,
    speed_to_rgba,
)
from app.replay_engine import ReplayData


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    c = QColor(hex_color)
    if not c.isValid():
        c = QColor("#38BDF8")
    return (c.redF(), c.greenF(), c.blueF(), alpha)


class Circuit3DViewport(QWidget):
    """Real-time OpenGL 3D circuit (asphalt, kerbs, gantry, racing line, turn numbers)
    with 20 articulated 3D F1 car meshes, floating driver tags, and 4 camera modes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(QColor("#0D1219"))
        self.view.setCameraPosition(distance=245, elevation=46, azimuth=-55)
        layout.addWidget(self.view)

        self._replay: ReplayData | None = None
        self._camera_mode: str = "orbit"  # "orbit", "top", "follow", "chase", "onboard"
        self._snap_camera: bool = True
        self._focused_idx: int = 0
        self._show_labels: bool = True
        self._show_racing_line: bool = True

        # Reusable 3D F1 car template (proportional to wide 3D track so cars race side-by-side cleanly)
        self._car_verts, self._car_faces, self._car_kinds = build_f1_car_template(scale=0.95)
        self._n_verts_car = len(self._car_verts)
        self._n_faces_car = len(self._car_faces)

        # Dynamic GPU items
        self._cars_mesh: gl.GLMeshItem | None = None
        self._batched_faces: np.ndarray = np.zeros((0, 3), dtype=np.int32)
        self._batched_colors: np.ndarray = np.zeros((0, 4), dtype=np.float32)
        self._car_labels: list[gl.GLTextItem] = []
        self._racing_line_item: gl.GLLinePlotItem | None = None
        self._trail_item: gl.GLLinePlotItem | None = None
        self._trail_buf: list[np.ndarray] = []
        self._car_colors_rgba: np.ndarray = np.zeros((0, 4), dtype=np.float32)

        self._add_base_grid()

    def _add_base_grid(self) -> None:
        grid = gl.GLGridItem()
        grid.setSize(320, 320)
        grid.setSpacing(20, 20)
        grid.setColor((45, 58, 78, 95))
        grid.translate(0, 0, -1.6)
        self.view.addItem(grid)

    def set_camera_mode(self, mode: str) -> None:
        self._camera_mode = mode
        self._snap_camera = True
        if mode == "top":
            self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=265, elevation=89, azimuth=-90)
        elif mode == "orbit":
            self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=245, elevation=46, azimuth=-55)
        elif mode == "follow":
            self.view.setCameraPosition(distance=52, elevation=32)
        elif mode == "chase":
            self.view.setCameraPosition(distance=30, elevation=18)
        elif mode == "onboard":
            self.view.setCameraPosition(distance=10.5, elevation=4.5)
        self.view.update()

    def set_focused_driver(self, driver_idx: int) -> None:
        if driver_idx != self._focused_idx:
            self._focused_idx = driver_idx
            self._snap_camera = True
            self._trail_buf.clear()

    def set_show_labels(self, visible: bool) -> None:
        self._show_labels = visible
        for lbl in self._car_labels:
            lbl.setVisible(visible)

    def set_show_racing_line(self, visible: bool) -> None:
        self._show_racing_line = visible
        if self._racing_line_item is not None:
            self._racing_line_item.setVisible(visible)

    def load_replay(self, replay: ReplayData) -> None:
        """Build detailed 3D circuit geometry + batched 3D F1 car fleet + floating labels."""
        # Safely detach dynamic pointers before clearing OpenGL scene (prevents SIGSEGV on race switch)
        self._cars_mesh = None
        self._racing_line_item = None
        self._trail_item = None
        self._car_labels.clear()
        self._trail_buf.clear()
        self._replay = None
        self.view.clear()
        self._add_base_grid()
        self._replay = replay

        track = replay.track_xyz
        if len(track) >= 4:
            tangents, normals, curvature = compute_track_frame(track)

            # 1. Outer grass / run-off apron skirt so circuit shape pops unmistakably
            sk_v, sk_f = build_ribbon(track, normals, -10.5, 10.5, z_offset=-0.12)
            skirt = gl.GLMeshItem(
                vertexes=sk_v,
                faces=sk_f,
                color=(0.11, 0.22, 0.16, 0.96),
                smooth=False,
                drawEdges=False,
            )
            self.view.addItem(skirt)

            # 2. Raised 3D wide high-contrast motorsport asphalt surface (fits 3-4 cars side-by-side)
            asp_v, asp_f = build_ribbon(track, normals, -5.4, 5.4, z_offset=0.06)
            asphalt = gl.GLMeshItem(
                vertexes=asp_v,
                faces=asp_f,
                color=(0.24, 0.27, 0.33, 1.0),
                smooth=False,
                drawEdges=False,
            )
            self.view.addItem(asphalt)

            # 3. Crisp bright white track limits lines on both sides
            left_edge = track + normals * 5.4 + np.array([0, 0, 0.18], dtype=np.float32)
            right_edge = track - normals * 5.4 + np.array([0, 0, 0.18], dtype=np.float32)
            self.view.addItem(gl.GLLinePlotItem(pos=left_edge, color=(0.95, 0.97, 1.0, 0.92), width=2.0, antialias=True))
            self.view.addItem(gl.GLLinePlotItem(pos=right_edge, color=(0.95, 0.97, 1.0, 0.92), width=2.0, antialias=True))

            # 4. Alternating Red & White 3D Kerbs (pianos) on high-curvature corners
            kv, kf, kc = build_kerbs_mesh(track, normals, curvature, half_width=5.4, kerb_width=1.2)
            if len(kf) > 0:
                kerbs = gl.GLMeshItem(
                    vertexes=kv,
                    faces=kf,
                    faceColors=kc,
                    smooth=False,
                    drawEdges=False,
                )
                self.view.addItem(kerbs)

            # 5. Speed-colored 3D Racing Line along the track
            spd_rgba = speed_to_rgba(replay.track_speed)
            self._racing_line_item = gl.GLLinePlotItem(
                pos=track + np.array([0, 0, 0.24], dtype=np.float32),
                color=spd_rgba,
                width=2.8,
                antialias=True,
            )
            self._racing_line_item.setVisible(self._show_racing_line)
            self.view.addItem(self._racing_line_item)

            # 6. 3D Start/Finish Gantry + 3 Sector Overhead Arches (DHL yellow / F1 red) + Barriers
            gantry_specs = [
                (0, [0.92, 0.04, 0.04, 1.0]),
                (len(track) // 4, [0.98, 0.80, 0.08, 1.0]),
                (len(track) // 2, [0.98, 0.80, 0.08, 1.0]),
                ((3 * len(track)) // 4, [0.08, 0.72, 0.45, 1.0]),
            ]
            for g_idx, g_col in gantry_specs:
                gv, gf, gc = build_start_gantry_mesh(
                    track[g_idx], tangents[g_idx], normals[g_idx], half_width=6.2, height=6.8, accent_rgba=g_col
                )
                self.view.addItem(gl.GLMeshItem(vertexes=gv, faces=gf, faceColors=gc, smooth=False, drawEdges=False))

            bv, bf, bc = build_track_barriers_mesh(track, normals, offset=9.6, height=1.4)
            if len(bf) > 0:
                self.view.addItem(gl.GLMeshItem(vertexes=bv, faces=bf, faceColors=bc, smooth=False, drawEdges=False))

            sf_line = gl.GLLinePlotItem(
                pos=np.array([left_edge[0] + [0, 0, 0.15], right_edge[0] + [0, 0, 0.15]], dtype=np.float32),
                color=(0.95, 0.05, 0.05, 1.0),
                width=5.0,
                antialias=True,
            )
            self.view.addItem(sf_line)

            # 7. Subtle elevation support pillars for dramatic 3D height perception
            step = max(len(track) // 26, 1)
            pillar_pts = []
            for p in track[::step]:
                if p[2] > 0.7:
                    pillar_pts.append([p[0], p[1], -1.5])
                    pillar_pts.append([p[0], p[1], p[2]])
            if pillar_pts:
                self.view.addItem(
                    gl.GLLinePlotItem(
                        pos=np.array(pillar_pts, dtype=np.float32),
                        mode="lines",
                        color=(0.30, 0.36, 0.48, 0.35),
                        width=1.0,
                    )
                )

        # 8. Floating 3D Turn Numbers (T1, T2, ...)
        turn_font = QFont("Menlo", 9, QFont.Weight.Bold)
        for cx, cy, cz, label in replay.corners_3d:
            t_item = gl.GLTextItem(pos=np.array([cx, cy, cz + 1.5]), text=label, color=(148, 163, 184, 210), font=turn_font)
            self.view.addItem(t_item)

        # 9. Pre-allocate ONE batched 3D Mesh for all 20 F1 cars (ultra-fast GPU draw!)
        n_drv = len(replay.drivers)
        self._car_colors_rgba = np.array(
            [_hex_to_rgba(replay.driver_colors.get(d, "#38BDF8"), 1.0) for d in replay.drivers],
            dtype=np.float32,
        )

        faces_list = []
        colors_list = []
        carbon_col = np.array([0.08, 0.09, 0.12, 1.0], dtype=np.float32)
        tyre_col = np.array([0.05, 0.05, 0.06, 1.0], dtype=np.float32)
        helmet_col = np.array([0.96, 0.96, 0.98, 1.0], dtype=np.float32)
        tcam_col = np.array([0.98, 0.85, 0.10, 1.0], dtype=np.float32)

        for i in range(n_drv):
            faces_list.append(self._car_faces + i * self._n_verts_car)
            livery = self._car_colors_rgba[i]
            fc = np.empty((self._n_faces_car, 4), dtype=np.float32)
            fc[self._car_kinds == 0] = livery
            fc[self._car_kinds == 1] = carbon_col
            fc[self._car_kinds == 2] = tyre_col
            fc[self._car_kinds == 3] = helmet_col
            fc[self._car_kinds == 4] = tcam_col
            colors_list.append(fc)

        self._batched_faces = np.vstack(faces_list) if faces_list else np.zeros((0, 3), dtype=np.int32)
        self._batched_colors = np.vstack(colors_list) if colors_list else np.zeros((0, 4), dtype=np.float32)

        init_verts = np.zeros((n_drv * self._n_verts_car, 3), dtype=np.float32)
        self._cars_mesh = gl.GLMeshItem(
            vertexes=init_verts,
            faces=self._batched_faces,
            faceColors=self._batched_colors,
            smooth=False,
            drawEdges=False,
            shader="shaded",
        )
        self.view.addItem(self._cars_mesh)

        # 10. Floating 3D Driver Name Tags above each F1 car
        drv_font = QFont("Menlo", 9, QFont.Weight.Bold)
        for i, drv in enumerate(replay.drivers):
            qc = QColor(replay.driver_colors.get(drv, "#FFFFFF"))
            lbl = gl.GLTextItem(pos=np.array([0.0, 0.0, -50.0]), text=drv, color=qc, font=drv_font)
            lbl.setVisible(self._show_labels)
            self.view.addItem(lbl)
            self._car_labels.append(lbl)

        # 11. Focused car glowing speed trail
        self._trail_item = gl.GLLinePlotItem(
            pos=np.zeros((2, 3), dtype=np.float32),
            color=(0.92, 0.04, 0.04, 0.90),
            width=3.2,
            antialias=True,
        )
        self.view.addItem(self._trail_item)

        self.set_camera_mode(self._camera_mode)

    def update_cars(self, frame: np.ndarray, active: np.ndarray) -> None:
        """Transform all 20 3D F1 car meshes by (X, Y, Z, yaw) in a single vectorized step."""
        if self._cars_mesh is None or self._replay is None:
            return

        n_drv = len(self._replay.drivers)
        if n_drv == 0:
            return

        xs = frame[:, 0]
        ys = frame[:, 1]
        zs = frame[:, 2] + 0.16
        yaws = frame[:, 8]

        cos_y = np.cos(yaws)
        sin_y = np.sin(yaws)

        # Vectorized rotation & translation of template [V, 3] for all N drivers -> [N, V, 3]
        vx = self._car_verts[:, 0][None, :]  # [1, V]
        vy = self._car_verts[:, 1][None, :]  # [1, V]
        vz = self._car_verts[:, 2][None, :]  # [1, V]

        wx = vx * cos_y[:, None] - vy * sin_y[:, None] + xs[:, None]
        wy = vx * sin_y[:, None] + vy * cos_y[:, None] + ys[:, None]
        wz = vz + zs[:, None]

        # Park inactive/retired cars out of sight below the grid
        # In ONBOARD mode, also hide focused car's own mesh so it doesn't clip the T-Cam Halo overlay
        inactive = ~active
        if self._camera_mode == "onboard" and 0 <= self._focused_idx < n_drv:
            inactive = inactive.copy()
            inactive[self._focused_idx] = True
        if np.any(inactive):
            wz[inactive, :] = -200.0

        world_verts = np.stack([wx, wy, wz], axis=-1).reshape(-1, 3).astype(np.float32)
        self._cars_mesh.setMeshData(
            vertexes=world_verts,
            faces=self._batched_faces,
            faceColors=self._batched_colors,
        )

        # Update floating 3D driver labels
        if self._show_labels:
            for i, lbl in enumerate(self._car_labels):
                if active[i]:
                    lbl.setData(pos=np.array([float(xs[i]), float(ys[i]), float(zs[i]) + 2.4]))
                    if not lbl.visible():
                        lbl.setVisible(True)
                elif lbl.visible():
                    lbl.setVisible(False)

        # Focused car trail & FOLLOW / CHASE camera
        idx = int(np.clip(self._focused_idx, 0, n_drv - 1))
        if active[idx]:
            fpos = np.array([float(xs[idx]), float(ys[idx]), float(zs[idx]) + 0.6], dtype=np.float32)
            self._trail_buf.append(fpos)
            if len(self._trail_buf) > 50:
                self._trail_buf.pop(0)
            if self._trail_item is not None and len(self._trail_buf) >= 2:
                c_line = tuple(float(v) for v in self._car_colors_rgba[idx, :3]) + (0.9,)
                self._trail_item.setData(pos=np.array(self._trail_buf, dtype=np.float32), color=c_line)

            if self._camera_mode == "follow":
                self.view.opts["center"] = QVector3D(float(xs[idx]), float(ys[idx]), float(zs[idx]) + 1.0)
                self.view.update()
            elif self._camera_mode == "chase":
                # Smooth behind-the-rear-wing chase cam following the car's live yaw!
                self.view.opts["center"] = QVector3D(float(xs[idx]), float(ys[idx]), float(zs[idx]) + 1.4)
                target_az = float(np.rad2deg(yaws[idx])) + 180.0
                if self._snap_camera:
                    self.view.opts["azimuth"] = target_az
                    self._snap_camera = False
                else:
                    cur_az = float(self.view.opts.get("azimuth", target_az))
                    diff = ((target_az - cur_az + 180.0) % 360.0) - 180.0
                    self.view.opts["azimuth"] = cur_az + diff * 0.14
                self.view.opts["elevation"] = 18.0
                self.view.opts["distance"] = 30.0
                self.view.update()
            elif self._camera_mode == "onboard":
                # Authentic F1 TV T-Cam POV: look straight ahead down the 3D track
                # right over the painted Halo, steering Pirelli tyres & nosecone!
                look_ahead = 12.0
                fx = float(xs[idx]) + float(np.cos(yaws[idx])) * look_ahead
                fy = float(ys[idx]) + float(np.sin(yaws[idx])) * look_ahead
                fz = float(zs[idx]) + 1.15
                self.view.opts["center"] = QVector3D(fx, fy, fz)
                target_az = float(np.rad2deg(yaws[idx])) + 180.0
                if self._snap_camera:
                    self.view.opts["azimuth"] = target_az
                    self._snap_camera = False
                else:
                    cur_az = float(self.view.opts.get("azimuth", target_az))
                    diff = ((target_az - cur_az + 180.0) % 360.0) - 180.0
                    self.view.opts["azimuth"] = cur_az + diff * 0.55
                self.view.opts["elevation"] = 4.5
                self.view.opts["distance"] = 10.5
                self.view.update()
