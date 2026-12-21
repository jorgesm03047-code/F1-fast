"""Procedural 3D OpenGL geometry generators for Formula 1 cars and circuits."""

from __future__ import annotations

import numpy as np


def _box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (verts [8, 3], faces [12, 3]) for an axis-aligned 3D box."""
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # bottom
            [4, 6, 5], [4, 7, 6],  # top
            [0, 4, 5], [0, 5, 1],  # right (-y)
            [2, 6, 7], [2, 7, 3],  # left (+y)
            [1, 5, 6], [1, 6, 2],  # front (+x)
            [0, 3, 7], [0, 7, 4],  # rear (-x)
        ],
        dtype=np.int32,
    )
    return verts, faces


def build_f1_car_template(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a stylized, recognizable 3D Formula 1 car pointing along +X.

    Returns:
        verts: [V, 3] float32 local vertices
        faces: [F, 3] int32 triangle indices
        part_kind: [F] int8 (0=team livery, 1=carbon/wings, 2=tyres, 3=helmet)
    """
    parts: list[tuple[np.ndarray, np.ndarray, int]] = []

    def add_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, kind: int) -> None:
        v, f = _box_mesh(x0 * scale, x1 * scale, y0 * scale, y1 * scale, z0 * scale, z1 * scale)
        parts.append((v, f, kind))

    # Floor & diffuser (carbon)
    add_box(-2.0, 1.4, -0.82, 0.82, 0.08, 0.22, 1)

    # Main monocoque chassis & tapered nosecone (livery)
    add_box(-1.8, 1.1, -0.34, 0.34, 0.22, 0.68, 0)
    add_box(1.1, 2.55, -0.18, 0.18, 0.20, 0.46, 0)  # nosecone

    # Sculpted sidepods (livery)
    add_box(-1.25, 0.55, -0.78, -0.32, 0.22, 0.62, 0)
    add_box(-1.25, 0.55, 0.32, 0.78, 0.22, 0.62, 0)

    # Engine cover / airbox & shark fin (livery)
    add_box(-1.65, -0.15, -0.16, 0.16, 0.68, 1.05, 0)
    add_box(-2.05, -0.95, -0.04, 0.04, 0.68, 1.02, 0)

    # Front wing + endplates (carbon + livery accent)
    add_box(2.25, 2.72, -1.05, 1.05, 0.12, 0.24, 1)
    add_box(2.15, 2.75, -1.08, -0.98, 0.12, 0.44, 0)
    add_box(2.15, 2.75, 0.98, 1.08, 0.12, 0.44, 0)

    # Rear wing + endplates (livery mainplane, carbon endplates)
    add_box(-2.45, -1.95, -0.82, 0.82, 0.86, 1.02, 0)
    add_box(-2.50, -1.90, -0.86, -0.78, 0.40, 1.12, 1)
    add_box(-2.50, -1.90, 0.78, 0.86, 0.40, 1.12, 1)

    # Cockpit Halo (carbon) & Driver Helmet (white/gold)
    add_box(-0.15, 0.65, -0.26, 0.26, 0.68, 0.80, 1)
    add_box(-0.12, 0.24, -0.16, 0.16, 0.68, 0.96, 3)

    # 4 Pirelli Tyres (wider at rear!)
    add_box(1.18, 1.98, -1.05, -0.68, 0.0, 0.74, 2)  # front right
    add_box(1.18, 1.98, 0.68, 1.05, 0.0, 0.74, 2)    # front left
    add_box(-1.95, -1.05, -1.10, -0.66, 0.0, 0.82, 2)  # rear right
    add_box(-1.95, -1.05, 0.66, 1.10, 0.0, 0.82, 2)    # rear left

    all_verts = []
    all_faces = []
    all_kinds = []
    v_offset = 0
    for v, f, kind in parts:
        all_verts.append(v)
        all_faces.append(f + v_offset)
        all_kinds.append(np.full(len(f), kind, dtype=np.int8))
        v_offset += len(v)

    return (
        np.vstack(all_verts).astype(np.float32),
        np.vstack(all_faces).astype(np.int32),
        np.concatenate(all_kinds),
    )


def compute_track_frame(track_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tangents [M, 3], normals_xy [M, 3], curvature [M]) along closed centerline."""
    pts = track_xyz.astype(np.float32)
    n = len(pts)
    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[-2]
    tangents[-1] = tangents[0]

    t_len = np.linalg.norm(tangents[:, :2], axis=1, keepdims=True)
    t_unit = tangents.copy()
    t_unit[:, :2] /= np.maximum(t_len, 1e-6)

    normals = np.zeros_like(pts)
    normals[:, 0] = -t_unit[:, 1]
    normals[:, 1] = t_unit[:, 0]

    # Signed curvature magnitude from angle change between consecutive tangents
    headings = np.arctan2(t_unit[:, 1], t_unit[:, 0])
    dtheta = np.abs(np.diff(np.unwrap(headings), append=headings[0]))
    # Smooth curvature slightly
    kernel = np.ones(5, dtype=np.float32) / 5.0
    curvature = np.convolve(np.pad(dtheta, 2, mode="wrap"), kernel, mode="valid")
    return t_unit, normals, curvature


def build_ribbon(
    pts: np.ndarray, normals: np.ndarray, inner_offset: float, outer_offset: float, z_offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 3D ribbon strip between inner_offset and outer_offset along normals."""
    n = len(pts)
    a = pts + normals * inner_offset
    b = pts + normals * outer_offset
    if z_offset != 0.0:
        a = a.copy()
        b = b.copy()
        a[:, 2] += z_offset
        b[:, 2] += z_offset

    verts = np.empty((n * 2, 3), dtype=np.float32)
    verts[0::2] = a
    verts[1::2] = b

    i = np.arange(n - 1, dtype=np.int32)
    f1 = np.column_stack([2 * i, 2 * i + 1, 2 * (i + 1)])
    f2 = np.column_stack([2 * i + 1, 2 * (i + 1) + 1, 2 * (i + 1)])
    faces = np.empty(((n - 1) * 2, 3), dtype=np.int32)
    faces[0::2] = f1
    faces[1::2] = f2
    return verts, faces


def build_kerbs_mesh(
    pts: np.ndarray, normals: np.ndarray, curvature: np.ndarray, half_width: float = 3.0, kerb_width: float = 0.75
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build alternating red & white 3D kerbs on high-curvature corners (both edges)."""
    thresh = float(np.percentile(curvature, 68)) if len(curvature) > 10 else 0.02
    mask = curvature >= max(thresh, 0.015)

    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    colors_list: list[np.ndarray] = []
    v_off = 0

    red = np.array([0.88, 0.04, 0.04, 1.0], dtype=np.float32)
    white = np.array([0.94, 0.96, 0.98, 1.0], dtype=np.float32)

    for side in (-1.0, 1.0):
        inner = side * half_width
        outer = side * (half_width + kerb_width)
        for i in range(len(pts) - 1):
            if not mask[i]:
                continue
            p0_in = pts[i] + normals[i] * inner + np.array([0, 0, 0.14], dtype=np.float32)
            p0_out = pts[i] + normals[i] * outer + np.array([0, 0, 0.14], dtype=np.float32)
            p1_in = pts[i + 1] + normals[i + 1] * inner + np.array([0, 0, 0.14], dtype=np.float32)
            p1_out = pts[i + 1] + normals[i + 1] * outer + np.array([0, 0, 0.14], dtype=np.float32)

            verts_list.append(np.array([p0_in, p0_out, p1_in, p1_out], dtype=np.float32))
            faces_list.append(np.array([[v_off, v_off + 1, v_off + 2], [v_off + 1, v_off + 3, v_off + 2]], dtype=np.int32))
            col = red if (i // 2) % 2 == 0 else white
            colors_list.append(np.vstack([col, col]))
            v_off += 4

    if not verts_list:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 4), dtype=np.float32),
        )
    return np.vstack(verts_list), np.vstack(faces_list), np.vstack(colors_list)


def build_start_gantry_mesh(
    origin: np.ndarray, tangent: np.ndarray, normal: np.ndarray, half_width: float = 3.6, height: float = 5.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 3D Start/Finish gantry arch spanning across the track at origin."""
    yaw = float(np.arctan2(tangent[1], tangent[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    parts = [
        # Left & right pillars (dark steel)
        (_box_mesh(-0.35, 0.35, half_width, half_width + 0.65, 0.0, height), [0.18, 0.21, 0.28, 1.0]),
        (_box_mesh(-0.35, 0.35, -half_width - 0.65, -half_width, 0.0, height), [0.18, 0.21, 0.28, 1.0]),
        # Overhead gantry beam (carbon)
        (_box_mesh(-0.45, 0.45, -half_width - 0.7, half_width + 0.7, height - 0.9, height + 0.35), [0.10, 0.12, 0.17, 1.0]),
        # F1 Scarlet light bar across top
        (_box_mesh(-0.52, 0.52, -half_width * 0.75, half_width * 0.75, height - 0.45, height - 0.1), [0.92, 0.04, 0.04, 1.0]),
    ]

    verts_list, faces_list, colors_list = [], [], []
    v_off = 0
    for (v, f), col in parts:
        vw = (v @ rot.T) + origin
        verts_list.append(vw)
        faces_list.append(f + v_off)
        colors_list.append(np.tile(np.array(col, dtype=np.float32), (len(f), 1)))
        v_off += len(v)

    return np.vstack(verts_list), np.vstack(faces_list), np.vstack(colors_list)


def speed_to_rgba(speeds: np.ndarray) -> np.ndarray:
    """Map speed values (km/h) to vivid motorsport RGBA colors (blue -> cyan -> amber -> scarlet)."""
    smin = float(np.nanmin(speeds)) if len(speeds) else 60.0
    smax = float(np.nanmax(speeds)) if len(speeds) else 320.0
    t = np.clip((speeds - smin) / max(smax - smin, 1.0), 0.0, 1.0)

    r = np.interp(t, [0.0, 0.35, 0.7, 1.0], [0.12, 0.15, 0.98, 0.96])
    g = np.interp(t, [0.0, 0.35, 0.7, 1.0], [0.42, 0.82, 0.72, 0.12])
    b = np.interp(t, [0.0, 0.35, 0.7, 1.0], [0.95, 0.92, 0.14, 0.12])
    a = np.full_like(r, 0.95)
    return np.column_stack([r, g, b, a]).astype(np.float32)
