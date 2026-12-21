"""High-detail procedural 3D OpenGL geometry for Formula 1 cars and circuits."""

from __future__ import annotations

import numpy as np


def _box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [2, 6, 7], [2, 7, 3],
            [1, 5, 6], [1, 6, 2],
            [0, 3, 7], [0, 7, 4],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _loft_sections(
    sections: list[tuple[float, float, float, float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Loft a smooth aerodynamic body from cross-section tuples (x, half_w_bot, half_w_top, z_bot, z_top)."""
    rings = []
    for x, wb, wt, zb, zt in sections:
        # 6-point hexagonal aerodynamic profile per station
        zm = zb + (zt - zb) * 0.45
        wm = max(wb, wt) * 1.06
        rings.append(
            [
                [x, -wb, zb],
                [x, -wm, zm],
                [x, -wt, zt],
                [x, wt, zt],
                [x, wm, zm],
                [x, wb, zb],
            ]
        )
    verts = np.array(rings, dtype=np.float32).reshape(-1, 3)
    k = 6
    faces = []
    for s in range(len(sections) - 1):
        b0 = s * k
        b1 = (s + 1) * k
        for i in range(k):
            ni = (i + 1) % k
            faces.append([b0 + i, b0 + ni, b1 + ni])
            faces.append([b0 + i, b1 + ni, b1 + i])
    # Cap front and rear ends
    for i in range(1, k - 1):
        faces.append([0, i + 1, i])
    last = (len(sections) - 1) * k
    for i in range(1, k - 1):
        faces.append([last, last + i, last + i + 1])
    return verts, np.array(faces, dtype=np.int32)


def _wheel_cylinder(
    cx: float, cy: float, cz: float, radius: float, width: float, segments: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 3D cylindrical wheel aligned along the Y axis."""
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False, dtype=np.float32)
    dx = np.cos(angles) * radius
    dz = np.sin(angles) * radius
    y0 = cy - width * 0.5
    y1 = cy + width * 0.5

    ring0 = np.column_stack([cx + dx, np.full(segments, y0, dtype=np.float32), cz + dz])
    ring1 = np.column_stack([cx + dx, np.full(segments, y1, dtype=np.float32), cz + dz])
    c0 = np.array([[cx, y0, cz]], dtype=np.float32)
    c1 = np.array([[cx, y1, cz]], dtype=np.float32)
    verts = np.vstack([ring0, ring1, c0, c1])

    ic0 = 2 * segments
    ic1 = 2 * segments + 1
    faces = []
    for i in range(segments):
        ni = (i + 1) % segments
        # Tread
        faces.append([i, ni, segments + ni])
        faces.append([i, segments + ni, segments + i])
        # Sidewalls
        faces.append([ic0, ni, i])
        faces.append([ic1, segments + i, segments + ni])
    return verts, np.array(faces, dtype=np.int32)


def _swept_wing(
    x_root: float, x_tip: float, chord: float, half_span: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build a swept aerodynamic wing (left + right half)."""
    verts = np.array(
        [
            [x_tip, -half_span, z0], [x_tip + chord, -half_span, z0],
            [x_root, 0.0, z0], [x_root + chord, 0.0, z0],
            [x_tip, half_span, z0], [x_tip + chord, half_span, z0],
            [x_tip, -half_span, z1], [x_tip + chord, -half_span, z1],
            [x_root, 0.0, z1], [x_root + chord, 0.0, z1],
            [x_tip, half_span, z1], [x_tip + chord, half_span, z1],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            # Left wing top/bottom/front/back
            [6, 7, 9], [6, 9, 8],
            [0, 3, 1], [0, 2, 3],
            [1, 3, 9], [1, 9, 7],
            [0, 6, 8], [0, 8, 2],
            # Right wing top/bottom/front/back
            [8, 9, 11], [8, 11, 10],
            [2, 5, 3], [2, 4, 5],
            [3, 5, 11], [3, 11, 9],
            [2, 8, 10], [2, 10, 4],
        ],
        dtype=np.int32,
    )
    return verts, faces


def build_f1_car_template(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sculpted, aerodynamic 3D Formula 1 car pointing along +X.

    Returns:
        verts: [V, 3] float32 local vertices
        faces: [F, 3] int32 triangle indices
        part_kind: [F] int8 (0=team livery, 1=carbon/wings/halo, 2=tyres, 3=helmet, 4=accent/tcam)
    """
    parts: list[tuple[np.ndarray, np.ndarray, int]] = []

    def add_mesh(v: np.ndarray, f: np.ndarray, kind: int) -> None:
        parts.append((v * scale, f, kind))

    def add_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, kind: int) -> None:
        v, f = _box_mesh(x0, x1, y0, y1, z0, z1)
        add_mesh(v, f, kind)

    # 1. Sculpted lofted monocoque + tapered nosecone + coke-bottle rear (team livery)
    chassis_sections = [
        (-2.25, 0.24, 0.14, 0.22, 0.56),  # rear gearbox taper
        (-1.45, 0.42, 0.24, 0.20, 0.88),  # engine cover
        (-0.55, 0.44, 0.26, 0.20, 0.96),  # airbox / roll hoop
        (0.15,  0.40, 0.32, 0.20, 0.68),  # cockpit sides
        (1.05,  0.30, 0.24, 0.20, 0.60),  # front bulkhead
        (1.95,  0.18, 0.14, 0.18, 0.44),  # mid nose
        (2.85,  0.09, 0.06, 0.14, 0.26),  # sharp nose tip
    ]
    add_mesh(*_loft_sections(chassis_sections), 0)

    # 2. Sculpted left & right undercut sidepods (team livery)
    for side in (-1.0, 1.0):
        sp_sections = [
            (-1.65, 0.14, 0.10, 0.20, 0.46),
            (-0.85, 0.26, 0.22, 0.20, 0.62),
            (0.05,  0.30, 0.25, 0.22, 0.64),
            (0.65,  0.22, 0.18, 0.26, 0.58),
        ]
        sv, sf = _loft_sections(sp_sections)
        sv[:, 1] += side * 0.58
        add_mesh(sv, sf, 0)

    # 3. Carbon floor, plank & Venturi rear diffuser
    add_box(-2.15, 1.25, -0.92, 0.92, 0.08, 0.18, 1)
    add_box(-2.45, -1.85, -0.58, 0.58, 0.10, 0.34, 1)

    # 4. Shark fin + T-Cam camera pod on top of roll hoop
    add_box(-1.95, -0.55, -0.03, 0.03, 0.72, 1.06, 0)
    add_box(-0.52, -0.30, -0.22, 0.22, 1.02, 1.12, 4)  # bright T-Cam bar

    # 5. Swept multi-element Front Wing + curved endplates
    add_mesh(*_swept_wing(2.45, 2.22, 0.46, 1.08, 0.11, 0.21), 1)
    add_box(2.18, 2.68, -1.12, -1.04, 0.11, 0.46, 0)
    add_box(2.18, 2.68, 1.04, 1.12, 0.11, 0.46, 0)

    # 6. Rear Wing (mainplane + DRS flap + twin endplates + swan-neck pylon)
    add_box(-2.55, -2.02, -0.82, 0.82, 0.86, 0.96, 0)
    add_box(-2.62, -2.28, -0.80, 0.80, 0.98, 1.08, 1)
    add_box(-2.62, -1.96, -0.86, -0.78, 0.36, 1.14, 1)
    add_box(-2.62, -1.96, 0.78, 0.86, 0.36, 1.14, 1)
    add_box(-2.18, -1.92, -0.04, 0.04, 0.52, 0.90, 1)

    # 7. Curved 3D Halo arch (center pillar + left/right side arms) & Driver Helmet
    add_box(0.42, 0.68, -0.04, 0.04, 0.58, 0.86, 1)
    add_box(-0.22, 0.56, -0.34, -0.25, 0.74, 0.84, 1)
    add_box(-0.22, 0.56, 0.25, 0.34, 0.74, 0.84, 1)
    add_box(-0.20, 0.18, -0.17, 0.17, 0.62, 0.94, 3)  # Driver helmet

    # 8. Carbon suspension wishbones (front & rear axles)
    add_box(1.52, 1.72, -0.92, 0.92, 0.32, 0.38, 1)
    add_box(-1.68, -1.48, -0.92, 0.92, 0.34, 0.40, 1)

    # 9. 4 Real 12-segment Cylindrical 3D Pirelli Tyres (wider rear!)
    add_mesh(*_wheel_cylinder(1.62, -0.96, 0.38, 0.38, 0.38, 12), 2)   # FR
    add_mesh(*_wheel_cylinder(1.62,  0.96, 0.38, 0.38, 0.38, 12), 2)   # FL
    add_mesh(*_wheel_cylinder(-1.58, -0.98, 0.41, 0.41, 0.48, 12), 2)  # RR
    add_mesh(*_wheel_cylinder(-1.58,  0.98, 0.41, 0.41, 0.48, 12), 2)  # RL

    all_verts, all_faces, all_kinds = [], [], []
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

    headings = np.arctan2(t_unit[:, 1], t_unit[:, 0])
    dtheta = np.abs(np.diff(np.unwrap(headings), append=headings[0]))
    kernel = np.ones(5, dtype=np.float32) / 5.0
    curvature = np.convolve(np.pad(dtheta, 2, mode="wrap"), kernel, mode="valid")
    return t_unit, normals, curvature


def build_ribbon(
    pts: np.ndarray, normals: np.ndarray, inner_offset: float, outer_offset: float, z_offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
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
    pts: np.ndarray, normals: np.ndarray, curvature: np.ndarray, half_width: float = 5.4, kerb_width: float = 1.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    thresh = float(np.percentile(curvature, 68)) if len(curvature) > 10 else 0.02
    mask = curvature >= max(thresh, 0.015)

    verts_list, faces_list, colors_list = [], [], []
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
    origin: np.ndarray,
    tangent: np.ndarray,
    normal: np.ndarray,
    half_width: float = 6.2,
    height: float = 6.8,
    accent_rgba: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yaw = float(np.arctan2(tangent[1], tangent[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    bar_col = accent_rgba or [0.92, 0.04, 0.04, 1.0]

    parts = [
        (_box_mesh(-0.4, 0.4, half_width, half_width + 0.75, 0.0, height), [0.22, 0.25, 0.32, 1.0]),
        (_box_mesh(-0.4, 0.4, -half_width - 0.75, -half_width, 0.0, height), [0.22, 0.25, 0.32, 1.0]),
        (_box_mesh(-0.5, 0.5, -half_width - 0.8, half_width + 0.8, height - 1.1, height + 0.45), [0.12, 0.14, 0.20, 1.0]),
        (_box_mesh(-0.58, 0.58, -half_width * 0.85, half_width * 0.85, height - 0.65, height - 0.05), bar_col),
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


def build_track_barriers_mesh(
    pts: np.ndarray, normals: np.ndarray, offset: float = 9.2, height: float = 1.45
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build low 3D trackside safety walls along both sides for realistic ONBOARD speed sense."""
    verts_list, faces_list, colors_list = [], [], []
    v_off = 0
    c_light = np.array([0.62, 0.66, 0.72, 0.92], dtype=np.float32)
    c_accent = np.array([0.82, 0.12, 0.10, 0.92], dtype=np.float32)

    step = 2
    idxs = list(range(0, len(pts) - 1, step))
    for side in (-1.0, 1.0):
        for k in range(len(idxs) - 1):
            i0, i1 = idxs[k], idxs[k + 1]
            b0 = pts[i0] + normals[i0] * (side * offset)
            b1 = pts[i1] + normals[i1] * (side * offset)
            t0 = b0 + np.array([0, 0, height], dtype=np.float32)
            t1 = b1 + np.array([0, 0, height], dtype=np.float32)
            verts_list.append(np.array([b0, b1, t0, t1], dtype=np.float32))
            faces_list.append(np.array([[v_off, v_off + 1, v_off + 2], [v_off + 1, v_off + 3, v_off + 2]], dtype=np.int32))
            col = c_accent if (k % 9 == 0) else c_light
            colors_list.append(np.vstack([col, col]))
            v_off += 4

    if not verts_list:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 4), dtype=np.float32),
        )
    return np.vstack(verts_list), np.vstack(faces_list), np.vstack(colors_list)


def speed_to_rgba(speeds: np.ndarray) -> np.ndarray:
    smin = float(np.nanmin(speeds)) if len(speeds) else 60.0
    smax = float(np.nanmax(speeds)) if len(speeds) else 320.0
    t = np.clip((speeds - smin) / max(smax - smin, 1.0), 0.0, 1.0)

    r = np.interp(t, [0.0, 0.35, 0.7, 1.0], [0.12, 0.15, 0.98, 0.96])
    g = np.interp(t, [0.0, 0.35, 0.7, 1.0], [0.42, 0.82, 0.72, 0.12])
    b = np.interp(t, [0.0, 0.35, 0.7, 1.0], [0.95, 0.92, 0.14, 0.12])
    a = np.full_like(r, 0.95)
    return np.column_stack([r, g, b, a]).astype(np.float32)
