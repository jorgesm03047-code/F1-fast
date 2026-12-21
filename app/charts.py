"""Interactive Plotly charts styled for an F1 Pit Wall telemetry interface."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.data import (
    compute_telemetry_delta,
    format_laptime,
    get_compound_color_safe,
    get_driver_color_safe,
    rotate_xy,
)

BG_PAPER = "#0E1117"
BG_PLOT = "#141923"
GRID_COLOR = "#232B3A"
TEXT_COLOR = "#E6EDF3"
MUTED_TEXT = "#8B949E"
F1_RED = "#E10600"


def _base_layout(title: str = "", height: int = 460) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 16, "color": TEXT_COLOR}, "x": 0.01},
        "paper_bgcolor": BG_PAPER,
        "plot_bgcolor": BG_PLOT,
        "font": {"color": TEXT_COLOR, "family": "Inter, -apple-system, sans-serif"},
        "height": height,
        "margin": {"l": 55, "r": 25, "t": 50, "b": 45},
        "hoverlabel": {"bgcolor": "#1C2331", "bordercolor": "#38445A", "font": {"color": TEXT_COLOR}},
        "legend": {
            "bgcolor": "rgba(20, 25, 35, 0.75)",
            "bordercolor": GRID_COLOR,
            "borderwidth": 1,
            "font": {"size": 11},
        },
    }


def _ensure_distinct_colors(c1: str, c2: str) -> tuple[str, str]:
    """If two teammates share the same team color, give driver 2 a high-contrast accent."""
    if c1.lower() == c2.lower():
        return c1, "#F59E0B" if c1.lower() != "#f59e0b" else "#38BDF8"
    return c1, c2


def plot_position_changes(session: Any, selected_drivers: list[str] | None = None) -> go.Figure:
    """Plot driver race position evolution lap by lap."""
    fig = go.Figure()
    laps = session.laps
    if laps is None or laps.empty or "Position" not in laps.columns:
        fig.update_layout(**_base_layout("Evolución de posiciones (sin datos disponibles)", 420))
        return fig

    drivers = selected_drivers or laps["Driver"].dropna().unique().tolist()
    used_colors: dict[str, int] = {}

    for drv in drivers:
        dlaps = laps.pick_drivers(drv).dropna(subset=["LapNumber", "Position"]).sort_values("LapNumber")
        if dlaps.empty:
            continue
        color = get_driver_color_safe(drv, session)
        count = used_colors.get(color.lower(), 0)
        used_colors[color.lower()] = count + 1
        dash = "dash" if count % 2 == 1 else "solid"

        fig.add_trace(
            go.Scatter(
                x=dlaps["LapNumber"],
                y=dlaps["Position"],
                mode="lines",
                name=drv,
                line={"color": color, "width": 2.4, "dash": dash},
                hovertemplate=f"<b>{drv}</b><br>Vuelta %{{x}}<br>Posición P%{{y}}<extra></extra>",
            )
        )

    fig.update_layout(**_base_layout("Evolución de posiciones vuelta a vuelta", 500))
    fig.update_xaxes(title="Vuelta", gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(
        title="Posición",
        autorange="reversed",
        dtick=1,
        gridcolor=GRID_COLOR,
        zeroline=False,
    )
    return fig


def plot_fastest_lap_gaps(session: Any) -> go.Figure:
    """Horizontal bar chart showing gap to the session's fastest lap for each driver."""
    fig = go.Figure()
    laps = session.laps
    if laps is None or laps.empty:
        fig.update_layout(**_base_layout("Brecha a la vuelta más rápida (sin datos)", 420))
        return fig

    rows = []
    for drv in laps["Driver"].dropna().unique():
        dlaps = laps.pick_drivers(drv)
        fastest = dlaps.pick_fastest()
        if fastest is None or pd.isna(fastest.get("LapTime")):
            continue
        rows.append(
            {
                "Driver": drv,
                "LapTime": fastest["LapTime"],
                "Seconds": fastest["LapTime"].total_seconds(),
                "Compound": str(fastest.get("Compound", "")),
                "Color": get_driver_color_safe(drv, session),
            }
        )

    if not rows:
        fig.update_layout(**_base_layout("Brecha a la vuelta más rápida (sin tiempos)", 420))
        return fig

    df = pd.DataFrame(rows).sort_values("Seconds").reset_index(drop=True)
    pole_sec = df["Seconds"].iloc[0]
    df["Gap"] = df["Seconds"] - pole_sec
    df["LapStr"] = df["LapTime"].apply(format_laptime)
    df["Label"] = df.apply(
        lambda r: f" {r['LapStr']}" if r["Gap"] == 0 else f" +{r['Gap']:.3f}s ({r['LapStr']})",
        axis=1,
    )

    fig.add_trace(
        go.Bar(
            y=df["Driver"],
            x=df["Gap"],
            orientation="h",
            marker={"color": df["Color"], "line": {"color": "#0E1117", "width": 0.5}},
            text=df["Label"],
            textposition="outside",
            textfont={"size": 11, "color": TEXT_COLOR},
            customdata=np.stack([df["LapStr"], df["Compound"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>Tiempo: %{customdata[0]}<br>"
                "Diferencia: +%{x:.3f}s<br>Neumático: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    max_gap = max(float(df["Gap"].max()), 0.5)
    fig.update_layout(**_base_layout("Diferencia respecto a la vuelta más rápida de la sesión", max(420, len(df) * 26)))
    fig.update_yaxes(autorange="reversed", gridcolor=GRID_COLOR)
    fig.update_xaxes(
        title="Diferencia (segundos)",
        range=[0, max_gap * 1.32],
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
    )
    return fig


def plot_telemetry_comparison(
    tel1: pd.DataFrame,
    tel2: pd.DataFrame,
    driver1: str,
    driver2: str,
    color1: str,
    color2: str,
    circuit_info: Any | None = None,
) -> go.Figure:
    """5-channel synchronized telemetry comparison (Delta, Speed, Throttle/Brake, Gear, RPM/DRS)."""
    c1, c2 = _ensure_distinct_colors(color1, color2)
    dist_grid, delta_sec = compute_telemetry_delta(tel1, tel2)

    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.18, 0.30, 0.18, 0.16, 0.18],
        subplot_titles=(
            f"Delta de tiempo (s) — Arriba de 0: {driver1} más rápido | Abajo de 0: {driver2} más rápido",
            "Velocidad (km/h)",
            "Acelerador (%) y Freno",
            "Marcha (Gear)",
            "RPM del motor",
        ),
    )

    # Row 1: Delta
    fig.add_hline(y=0, line_dash="dot", line_color=MUTED_TEXT, line_width=1, row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=dist_grid,
            y=delta_sec,
            mode="lines",
            name=f"Delta ({driver2} - {driver1})",
            line={"color": "#F8FAFC", "width": 2},
            fill="tozeroy",
            fillcolor="rgba(225, 6, 0, 0.16)",
            hovertemplate="Dist: %{x:.0f} m<br>Delta: %{y:+.3f} s<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Row 2: Speed
    for tel, drv, col in [(tel1, driver1, c1), (tel2, driver2, c2)]:
        fig.add_trace(
            go.Scatter(
                x=tel["Distance"],
                y=tel["Speed"],
                mode="lines",
                name=drv,
                legendgroup=drv,
                line={"color": col, "width": 2.2},
                hovertemplate=f"<b>{drv}</b>: %{{y:.0f}} km/h @ %{{x:.0f}} m<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # Row 3: Throttle & Brake
    for tel, drv, col in [(tel1, driver1, c1), (tel2, driver2, c2)]:
        if "Throttle" in tel.columns:
            fig.add_trace(
                go.Scatter(
                    x=tel["Distance"],
                    y=tel["Throttle"],
                    mode="lines",
                    name=f"{drv} Acel.",
                    legendgroup=drv,
                    showlegend=False,
                    line={"color": col, "width": 1.8},
                    hovertemplate=f"<b>{drv}</b> Acel: %{{y:.0f}}%<extra></extra>",
                ),
                row=3,
                col=1,
            )
        if "Brake" in tel.columns:
            brake_pct = tel["Brake"].astype(float) * 100.0
            fig.add_trace(
                go.Scatter(
                    x=tel["Distance"],
                    y=brake_pct,
                    mode="lines",
                    name=f"{drv} Freno",
                    legendgroup=drv,
                    showlegend=False,
                    line={"color": col, "width": 1.2, "dash": "dot"},
                    opacity=0.75,
                    hovertemplate=f"<b>{drv}</b> Freno: %{{y:.0f}}%<extra></extra>",
                ),
                row=3,
                col=1,
            )

    # Row 4: Gear
    for tel, drv, col in [(tel1, driver1, c1), (tel2, driver2, c2)]:
        if "nGear" in tel.columns:
            fig.add_trace(
                go.Scatter(
                    x=tel["Distance"],
                    y=tel["nGear"],
                    mode="lines",
                    name=f"{drv} Marcha",
                    legendgroup=drv,
                    showlegend=False,
                    line={"color": col, "width": 1.8, "shape": "hv"},
                    hovertemplate=f"<b>{drv}</b> Marcha %{{y}}<extra></extra>",
                ),
                row=4,
                col=1,
            )

    # Row 5: RPM
    for tel, drv, col in [(tel1, driver1, c1), (tel2, driver2, c2)]:
        if "RPM" in tel.columns:
            fig.add_trace(
                go.Scatter(
                    x=tel["Distance"],
                    y=tel["RPM"],
                    mode="lines",
                    name=f"{drv} RPM",
                    legendgroup=drv,
                    showlegend=False,
                    line={"color": col, "width": 1.6},
                    hovertemplate=f"<b>{drv}</b> %{{y:.0f}} RPM<extra></extra>",
                ),
                row=5,
                col=1,
            )

    # Add corner markers from circuit_info on the Speed subplot
    if circuit_info is not None and hasattr(circuit_info, "corners") and not circuit_info.corners.empty:
        max_speed = max(float(tel1["Speed"].max()), float(tel2["Speed"].max()))
        for _, corner in circuit_info.corners.iterrows():
            c_dist = float(corner["Distance"])
            c_label = f"T{int(corner['Number'])}{corner.get('Letter', '')}"
            fig.add_vline(
                x=c_dist,
                line_dash="dot",
                line_color="rgba(139, 148, 158, 0.25)",
                line_width=1,
                row=2,
                col=1,
            )
            fig.add_annotation(
                x=c_dist,
                y=max_speed + 12,
                text=c_label,
                showarrow=False,
                font={"size": 9, "color": MUTED_TEXT},
                row=2,
                col=1,
            )

    fig.update_layout(**_base_layout(f"Telemetría comparada: {driver1} vs {driver2}", 900))
    fig.update_layout(hovermode="x unified")
    for r in range(1, 6):
        fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False, row=r, col=1)
        fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, row=r, col=1)
    fig.update_xaxes(title="Distancia (m)", row=5, col=1)
    fig.update_yaxes(title="Δ (s)", row=1, col=1)
    fig.update_yaxes(title="km/h", row=2, col=1)
    fig.update_yaxes(title="%", range=[-5, 108], row=3, col=1)
    fig.update_yaxes(title="Gear", dtick=1, range=[0.5, 8.5], row=4, col=1)
    fig.update_yaxes(title="RPM", row=5, col=1)
    return fig


def plot_track_map_metric(
    tel: pd.DataFrame,
    driver: str,
    metric: str = "Speed",
    circuit_info: Any | None = None,
) -> go.Figure:
    """Plot the real rotated circuit map colored by Speed, Gear, or Throttle."""
    fig = go.Figure()
    if tel is None or tel.empty or "X" not in tel.columns or "Y" not in tel.columns:
        fig.update_layout(**_base_layout("Mapa del circuito (sin coordenadas X/Y)", 520))
        return fig

    rotation = float(getattr(circuit_info, "rotation", 0.0) or 0.0)
    x, y = rotate_xy(tel["X"].to_numpy(dtype=float), tel["Y"].to_numpy(dtype=float), rotation)

    metric_cfg = {
        "Speed": ("Velocidad (km/h)", "Plasma", "km/h"),
        "nGear": ("Marcha (Gear)", "Turbo", ""),
        "Throttle": ("Acelerador (%)", "Viridis", "%"),
    }
    label, colorscale, unit = metric_cfg.get(metric, ("Velocidad (km/h)", "Plasma", "km/h"))
    values = tel[metric].to_numpy(dtype=float) if metric in tel.columns else tel["Speed"].to_numpy(dtype=float)

    # Track outline shadow
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": "#2B3445", "width": 12},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={
                "size": 7,
                "color": values,
                "colorscale": colorscale,
                "colorbar": {"title": label, "thickness": 14},
            },
            hovertemplate=f"<b>{driver}</b><br>{label}: %{{marker.color:.1f}} {unit}<extra></extra>",
            showlegend=False,
        )
    )

    # Start/Finish marker
    fig.add_trace(
        go.Scatter(
            x=[x[0]],
            y=[y[0]],
            mode="markers+text",
            marker={"size": 12, "color": F1_RED, "symbol": "square"},
            text=["META"],
            textposition="top center",
            textfont={"color": TEXT_COLOR, "size": 10},
            name="Línea de Meta",
            hoverinfo="skip",
        )
    )

    _add_corner_annotations_to_map(fig, circuit_info, rotation)

    fig.update_layout(**_base_layout(f"Mapa de telemetría — {driver} ({label})", 560))
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return fig


def plot_track_dominance(
    tel1: pd.DataFrame,
    tel2: pd.DataFrame,
    driver1: str,
    driver2: str,
    color1: str,
    color2: str,
    circuit_info: Any | None = None,
    n_minisectors: int = 25,
) -> go.Figure:
    """Color the real track map by which driver was faster in each mini-sector."""
    c1, c2 = _ensure_distinct_colors(color1, color2)
    fig = go.Figure()

    if tel1 is None or tel2 is None or "X" not in tel1.columns or "Y" not in tel1.columns:
        fig.update_layout(**_base_layout("Dominancia por mini-sectores (sin coordenadas X/Y)", 540))
        return fig

    rotation = float(getattr(circuit_info, "rotation", 0.0) or 0.0)
    t1 = tel1.copy()
    t2 = tel2.copy()
    max_dist = min(float(t1["Distance"].max()), float(t2["Distance"].max()))
    edges = np.linspace(0.0, max_dist, n_minisectors + 1)

    t1["MiniSector"] = pd.cut(t1["Distance"], bins=edges, labels=False, include_lowest=True)
    t2["MiniSector"] = pd.cut(t2["Distance"], bins=edges, labels=False, include_lowest=True)

    avg1 = t1.groupby("MiniSector")["Speed"].mean()
    avg2 = t2.groupby("MiniSector")["Speed"].mean()

    rx, ry = rotate_xy(t1["X"].to_numpy(dtype=float), t1["Y"].to_numpy(dtype=float), rotation)
    t1["RX"] = rx
    t1["RY"] = ry

    # Base outline
    fig.add_trace(
        go.Scatter(
            x=rx,
            y=ry,
            mode="lines",
            line={"color": "#263042", "width": 12},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    shown_d1 = False
    shown_d2 = False
    d1_wins = 0
    d2_wins = 0

    for ms in range(n_minisectors):
        seg = t1[t1["MiniSector"] == ms]
        if seg.empty:
            continue
        s1 = float(avg1.get(ms, 0.0))
        s2 = float(avg2.get(ms, 0.0))
        if s1 >= s2:
            winner, col = driver1, c1
            show_leg = not shown_d1
            shown_d1 = True
            d1_wins += 1
        else:
            winner, col = driver2, c2
            show_leg = not shown_d2
            shown_d2 = True
            d2_wins += 1

        fig.add_trace(
            go.Scatter(
                x=seg["RX"],
                y=seg["RY"],
                mode="lines",
                name=winner,
                legendgroup=winner,
                showlegend=show_leg,
                line={"color": col, "width": 7},
                hovertemplate=(
                    f"<b>Mini-sector {ms + 1}</b><br>"
                    f"Más rápido: <b>{winner}</b><br>"
                    f"{driver1}: {s1:.1f} km/h | {driver2}: {s2:.1f} km/h<extra></extra>"
                ),
            )
        )

    _add_corner_annotations_to_map(fig, circuit_info, rotation)

    fig.update_layout(
        **_base_layout(
            f"Dominancia en pista ({n_minisectors} mini-sectores) — "
            f"{driver1}: {d1_wins} | {driver2}: {d2_wins}",
            560,
        )
    )
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return fig


def _add_corner_annotations_to_map(fig: go.Figure, circuit_info: Any | None, rotation: float) -> None:
    if circuit_info is None or not hasattr(circuit_info, "corners") or circuit_info.corners.empty:
        return
    corners = circuit_info.corners
    cx, cy = rotate_xy(corners["X"].to_numpy(dtype=float), corners["Y"].to_numpy(dtype=float), rotation)
    labels = [f"{int(n)}{str(l)}" for n, l in zip(corners["Number"], corners["Letter"])]
    fig.add_trace(
        go.Scatter(
            x=cx,
            y=cy,
            mode="markers+text",
            marker={"size": 15, "color": "#111827", "line": {"color": "#64748B", "width": 1}},
            text=labels,
            textfont={"size": 8, "color": TEXT_COLOR},
            hoverinfo="skip",
            showlegend=False,
        )
    )


def plot_tyre_strategy(session: Any) -> go.Figure:
    """Horizontal stacked bar chart of tyre stints per driver."""
    fig = go.Figure()
    laps = session.laps
    if laps is None or laps.empty or "Stint" not in laps.columns:
        fig.update_layout(**_base_layout("Estrategia de neumáticos (sin datos de stints)", 450))
        return fig

    stints = (
        laps[["Driver", "Stint", "Compound", "LapNumber"]]
        .dropna(subset=["Driver", "Stint"])
        .groupby(["Driver", "Stint", "Compound"], as_index=False)
        .agg(StintLength=("LapNumber", "count"), StartLap=("LapNumber", "min"))
    )

    if stints.empty:
        fig.update_layout(**_base_layout("Estrategia de neumáticos (sin datos)", 450))
        return fig

    # Order drivers by official session result
    ordered_drivers: list[str] = []
    if session.results is not None and not session.results.empty:
        ordered_drivers = [
            d for d in session.results["Abbreviation"].dropna().tolist() if d in stints["Driver"].values
        ]
    for d in stints["Driver"].unique():
        if d not in ordered_drivers:
            ordered_drivers.append(d)

    seen_compounds: set[str] = set()
    for drv in ordered_drivers:
        drv_stints = stints[stints["Driver"] == drv].sort_values("Stint")
        for _, row in drv_stints.iterrows():
            comp = str(row["Compound"]).upper()
            color = get_compound_color_safe(comp, session)
            text_color = "#111111" if comp in {"MEDIUM", "HARD"} else "#FFFFFF"
            show_legend = comp not in seen_compounds
            seen_compounds.add(comp)

            fig.add_trace(
                go.Bar(
                    y=[drv],
                    x=[row["StintLength"]],
                    orientation="h",
                    name=comp,
                    legendgroup=comp,
                    showlegend=show_legend,
                    marker={"color": color, "line": {"color": BG_PAPER, "width": 1.5}},
                    text=f"{comp[0]} ({int(row['StintLength'])})",
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont={"color": text_color, "size": 10},
                    hovertemplate=(
                        f"<b>{drv}</b> — Stint {int(row['Stint'])}<br>"
                        f"Compuesto: {comp}<br>Duración: {int(row['StintLength'])} vueltas<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        **_base_layout("Estrategia de neumáticos (stints por piloto)", max(460, len(ordered_drivers) * 26)),
        barmode="stack",
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=ordered_drivers,
        autorange="reversed",
        gridcolor=GRID_COLOR,
    )
    fig.update_xaxes(title="Número de vueltas", gridcolor=GRID_COLOR)
    return fig


def plot_pace_distribution(session: Any, selected_drivers: list[str]) -> go.Figure:
    """Box + scatter distribution of clean race/session lap times for selected drivers."""
    fig = go.Figure()
    laps = session.laps
    if laps is None or laps.empty or not selected_drivers:
        fig.update_layout(**_base_layout("Ritmo de vuelta (sin datos)", 450))
        return fig

    clean_laps = laps.pick_drivers(selected_drivers).pick_quicklaps().pick_wo_box()
    if clean_laps.empty:
        clean_laps = laps.pick_drivers(selected_drivers).dropna(subset=["LapTime"])

    clean_laps = clean_laps.copy()
    clean_laps["LapTimeSec"] = clean_laps["LapTime"].dt.total_seconds()

    for drv in selected_drivers:
        dlaps = clean_laps[clean_laps["Driver"] == drv]
        if dlaps.empty:
            continue
        color = get_driver_color_safe(drv, session)
        fig.add_trace(
            go.Box(
                y=dlaps["LapTimeSec"],
                name=drv,
                marker_color=color,
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                line={"width": 2},
                hovertemplate=f"<b>{drv}</b><br>Tiempo: %{{y:.3f}} s<extra></extra>",
            )
        )

    fig.update_layout(**_base_layout("Distribución de ritmo (vueltas limpias sin pits/SC)", 460))
    fig.update_yaxes(title="Tiempo de vuelta (s)", gridcolor=GRID_COLOR)
    fig.update_xaxes(gridcolor=GRID_COLOR)
    return fig


def plot_lap_evolution(session: Any, selected_drivers: list[str]) -> go.Figure:
    """Lap-by-lap pace evolution for selected drivers, with compound tooltips."""
    fig = go.Figure()
    laps = session.laps
    if laps is None or laps.empty or not selected_drivers:
        fig.update_layout(**_base_layout("Evolución de tiempos por vuelta (sin datos)", 420))
        return fig

    clean_laps = laps.pick_drivers(selected_drivers).pick_quicklaps().copy()
    if clean_laps.empty:
        clean_laps = laps.pick_drivers(selected_drivers).dropna(subset=["LapTime"]).copy()
    clean_laps["LapTimeSec"] = clean_laps["LapTime"].dt.total_seconds()

    for drv in selected_drivers:
        dlaps = clean_laps[clean_laps["Driver"] == drv].sort_values("LapNumber")
        if dlaps.empty:
            continue
        color = get_driver_color_safe(drv, session)
        comp_colors = [get_compound_color_safe(c, session) for c in dlaps["Compound"].fillna("UNKNOWN")]
        fig.add_trace(
            go.Scatter(
                x=dlaps["LapNumber"],
                y=dlaps["LapTimeSec"],
                mode="lines+markers",
                name=drv,
                line={"color": color, "width": 2},
                marker={"size": 7, "color": comp_colors, "line": {"color": BG_PAPER, "width": 1}},
                customdata=np.stack(
                    [dlaps["LapTime"].apply(format_laptime), dlaps["Compound"].fillna("—")], axis=-1
                ),
                hovertemplate=(
                    f"<b>{drv}</b> — Vuelta %{{x}}<br>"
                    "Tiempo: %{customdata[0]}<br>Neumático: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(**_base_layout("Evolución del ritmo vuelta a vuelta (color del punto = neumático)", 440))
    fig.update_xaxes(title="Vuelta", gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Tiempo de vuelta (s)", gridcolor=GRID_COLOR)
    return fig


def plot_weather_data(session: Any) -> go.Figure:
    """Dual subplot of Track/Air temperature and Humidity/Wind/Rain over session time."""
    weather = session.weather_data
    if weather is None or weather.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Datos meteorológicos (no disponibles)", 420))
        return fig

    df = weather.copy()
    df["Minutes"] = df["Time"].dt.total_seconds() / 60.0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Temperatura de pista y ambiente (°C)", "Humedad (%) y Viento (m/s)"),
    )

    fig.add_trace(
        go.Scatter(
            x=df["Minutes"],
            y=df["TrackTemp"],
            mode="lines",
            name="Temp. Pista (°C)",
            line={"color": F1_RED, "width": 2.4},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Minutes"],
            y=df["AirTemp"],
            mode="lines",
            name="Temp. Ambiente (°C)",
            line={"color": "#38BDF8", "width": 2.2},
        ),
        row=1,
        col=1,
    )

    # Highlight rain periods if any
    if "Rainfall" in df.columns and df["Rainfall"].any():
        rain = df[df["Rainfall"]]
        fig.add_trace(
            go.Scatter(
                x=rain["Minutes"],
                y=rain["TrackTemp"],
                mode="markers",
                name="Lluvia detectada",
                marker={"color": "#60A5FA", "size": 7, "symbol": "diamond"},
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=df["Minutes"],
            y=df["Humidity"],
            mode="lines",
            name="Humedad (%)",
            line={"color": "#34D399", "width": 2},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Minutes"],
            y=df["WindSpeed"],
            mode="lines",
            name="Viento (m/s)",
            line={"color": "#FBBF24", "width": 2},
        ),
        row=2,
        col=1,
    )

    fig.update_layout(**_base_layout("Condiciones meteorológicas durante la sesión", 540))
    fig.update_layout(hovermode="x unified")
    for r in (1, 2):
        fig.update_xaxes(gridcolor=GRID_COLOR, row=r, col=1)
        fig.update_yaxes(gridcolor=GRID_COLOR, row=r, col=1)
    fig.update_xaxes(title="Tiempo de sesión (minutos)", row=2, col=1)
    fig.update_yaxes(title="°C", row=1, col=1)
    fig.update_yaxes(title="% / m/s", row=2, col=1)
    return fig
