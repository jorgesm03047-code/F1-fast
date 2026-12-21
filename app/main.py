"""F1 Pit Wall Studio — Interactive Streamlit application powered by FastF1."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

import fastf1
from app.charts import (
    plot_fastest_lap_gaps,
    plot_lap_evolution,
    plot_pace_distribution,
    plot_position_changes,
    plot_telemetry_comparison,
    plot_track_dominance,
    plot_track_map_metric,
    plot_tyre_strategy,
    plot_weather_data,
)
from app.data import (
    SESSION_LABELS,
    clear_local_cache,
    format_laptime,
    get_available_sessions,
    get_cache_stats,
    get_circuit_info_safe,
    get_driver_color_safe,
    get_driver_list,
    get_lap_telemetry,
    get_season_schedule,
    init_cache,
    load_f1_session,
)

st.set_page_config(
    page_title="F1 Pit Wall Studio | FastF1",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #141923 0%, #1B2230 60%, #2A1215 100%);
        border: 1px solid #2A3244;
        border-left: 4px solid #E10600;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.92rem;
        margin-top: 0.25rem;
    }
    .feature-card {
        background: #141923;
        border: 1px solid #232B3A;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .feature-card h4 { margin: 0 0 0.4rem 0; color: #F8FAFC; font-size: 1rem; }
    .feature-card p { margin: 0; color: #94A3B8; font-size: 0.86rem; line-height: 1.45; }
    [data-testid="stMetric"] {
        background: #141923;
        border: 1px solid #232B3A;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

init_cache()

if "active_selection" not in st.session_state:
    st.session_state["active_selection"] = None


def _select_preset(year: int, event_name: str, session_name: str) -> None:
    st.session_state["active_selection"] = (year, event_name, session_name)


# ---------------------------------------------------------------------------
# Sidebar: Session Selector & Cache Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏎️ F1 Pit Wall Studio")
    st.caption(f"Impulsado por `fastf1` local (`v{fastf1.__version__}`)")
    st.divider()

    year = st.selectbox(
        "Temporada",
        options=list(range(2025, 2017, -1)),
        index=0,
    )

    try:
        schedule = get_season_schedule(year)
        event_names = schedule["EventName"].tolist()
    except Exception as exc:
        st.error(f"No se pudo cargar el calendario {year}: {exc}")
        schedule = pd.DataFrame()
        event_names = []

    selected_event = st.selectbox(
        "Gran Premio",
        options=event_names,
        index=0 if event_names else None,
        placeholder="Selecciona un GP...",
    )

    available_sessions = ["Race", "Qualifying", "Practice 3", "Practice 2", "Practice 1"]
    if not schedule.empty and selected_event:
        row = schedule[schedule["EventName"] == selected_event].iloc[0]
        available_sessions = get_available_sessions(row)

    selected_session = st.selectbox(
        "Sesión",
        options=available_sessions,
        format_func=lambda s: SESSION_LABELS.get(s, s),
    )

    load_clicked = st.button(
        "⚡ Cargar sesión",
        type="primary",
        use_container_width=True,
        disabled=not selected_event,
    )

    if load_clicked and selected_event:
        st.session_state["active_selection"] = (year, selected_event, selected_session)

    st.divider()
    st.markdown("#### 💾 Caché local FastF1")
    file_count, size_mb = get_cache_stats()
    st.caption(f"Archivos: **{file_count}** · Tamaño: **{size_mb:.1f} MB**")
    if st.button("🗑️ Limpiar caché", use_container_width=True):
        clear_local_cache()
        st.session_state["active_selection"] = None
        st.success("Caché limpiado.")
        st.rerun()


# ---------------------------------------------------------------------------
# Welcome / Empty State
# ---------------------------------------------------------------------------
if st.session_state["active_selection"] is None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🏎️ F1 Pit Wall Studio</div>
            <div class="hero-sub">
                Interfaz gráfica interactiva sobre el repositorio local de <b>FastF1</b> para análisis real de
                telemetría, estrategias de neumáticos, mapas de circuito, ritmo de carrera y condiciones de pista.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 🚀 Pruebas rápidas (1 clic)")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("🇮🇹 Monza 2024 — Carrera", use_container_width=True):
            _select_preset(2024, "Italian Grand Prix", "Race")
            st.rerun()
    with p2:
        if st.button("🇲🇨 Mónaco 2024 — Clasificación", use_container_width=True):
            _select_preset(2024, "Monaco Grand Prix", "Qualifying")
            st.rerun()
    with p3:
        if st.button("🇬🇧 Silverstone 2024 — Carrera", use_container_width=True):
            _select_preset(2024, "British Grand Prix", "Race")
            st.rerun()

    st.markdown("#### 🛠️ Casos de uso reales incluidos")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>📈 Telemetría Head-to-Head</h4>
                <p>Compara cualquier vuelta entre dos pilotos: delta de tiempo en segundos, velocidad, acelerador,
                freno, marchas y RPM con referencias de curvas del circuito.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🗺️ Mapa del Circuito y Dominancia</h4>
                <p>Visualiza el trazado real del circuito coloreado por velocidad, marcha o acelerador, y descubre
                qué piloto domina cada mini-sector de la pista.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🛞 Estrategia, Ritmo y Clima</h4>
                <p>Analiza stints de neumáticos Pirelli, distribución de ritmo limpio, evolución de posiciones,
                temperatura de pista/ambiente y mensajes de Dirección de Carrera.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info("Selecciona una temporada, Gran Premio y sesión en el panel izquierdo y haz clic en **⚡ Cargar sesión** (o usa un botón de prueba rápida arriba).")
    st.stop()


# ---------------------------------------------------------------------------
# Load Active Session
# ---------------------------------------------------------------------------
sel_year, sel_event, sel_session = st.session_state["active_selection"]

try:
    with st.spinner(f"Descargando/cargando datos de {sel_event} {sel_year} ({sel_session})..."):
        session = load_f1_session(sel_year, sel_event, sel_session)
except Exception as exc:
    st.error(f"Error al cargar la sesión **{sel_event} {sel_year} ({sel_session})**: {exc}")
    st.info("Verifica que la sesión ya se haya disputado o intenta con otra sesión del calendario.")
    st.stop()

event_info = session.event
circuit_info = get_circuit_info_safe(session)
drivers = get_driver_list(session)

# Header Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">{event_info['EventName']} {sel_year} — {SESSION_LABELS.get(sel_session, sel_session)}</div>
        <div class="hero-sub">
            📍 {event_info.get('Location', '')}, {event_info.get('Country', '')} &nbsp;·&nbsp;
            📅 {str(event_info.get('EventDate', ''))[:10]}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Cards
fastest_lap = None
if session.laps is not None and not session.laps.empty:
    try:
        fastest_lap = session.laps.pick_fastest()
    except Exception:
        fastest_lap = None

p1_driver = "—"
p1_team = ""
if session.results is not None and not session.results.empty:
    top = session.results.iloc[0]
    p1_driver = str(top.get("FullName") or top.get("Abbreviation") or "—")
    p1_team = str(top.get("TeamName") or "")

avg_track_temp = "—"
rain_detected = "Seco"
if session.weather_data is not None and not session.weather_data.empty:
    avg_track_temp = f"{session.weather_data['TrackTemp'].mean():.1f} °C"
    if "Rainfall" in session.weather_data.columns and session.weather_data["Rainfall"].any():
        rain_detected = "🌧️ Con lluvia"

total_laps = int(session.total_laps) if getattr(session, "total_laps", None) else (
    int(session.laps["LapNumber"].max()) if session.laps is not None and not session.laps.empty else 0
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("P1 de la sesión", p1_driver, p1_team or None)
with k2:
    if fastest_lap is not None and pd.notna(fastest_lap.get("LapTime")):
        st.metric(
            "Vuelta más rápida",
            format_laptime(fastest_lap["LapTime"]),
            f"{fastest_lap['Driver']} (Vuelta {int(fastest_lap['LapNumber'])})",
        )
    else:
        st.metric("Vuelta más rápida", "—")
with k3:
    st.metric("Temp. pista promedio", avg_track_temp, rain_detected)
with k4:
    st.metric("Total de vueltas", str(total_laps) if total_laps else "—", f"{len(drivers)} pilotos")


# ---------------------------------------------------------------------------
# Tabs: 5 Real F1 Analysis Views
# ---------------------------------------------------------------------------
tab_results, tab_telemetry, tab_track, tab_strategy, tab_weather = st.tabs(
    [
        "🏁 Resultados y Carrera",
        "📈 Telemetría Head-to-Head",
        "🗺️ Mapa del Circuito",
        "🛞 Estrategia y Ritmo",
        "🌦️ Clima y Dirección de Carrera",
    ]
)

# TAB 1: Results & Position Changes
with tab_results:
    col_tbl, col_gap = st.columns([1.15, 1.0])
    with col_tbl:
        st.subheader("Clasificación oficial")
        if session.results is not None and not session.results.empty:
            res = session.results.copy()
            cols_wanted = [
                c
                for c in [
                    "Position",
                    "Abbreviation",
                    "FullName",
                    "TeamName",
                    "GridPosition",
                    "Q1",
                    "Q2",
                    "Q3",
                    "Time",
                    "Status",
                    "Points",
                ]
                if c in res.columns
            ]
            display_df = res[cols_wanted].copy()
            for tcol in ["Q1", "Q2", "Q3", "Time"]:
                if tcol in display_df.columns:
                    display_df[tcol] = display_df[tcol].apply(format_laptime)
            st.dataframe(display_df, use_container_width=True, hide_index=True, height=520)
        else:
            st.warning("No hay tabla de resultados disponible para esta sesión.")

    with col_gap:
        st.subheader("Brecha a la vuelta más rápida")
        st.plotly_chart(plot_fastest_lap_gaps(session), use_container_width=True)

    if sel_session in {"Race", "Sprint"} and drivers:
        st.divider()
        pos_drivers = st.multiselect(
            "Pilotos a mostrar en la evolución de posiciones",
            options=drivers,
            default=drivers[:10],
            key="pos_drivers",
        )
        st.plotly_chart(plot_position_changes(session, pos_drivers), use_container_width=True)


# TAB 2: Head-to-Head Telemetry Comparison
with tab_telemetry:
    if len(drivers) < 2:
        st.warning("Se necesitan al menos 2 pilotos con datos para comparar telemetría.")
    else:
        c_d1, c_l1, c_d2, c_l2 = st.columns([1.2, 1.2, 1.2, 1.2])
        with c_d1:
            drv1 = st.selectbox("Piloto 1 (Referencia)", drivers, index=0, key="tel_d1")
        drv1_laps = session.laps.pick_drivers(drv1).dropna(subset=["LapTime"])
        drv1_lap_opts = ["Vuelta más rápida"] + [
            f"Vuelta {int(r['LapNumber'])} — {format_laptime(r['LapTime'])} ({r['Compound']})"
            for _, r in drv1_laps.iterrows()
        ]
        with c_l1:
            lap1_choice = st.selectbox("Vuelta Piloto 1", drv1_lap_opts, key="tel_l1")

        with c_d2:
            drv2 = st.selectbox("Piloto 2 (Comparación)", drivers, index=min(1, len(drivers) - 1), key="tel_d2")
        drv2_laps = session.laps.pick_drivers(drv2).dropna(subset=["LapTime"])
        drv2_lap_opts = ["Vuelta más rápida"] + [
            f"Vuelta {int(r['LapNumber'])} — {format_laptime(r['LapTime'])} ({r['Compound']})"
            for _, r in drv2_laps.iterrows()
        ]
        with c_l2:
            lap2_choice = st.selectbox("Vuelta Piloto 2", drv2_lap_opts, key="tel_l2")

        lap1 = (
            drv1_laps.pick_fastest()
            if lap1_choice == "Vuelta más rápida"
            else drv1_laps.iloc[drv1_lap_opts.index(lap1_choice) - 1]
        )
        lap2 = (
            drv2_laps.pick_fastest()
            if lap2_choice == "Vuelta más rápida"
            else drv2_laps.iloc[drv2_lap_opts.index(lap2_choice) - 1]
        )

        if lap1 is not None and lap2 is not None:
            tel1 = get_lap_telemetry(lap1)
            tel2 = get_lap_telemetry(lap2)

            if tel1 is not None and tel2 is not None:
                # Sector & speed summary metrics
                m1, m2, m3, m4 = st.columns(4)
                diff_s = (lap2["LapTime"] - lap1["LapTime"]).total_seconds()
                m1.metric(f"{drv1} Tiempo", format_laptime(lap1["LapTime"]), f"Neumático: {lap1.get('Compound', '—')}")
                m2.metric(
                    f"{drv2} Tiempo",
                    format_laptime(lap2["LapTime"]),
                    f"{diff_s:+.3f}s vs {drv1}",
                    delta_color="inverse",
                )
                m3.metric(f"{drv1} Vel. Máx", f"{tel1['Speed'].max():.0f} km/h")
                m4.metric(
                    f"{drv2} Vel. Máx",
                    f"{tel2['Speed'].max():.0f} km/h",
                    f"{tel2['Speed'].max() - tel1['Speed'].max():+.0f} km/h",
                )

                st.plotly_chart(
                    plot_telemetry_comparison(
                        tel1,
                        tel2,
                        drv1,
                        drv2,
                        get_driver_color_safe(drv1, session),
                        get_driver_color_safe(drv2, session),
                        circuit_info=circuit_info,
                    ),
                    use_container_width=True,
                )
            else:
                st.warning("No se pudo extraer la telemetría para las vueltas seleccionadas.")
        else:
            st.warning("Uno de los pilotos no tiene vueltas cronometradas válidas.")


# TAB 3: Interactive Track Map & Mini-sector Dominance
with tab_track:
    if not drivers:
        st.warning("No hay pilotos disponibles para generar el mapa del circuito.")
    else:
        map_mode = st.radio(
            "Modo del mapa",
            options=["Dominancia por mini-sectores (2 pilotos)", "Telemetría en pista (1 piloto)"],
            horizontal=True,
        )

        if map_mode.startswith("Dominancia") and len(drivers) >= 2:
            mc1, mc2, mc3 = st.columns([1.2, 1.2, 1.2])
            with mc1:
                md1 = st.selectbox("Piloto A", drivers, index=0, key="map_d1")
            with mc2:
                md2 = st.selectbox("Piloto B", drivers, index=min(1, len(drivers) - 1), key="map_d2")
            with mc3:
                n_ms = st.slider("Cantidad de mini-sectores", min_value=10, max_value=45, value=25, step=5)

            l1 = session.laps.pick_drivers(md1).pick_fastest()
            l2 = session.laps.pick_drivers(md2).pick_fastest()
            t1 = get_lap_telemetry(l1) if l1 is not None else None
            t2 = get_lap_telemetry(l2) if l2 is not None else None

            if t1 is not None and t2 is not None:
                st.plotly_chart(
                    plot_track_dominance(
                        t1,
                        t2,
                        md1,
                        md2,
                        get_driver_color_safe(md1, session),
                        get_driver_color_safe(md2, session),
                        circuit_info=circuit_info,
                        n_minisectors=n_ms,
                    ),
                    use_container_width=True,
                )
            else:
                st.warning("No hay datos de posición X/Y disponibles para estos pilotos.")
        else:
            sc1, sc2 = st.columns(2)
            with sc1:
                md_single = st.selectbox("Piloto", drivers, index=0, key="map_single_drv")
            with sc2:
                metric_choice = st.selectbox(
                    "Métrica de color",
                    options=["Speed", "nGear", "Throttle"],
                    format_func=lambda m: {"Speed": "Velocidad (km/h)", "nGear": "Marcha (Gear)", "Throttle": "Acelerador (%)"}[m],
                )
            lap_s = session.laps.pick_drivers(md_single).pick_fastest()
            tel_s = get_lap_telemetry(lap_s) if lap_s is not None else None
            if tel_s is not None:
                st.plotly_chart(
                    plot_track_map_metric(tel_s, md_single, metric=metric_choice, circuit_info=circuit_info),
                    use_container_width=True,
                )
            else:
                st.warning("No hay telemetría disponible para este piloto.")


# TAB 4: Tyre Strategy & Race Pace
with tab_strategy:
    st.plotly_chart(plot_tyre_strategy(session), use_container_width=True)
    st.divider()

    pace_drivers = st.multiselect(
        "Pilotos para analizar distribución y evolución de ritmo",
        options=drivers,
        default=drivers[:5],
        key="pace_drivers",
    )
    if pace_drivers:
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            st.plotly_chart(plot_pace_distribution(session, pace_drivers), use_container_width=True)
        with pcol2:
            st.plotly_chart(plot_lap_evolution(session, pace_drivers), use_container_width=True)


# TAB 5: Weather & Race Control Messages
with tab_weather:
    st.plotly_chart(plot_weather_data(session), use_container_width=True)
    st.divider()
    st.subheader("📻 Mensajes de Dirección de Carrera (Race Control)")
    rcm = session.race_control_messages
    if rcm is not None and not rcm.empty:
        search_txt = st.text_input("Filtrar mensajes (ej. SAFETY CAR, PENALTY, TRACK LIMITS, FLAG)", "")
        filtered = rcm.copy()
        if search_txt.strip():
            mask = filtered["Message"].astype(str).str.contains(search_txt.strip(), case=False, na=False)
            filtered = filtered[mask]
        show_cols = [c for c in ["Time", "Lap", "Category", "Flag", "Scope", "Message"] if c in filtered.columns]
        st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True, height=380)
    else:
        st.info("No hay mensajes de Dirección de Carrera registrados para esta sesión.")
