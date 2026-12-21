# 🏎️ F1 Pit Wall Studio

Aplicación gráfica interactiva en Python (**Streamlit + Plotly**) impulsada por [FastF1](https://github.com/theOehrly/Fast-F1) para análisis real de Fórmula 1.

## Funcionalidades

- **🏁 Resultados y Carrera:** tabla oficial de clasificación, brechas a la vuelta más rápida y evolución de posiciones vuelta a vuelta.
- **📈 Telemetría Head-to-Head:** comparación de 2 pilotos con 5 canales sincronizados (Delta de tiempo, Velocidad con curvas del circuito, Acelerador/Freno, Marcha y RPM).
- **🗺️ Mapa del Circuito:** trazado real rotado coloreado por velocidad/marcha/acelerador y mapa de dominancia por mini-sectores entre 2 pilotos.
- **🛞 Estrategia y Ritmo:** diagrama de stints con colores oficiales Pirelli, distribución de ritmo limpio y evolución vuelta a vuelta.
- **🌦️ Clima y Dirección de Carrera:** temperatura de pista/ambiente, lluvia, humedad, viento y registro filtrable de *Race Control*.

## Instalación y uso

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_app.sh
```

La app se abrirá en `http://localhost:8501`.
