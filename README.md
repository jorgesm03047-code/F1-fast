# 🏎️ F1 Pit Wall Studio (Native Desktop)

Aplicación gráfica **100% local de escritorio** en Python (**PySide6 + PyQtGraph**) sin navegador, impulsada por [FastF1](https://github.com/theOehrly/Fast-F1).

## Por qué esta arquitectura
- **Ventana nativa (Qt6)** sin navegador ni recargas web.
- **Carga en dos fases en hilos de fondo (`QThread`):** muestra resultados, estrategia, posiciones y clima en pocos segundos sin congelar la interfaz, mientras descarga telemetría en segundo plano.
- **Gráficas interactivas a 60 FPS (`PyQtGraph`):** zoom y paneo instantáneo sincronizado entre canales de telemetría.
- **Caché local automático** en `.fastf1_cache/`.

## Módulos reales incluidos
1. **🏁 Resultados y Carrera:** tabla oficial + evolución de posiciones vuelta a vuelta.
2. **📈 Telemetría Head-to-Head:** 4 canales sincronizados (Delta de tiempo, Velocidad con curvas, Acelerador/Freno y Marcha).
3. **🗺️ Mapa del Circuito:** trazado real rotado con dominancia por mini-sectores (2 pilotos) o mapa de velocidad/marcha/acelerador (1 piloto).
4. **🛞 Estrategia de Neumáticos:** línea de stints con colores oficiales Pirelli.
5. **🌦️ Clima y Dirección de Carrera:** temperaturas de pista/ambiente, lluvia, humedad, viento y log filtrable de *Race Control*.

## Instalación y ejecución

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_app.sh
```
