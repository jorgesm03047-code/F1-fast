# PITWALL // F1 3D Race Replay & Telemetry Workstation

Estación de telemetría y **replay 3D en tiempo real** de Fórmula 1 en Python nativo (**PySide6 + OpenGL + PyQtGraph**), sin navegador, impulsada por [FastF1](https://github.com/theOehrly/Fast-F1).

## Funcionalidades principales
- **3D REPLAY (OpenGL en tiempo real a 60 FPS):** circuito 3D con elevación real (`X, Y, Z`), malla de asfalto, bordes luminosos, línea de meta y los 20 monoplazas moviéndose con sus colores oficiales y estela de velocidad.
- **3 modos de cámara:** `ORBIT` (3D libre), `TOP` (aérea) y `FOLLOW` (sigue en 3D al piloto que elijas).
- **Live Timing Tower & Telemetry HUD:** torre de tiempos en vivo (posición, piloto, compuesto Pirelli, velocidad y vuelta) + HUD en tiempo real (velocímetro, marcha, barras de acelerador/freno y DRS) sincronizado con controles `PLAY/PAUSE` (`Space`), scrubber y velocidades `1x`–`50x`.
- **TELEMETRY:** comparación instantánea Head-to-Head precargada (Delta, Velocidad con curvas, Acelerador/Freno y Marchas).
- **STRATEGY & RACE CONTROL:** stints de neumáticos Pirelli, evolución de posiciones, clima y log filtrable de Dirección de Carrera.

## Uso

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_app.sh
```
