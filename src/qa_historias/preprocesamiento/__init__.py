"""Preprocesamiento: frames, visión y línea de tiempo (RF-04 a RF-06).

- ``frames.py``: interfaz para extraer frames del video en cambios de escena.
- ``vision.py``: interfaz para describir cada frame con un modelo multimodal.
- ``linea_tiempo.py``: une voz y pantalla en una ``LineaDeTiempo``. Es código
  puro: recibe datos y devuelve datos, sin leer ni escribir archivos.

Las implementaciones reales de frames (ffmpeg) y visión llegan en la fase 6.
En modo simulado la reunión ya trae ``frames.json`` y no se necesitan.
"""
