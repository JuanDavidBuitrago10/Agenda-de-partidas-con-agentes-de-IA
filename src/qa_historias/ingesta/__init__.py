"""Ingesta: obtiene grabación, transcript y metadatos de una reunión.

Es la única capa que sabe que existe Google. Expone la interfaz
``FuenteDeReunion`` (base.py, fase 1) con dos implementaciones: simulada
(fixtures) y Meet (API real, fase 6). El resto del pipeline no sabe cuál se usó.
"""
