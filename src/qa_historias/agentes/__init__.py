"""Agentes: las únicas piezas que deciden con un modelo de lenguaje.

Regla de este paquete: **los agentes solo devuelven datos**. No escriben en
disco ni en la base, y no llaman a la persistencia. Quien los llama (el
pipeline) valida lo que devuelven y ejecuta los efectos.

- ``cliente.py``: envoltorio del SDK del modelo (OpenRouter). Registra tokens.
- ``estructurador.py``: agente 1, separa la reunión por historia de usuario.
- ``qa.py`` y ``herramientas_qa.py``: agente 2 (fase 5), con herramientas de
  solo lectura.
"""
