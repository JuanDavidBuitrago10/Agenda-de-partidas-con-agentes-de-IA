"""QA de historias de usuario desde Google Meet con agentes de IA.

Mapa de capas (ver CLAUDE.md):

- dominio/          contratos de datos y reglas de negocio. No depende de nada externo.
- ingesta/          obtiene la reunión (fixtures o Meet REST API). Único lugar que sabe de Google.
- preprocesamiento/ frames, visión y línea de tiempo.
- agentes/          los dos agentes. Deciden y devuelven datos; nunca escriben.
- persistencia/     Postgres + pgvector. Único lugar que escribe en la base.
- pipeline.py       orden fijo de los pasos. No hay agente orquestador.
"""
