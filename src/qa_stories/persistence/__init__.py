"""Persistencia: Postgres + pgvector (RF-09). Único paquete que escribe en la base.

- ``db.py``: conexión (psycopg 3) y migraciones (archivos ``.sql`` numerados).
- ``embeddings.py``: genera los vectores de los fragmentos.
- ``repositorios.py``: guardar una reunión completa y buscar fragmentos.

Sin ORM a propósito: el SQL está a la vista, que es más fácil de seguir en un
proyecto de aprendizaje.
"""
