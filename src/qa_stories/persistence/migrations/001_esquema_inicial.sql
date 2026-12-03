-- Esquema de la sección 7 de la especificación.
-- Notas de este proyecto:
--   * reuniones.id es el ID corto de la reunión (una por grabación), por ejemplo
--     "sim-2611" o "abc-rec-2". El nombre completo de la llamada de Meet queda en
--     datos/reuniones/<id>/conference_record.json.
--   * vector(384) corresponde al modelo de embeddings por defecto
--     (paraphrase-multilingual-MiniLM-L12-v2). Cambiar a un modelo de otra
--     dimensión exige una migración nueva.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE reuniones (
    id              text PRIMARY KEY,
    fecha           date NOT NULL,
    participantes   text[] NOT NULL,
    ruta_video      text,
    ruta_transcript text,
    procesada_en    timestamptz
);

CREATE TABLE historias (
    id      text PRIMARY KEY,           -- HU-20
    titulo  text NOT NULL
);

CREATE TABLE registros_historia (
    historia_id text REFERENCES historias(id),
    reunion_id  text REFERENCES reuniones(id) ON DELETE CASCADE,
    datos       jsonb NOT NULL,          -- RegistroDeHistoria completo
    revision    boolean NOT NULL DEFAULT false,
    PRIMARY KEY (historia_id, reunion_id)
);

CREATE TABLE eventos (
    reunion_id  text REFERENCES reuniones(id) ON DELETE CASCADE,
    t           interval NOT NULL,
    tipo        text NOT NULL,           -- voz | pantalla
    datos       jsonb NOT NULL
);

CREATE TABLE fragmentos (
    id               uuid PRIMARY KEY,
    reunion_id       text REFERENCES reuniones(id) ON DELETE CASCADE,
    historia_id      text REFERENCES historias(id),   -- NULL si no se asignó
    tipo             text NOT NULL,                   -- voz | pantalla | registro
    minuto_inicio    interval,
    minuto_fin       interval,
    texto            text NOT NULL,
    embedding        vector(384),
    modelo_embedding text NOT NULL
);
CREATE INDEX ON fragmentos USING hnsw (embedding vector_cosine_ops);

CREATE TABLE conversaciones_qa (
    id          uuid PRIMARY KEY,
    creada_en   timestamptz NOT NULL DEFAULT now(),
    mensajes    jsonb NOT NULL           -- [{rol, texto, herramientas, en}]
);
