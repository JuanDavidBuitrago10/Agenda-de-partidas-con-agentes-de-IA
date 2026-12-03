-- Team rule: code (including tables, columns and JSON keys) is written in English.
--
-- Renames every table and column of 001/002 and rewrites the data already stored
-- with the old names, so nobody has to reprocess their meetings:
--   * event and chunk types: voz/pantalla/registro -> voice/screen/record;
--   * jsonb keys of events, story records and QA conversations;
--   * conversation roles: usuario/asistente -> user/assistant.
-- The tracking table (migraciones_aplicadas) is renamed in db.py, not here:
-- it is the table that records this very migration.
-- Like every migration, it runs inside one transaction: all or nothing.

-- Renames the keys of a JSON object; keys missing from the mapping stay as they are.
CREATE FUNCTION pg_temp.rename_keys(obj jsonb, mapping jsonb) RETURNS jsonb
LANGUAGE sql IMMUTABLE AS $$
    SELECT coalesce(jsonb_object_agg(coalesce(mapping ->> key, key), value), '{}'::jsonb)
    FROM jsonb_each(obj)
$$;

-- Applies rename_keys to every object of a JSON array, keeping the order.
CREATE FUNCTION pg_temp.rename_keys_in_array(arr jsonb, mapping jsonb) RETURNS jsonb
LANGUAGE sql IMMUTABLE AS $$
    SELECT coalesce(jsonb_agg(pg_temp.rename_keys(item, mapping) ORDER BY position), '[]'::jsonb)
    FROM jsonb_array_elements(arr) WITH ORDINALITY AS a(item, position)
$$;

CREATE FUNCTION pg_temp.translate_type(value text) RETURNS text
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE value
        WHEN 'voz' THEN 'voice'
        WHEN 'pantalla' THEN 'screen'
        WHEN 'registro' THEN 'record'
        ELSE value
    END
$$;

-- One tool call stored in a conversation, with its arguments.
CREATE FUNCTION pg_temp.translate_tool(tool jsonb) RETURNS jsonb
LANGUAGE sql IMMUTABLE AS $$
    SELECT jsonb_set(
        renamed,
        '{arguments}',
        pg_temp.rename_keys(
            coalesce(renamed -> 'arguments', '{}'::jsonb),
            '{"texto": "text", "historia_id": "story_id", "reunion_id": "meeting_id",
              "tipo": "fragment_type"}'
        )
    )
    FROM (
        SELECT pg_temp.rename_keys(
            tool, '{"nombre": "name", "argumentos": "arguments", "resultados": "results"}'
        ) AS renamed
    ) AS t
$$;

-- One conversation message: keys, role and its tool calls.
CREATE FUNCTION pg_temp.translate_message(message jsonb) RETURNS jsonb
LANGUAGE sql IMMUTABLE AS $$
    SELECT renamed
        || jsonb_build_object(
            'tools',
            coalesce(
                (SELECT jsonb_agg(pg_temp.translate_tool(tool) ORDER BY position)
                 FROM jsonb_array_elements(coalesce(renamed -> 'tools', '[]'::jsonb))
                      WITH ORDINALITY AS a(tool, position)),
                '[]'::jsonb
            )
        )
        || CASE
            WHEN renamed ? 'role' THEN jsonb_build_object(
                'role',
                CASE renamed ->> 'role'
                    WHEN 'usuario' THEN 'user'
                    WHEN 'asistente' THEN 'assistant'
                    ELSE renamed ->> 'role'
                END
            )
            ELSE '{}'::jsonb
        END
    FROM (
        SELECT pg_temp.rename_keys(
            message, '{"rol": "role", "texto": "text", "herramientas": "tools", "en": "at"}'
        ) AS renamed
    ) AS m
$$;

-- --- Tables and columns ---------------------------------------------------------------

ALTER TABLE reuniones RENAME TO meetings;
ALTER TABLE meetings RENAME COLUMN fecha TO meeting_date;
ALTER TABLE meetings RENAME COLUMN participantes TO participants;
ALTER TABLE meetings RENAME COLUMN ruta_video TO video_path;
ALTER TABLE meetings RENAME COLUMN ruta_transcript TO transcript_path;
ALTER TABLE meetings RENAME COLUMN procesada_en TO processed_at;
ALTER TABLE meetings RENAME CONSTRAINT reuniones_pkey TO meetings_pkey;

ALTER TABLE historias RENAME TO stories;
ALTER TABLE stories RENAME COLUMN titulo TO title;
ALTER TABLE stories RENAME CONSTRAINT historias_pkey TO stories_pkey;

ALTER TABLE registros_historia RENAME TO story_records;
ALTER TABLE story_records RENAME COLUMN historia_id TO story_id;
ALTER TABLE story_records RENAME COLUMN reunion_id TO meeting_id;
ALTER TABLE story_records RENAME COLUMN datos TO data;
ALTER TABLE story_records RENAME COLUMN revision TO needs_review;
ALTER TABLE story_records RENAME CONSTRAINT registros_historia_pkey TO story_records_pkey;

ALTER TABLE eventos RENAME TO events;
ALTER TABLE events RENAME COLUMN reunion_id TO meeting_id;
ALTER TABLE events RENAME COLUMN tipo TO type;
ALTER TABLE events RENAME COLUMN datos TO data;

ALTER TABLE fragmentos RENAME TO chunks;
ALTER TABLE chunks RENAME COLUMN reunion_id TO meeting_id;
ALTER TABLE chunks RENAME COLUMN historia_id TO story_id;
ALTER TABLE chunks RENAME COLUMN tipo TO type;
ALTER TABLE chunks RENAME COLUMN minuto_inicio TO start_minute;
ALTER TABLE chunks RENAME COLUMN minuto_fin TO end_minute;
ALTER TABLE chunks RENAME COLUMN texto TO text;
ALTER TABLE chunks RENAME COLUMN modelo_embedding TO embedding_model;
ALTER TABLE chunks RENAME CONSTRAINT fragmentos_pkey TO chunks_pkey;
ALTER INDEX IF EXISTS fragmentos_embedding_idx RENAME TO chunks_embedding_idx;

ALTER TABLE conversaciones_qa RENAME TO qa_conversations;
ALTER TABLE qa_conversations RENAME COLUMN creada_en TO created_at;
ALTER TABLE qa_conversations RENAME COLUMN mensajes TO messages;
ALTER TABLE qa_conversations RENAME CONSTRAINT conversaciones_qa_pkey TO qa_conversations_pkey;

-- --- Stored data -----------------------------------------------------------------------

-- Paths are relative to QA_DIR_DATOS, whose meetings folder is now "meetings".
UPDATE meetings
SET video_path = regexp_replace(video_path, '^reuniones/', 'meetings/'),
    transcript_path = regexp_replace(transcript_path, '^reuniones/', 'meetings/');

UPDATE events SET type = pg_temp.translate_type(type);
UPDATE events
SET data = pg_temp.rename_keys(
    data,
    '{"tipo": "type", "hablante": "speaker", "texto": "text", "descripcion": "description",
      "ids_visibles": "visible_ids"}'
);
UPDATE events
SET data = jsonb_set(data, '{type}', to_jsonb(pg_temp.translate_type(data ->> 'type')))
WHERE data ? 'type';

UPDATE chunks SET type = pg_temp.translate_type(type);

UPDATE story_records
SET data = pg_temp.rename_keys(
    data,
    '{"historia_id": "story_id", "titulo": "title", "segmentos": "segments",
      "resumen": "summary", "comportamiento_esperado": "expected_behavior",
      "casos_de_prueba": "test_cases", "casos_borde": "edge_cases",
      "preguntas_abiertas": "open_questions", "capturas_clave": "key_screenshots",
      "confianza_id": "id_confidence", "motivo_confianza": "confidence_reason"}'
);
UPDATE story_records
SET data = jsonb_set(
    data, '{segments}',
    pg_temp.rename_keys_in_array(data -> 'segments', '{"inicio": "start", "fin": "end"}')
)
WHERE jsonb_typeof(data -> 'segments') = 'array';
UPDATE story_records
SET data = jsonb_set(
    data, '{test_cases}',
    pg_temp.rename_keys_in_array(
        data -> 'test_cases', '{"descripcion": "description", "minuto": "minute"}'
    )
)
WHERE jsonb_typeof(data -> 'test_cases') = 'array';

UPDATE qa_conversations
SET messages = coalesce(
    (SELECT jsonb_agg(pg_temp.translate_message(message) ORDER BY position)
     FROM jsonb_array_elements(messages) WITH ORDINALITY AS a(message, position)),
    '[]'::jsonb
);
