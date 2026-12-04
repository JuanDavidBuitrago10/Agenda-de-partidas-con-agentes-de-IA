-- Exact-word search over chunks, next to the semantic one (phase 4).
--
-- Embeddings are good at meaning and bad at exact strings: a question about
-- "GET /Itinerary/GetUpcommingTrip", "172301" or "x-net-application-id" did not
-- find the screen that showed it. Two indexes cover that:
--
-- - Full text with the 'simple' configuration: no stemming and no stop-word
--   list, so identifiers, field names and English words on screen stay as they
--   are. Spanish stemming would mangle them, and meaning is already covered by
--   the embeddings.
-- - Trigrams (pg_trgm) for fragments of identifiers and OCR typos: "GetUpcomming"
--   inside "/Itinerary/GetUpcommingTrip" is one token for full text, but trigrams
--   still match it.
--
-- pg_trgm is a trusted extension: the database owner can create it without
-- superuser rights.
--
-- It goes in public on purpose. Extensions are per database, not per schema: the
-- tests run in schema "pruebas" (search_path pruebas,public) of the same database,
-- so a bare CREATE EXTENSION there installs it in "pruebas", and IF NOT EXISTS then
-- skips it for public, where the development data cannot see it. public is on
-- both search paths, so both can use it from there.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension
               WHERE extname = 'pg_trgm' AND extnamespace <> 'public'::regnamespace) THEN
        ALTER EXTENSION pg_trgm SET SCHEMA public;
    END IF;
END
$$;
CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA public;

ALTER TABLE chunks
    ADD COLUMN text_search tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED;

CREATE INDEX chunks_text_search_idx ON chunks USING gin (text_search);
CREATE INDEX chunks_text_trgm_idx ON chunks USING gin (text gin_trgm_ops);
