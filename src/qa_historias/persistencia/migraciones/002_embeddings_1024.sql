-- Embeddings remotos (OpenRouter) de 1024 dimensiones en lugar del modelo local de 384.
--
-- Un vector de 384 no se puede convertir a 1024, así que se borran los
-- fragmentos: son derivados (se regeneran con `qa guardar --reunion <id>`), y
-- los registros, eventos y reuniones no se tocan.
-- QA_DIMS_EMBEDDINGS debe valer 1024 mientras esta sea la migración vigente.

DROP INDEX IF EXISTS fragmentos_embedding_idx;
DELETE FROM fragmentos;
ALTER TABLE fragmentos ALTER COLUMN embedding TYPE vector(1024);
CREATE INDEX fragmentos_embedding_idx ON fragmentos USING hnsw (embedding vector_cosine_ops);
