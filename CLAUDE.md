# CLAUDE.md: convenciones del proyecto

Proyecto de aprendizaje de agentes de IA. La especificación es
`requerimientos-qa-historias.pdf`. Si algo no está claro en ella, **pregunta en vez de suponer**.

## Principio central

**Los agentes deciden; el código ejecuta los efectos.**

- Hay dos agentes: el estructurador (`agents/structurer.py`) y el de QA (`agents/qa.py`). El de QA
  es además el **orquestador** (fase 5, aprobado el 2026-12-03): decide cuándo pedir a un
  especialista (`agents/specialists.py`) que vuelva a la fuente original (`analyze_screen`:
  captura con un modelo de visión; `listen_clip`: re-transcribe un tramo de audio) y con qué
  modelo. Los especialistas responden **una vez** (sin ciclos) y son de solo lectura.
- El orquestador elige modelos **solo del catálogo** `QA_CATALOGO_MODELOS` (`agents/model_catalog.py`);
  el código pone los límites que el modelo no puede saltarse: permisos (`QA_PERMITIR_CAPTURAS`,
  `QA_PERMITIR_AUDIO`, apagados por defecto) y presupuesto por pregunta
  (`QA_MAX_CONSULTAS_ESPECIALISTAS`, `QA_MAX_USD_ESPECIALISTAS`). Un error de especialista vuelve
  al agente como dato (para que cambie de modelo o responda con lo que tiene), no rompe la conversación.
- El analista visual recibe **solo la imagen y la pregunta**, nunca la descripción guardada de esa
  pantalla: con ella confirmaba un dígito mal leído en vez de leer la imagen.
- Los archivos de la reunión llegan a los especialistas por el protocolo `MeetingMedia`
  (implementado en `pipeline.LocalMeetingMedia`, que nunca lee fuera de la carpeta de la reunión).
- Solo el de QA es agéntico: `qa.build_agent` arma `create_agent` de LangChain + los 7
  componentes (Goal, Sense, Reason, Plan, Act, Memory, Coordinate) como middlewares en
  `agents/qa_components.py`. El orden de la lista de middlewares importa (los `before_agent`
  corren en orden; en `wrap_model_call` el primero envuelve a los demás). El planificador es un
  componente del agente de QA, **no un tercer agente**. El estructurador es una cadena LangChain
  simple (una llamada + reintentos), sin grafo.
- Coordinate es por estigmergia: el agente de QA **lee** las marcas que el pipeline dejó en la base
  (`repositories.environment_marks`). No hay mensajes entre agentes ni A2A.
- Los agentes solo devuelven datos (modelos Pydantic). Ninguno escribe en disco ni en la base.
- Las herramientas del agente de QA (`agents/qa_tools.py`) son `@tool` con `args_schema`
  Pydantic v2, de solo lectura, y corren en `SET TRANSACTION READ ONLY`. Nunca darle al agente una
  herramienta que escriba.
- El agente de QA emite eventos (`TextEvent`, `ToolEvent`, `EndEvent`); quien guarda la
  conversación es la API (`api/app.py`).
- Memoria de corto plazo = los `messages` de la conversación (`qa_conversations`): la API los carga
  y se los pasa al agente en cada pregunta; la web permite retomar una anterior
  (`GET /conversations`). `Memory` solo reenvía preguntas y respuestas de turnos pasados, no
  resultados de herramientas. No hay memoria de largo plazo entre conversaciones.
- Las herramientas reciben una fábrica de conexiones (`ConnectionFactory`): la API y la CLI prestan la
  suya con `nullcontext(conexion)`; `langgraph dev` abre una por llamada.
- El orden del pipeline está fijo en `pipeline.py`: el pipeline **no** tiene orquestador. Orquestar es
  solo cosa del agente de QA al responder.
- Los agentes dependen de `BaseChatModel` (LangChain), nunca del SDK de un proveedor. El modelo
  real se construye solo en `agents/client.py: create_chat_model` (OpenRouter vía `ChatOpenAI`).
  En pruebas unitarias se usa `tests/unit/fake_clients.py: ScriptedModel`.
- El tope de rondas del agente de QA (`QA_MAX_RONDAS_QA`) y los reintentos (`QA_MAX_INTENTOS_*`,
  `QA_MAX_REINTENTOS_LLM`) los decide el código, no el modelo.
- Los prompts viven en `agents/prompts/*.md`. **Nunca** usar en un prompt ejemplos tomados de
  `fixtures/`, del apéndice A ni del apéndice B: los criterios de las fases 3 y 5 se miden con esa
  reunión. Una prueba revisa todos los `.md` de esa carpeta.
- Toda salida de un modelo se valida con Pydantic y con `domain/validation.py` antes de usarse.
  Un registro inválido se rechaza y se reporta; nunca se corrige en silencio.

## Capas y dependencias

```
domain/  ←  ingestion/, preprocessing/, agents/, persistence/  ←  pipeline.py  ←  cli.py, api/
```

- `domain/` no importa nada del resto del proyecto ni de servicios externos.
- Solo `ingestion/` habla con servicios externos de reuniones (Google y `web-videos`, en
  `ingestion/web_videos.py`). Solo `ingestion/` habla con Google. Los modelos de la Meet API viven en `ingestion/meet_models.py`,
  y `preprocessing/timeline.py` es el único que los traduce al dominio.
- Las funciones de tiempo (`seconds_to_time`, `time_to_seconds`) viven en `domain/models.py`.
- El pipeline recibe una `MeetingSource` (simulada o Meet) y no sabe cuál es.
- Solo `persistence/` escribe en Postgres. SQL a mano con psycopg 3, sin ORM; migraciones como
  `persistence/migrations/NNN_nombre.sql` (nunca editar una ya aplicada: agregar otra).
- La 003 renombra tablas y columnas al inglés y traduce los datos guardados. La tabla de control
  (`migraciones_aplicadas` → `applied_migrations`) la renombra `db.py` antes de aplicar nada.
- La 004 agrega búsqueda por palabras exactas a `chunks` (texto completo `simple` + trigramas).
  `repositories.search` es híbrida: fusiona por rango la lista semántica y la exacta (RRF).
  Toda extensión nueva se crea en `public`: las pruebas comparten la base (esquema `pruebas`)
  y un `CREATE EXTENSION` desde ahí la dejaría invisible para los datos de desarrollo.
- Los comandos que abren la base (`qa serve`, `qa migrar`, `qa guardar`, `qa run`, `qa ask`)
  **aplican las migraciones pendientes**. La 002 borra los fragmentos (384 → 1024 dimensiones):
  avisar antes de correr algo así contra la base de desarrollo; después hay que `qa guardar` cada
  reunión.
- Postgres de desarrollo: local por `localhost` con el usuario de `QA_DATABASE_URL`, que **no** puede
  crear bases ni entrar a la base `postgres` (pg_hba.conf), pero sí crear esquemas en la suya.
- Conexiones **siempre** con `persistence/db.py: connect()` (autocommit) y escrituras dentro de
  `with conexion.transaction():`. Sin autocommit todo se deshace al cerrar (bug ya visto).
- `qa estructurar` deja `structure.json` en disco; `qa guardar` lo lee. El agente no escribe:
  lo hace el pipeline.
- Entre capas se pasan modelos Pydantic, **nunca diccionarios sueltos**.
- Los contratos de `domain/models.py` siguen la estructura de la sección 6, con los nombres
  traducidos al inglés (aprobado). Cambiar su estructura requiere explicarlo y tener aprobación antes.
- Los contratos del dominio heredan de `Contract` (`extra="forbid"`): un campo fuera del contrato es un error.
- La estructura de carpetas sigue la sección 8. Archivos nuevos fuera de ella se justifican antes.
  Aprobado hasta ahora: `ingestion/meet_models.py`, `fixtures/.../participants.json`, `logs.py`,
  `langgraph.json`, `agents/qa_components.py`, `agents/prompts/planner.md` y
  `scripts/` (ganchos de Graphify: `setup_hooks.sh` y `hooks/post-merge`; `migrate_data_folder.py`, que
  convierte una carpeta `datos/` del formato en español al de `data/`) y, para transcribir
  los MP4: `preprocessing/audio.py`, `preprocessing/transcription.py`,
  `preprocessing/local_transcription.py`, `preprocessing/api_transcription.py` e
  `ingestion/web_videos.py`; para hablantes y pantalla:
  `preprocessing/speakers.py` y `preprocessing/screen_ocr.py`; para orquestador y visión (fases 3 y 5):
  `agents/model_catalog.py`, `agents/specialists.py`, `agents/prompts/visual_analyst.md`,
  `agents/prompts/screen_reader.md` y `preprocessing/vision_describer.py`.
- La web vive en `frontend/` (aprobado): React + TypeScript + Tailwind v4 + Radix UI, con Vite y
  pnpm. `pnpm build` la compila en `web/`, que `qa serve` sirve; ese build **sí** va a git para que
  la API funcione sin Node (nunca editar `web/` a mano). Tema claro (blanco, botones azules) u
  oscuro (gris oscuro, botones y selección de texto en naranja `orange-600`): los colores salen de
  las variables de `src/index.css`. En pantallas angostas (< 1024 px) los paneles laterales empiezan
  cerrados y se abren encima del chat.
- Los nombres de archivo de una reunión (`ARCHIVO_*`) viven en `ingestion/base.py`; el pipeline
  nunca importa de `ingestion/simulated.py` ni de `ingestion/meet.py`.
- El estado por reunión (`data/meetings/<id>/state.json`, `MeetingState` en `pipeline.py`)
  registra huellas de archivos y pasos terminados; cada paso nuevo lo actualiza.

## Reuniones y grabaciones

- **Cada grabación es una reunión.** Una llamada de Meet con varias grabaciones produce
  varias reuniones: la primera conserva el ID de la llamada, las demás `<id>-rec-<n>`
  (`ingestion/base.py: split_by_recording`).
- Todos los tiempos `hh:mm:ss` se miden **desde el inicio de la grabación**, para que el
  minuto citado coincida con el minuto del video.
- La voz sale del transcript de Meet si trae entradas; si no, y hay `video.mp4`, se transcribe el
  audio (`pipeline._eventos_voz`, hablante `Desconocido`) y queda en `transcription.json`, que se
  reutiliza mientras no cambien el video ni el modelo principal. `QA_TRANSCRIPTOR=api` usa
  OpenRouter (`api_transcription.py`: modelo principal y de respaldo por bloque, frases armadas
  con los tiempos por palabra); `local`, faster-whisper. El transcriptor real se construye solo en
  `cli.py: create_transcriber`; en pruebas se reemplaza `pipeline.prepare_audio` y se usa un
  `Transcriber` falso.
- Video sin `frames.json` ni extractor ya no es error: la línea de tiempo queda sin pantalla.
- Pantalla con visión (fase 3): con `QA_PERMITIR_CAPTURAS=true` y `QA_MODELO_VISION`, cada captura se
  describe con un modelo de visión (`vision_describer.py`); el OCR sigue debajo como **evidencia de
  IDs** (un ID del modelo cuenta solo si el OCR también lo leyó) y como respaldo si el modelo falla.
  Caché por imagen en `vision_cache.json`. `preprocessing/` no importa `agents/`: el adaptador del
  modelo (`cli.image_reader`) se arma en la CLI. Si cambia el lector, `screens.json` se rehace
  describiendo las capturas ya extraídas (no se vuelve a extraer).
- Reuniones de web-videos: ID `vid-<sha256[:12]>` del contenido (`ingestion/web_videos.py`), título
  = nombre del archivo (`Timeline.meeting_title`). Hablantes por OCR del panel de Meet
  (`preprocessing/speakers.py`) y pantalla por OCR (`preprocessing/screen_ocr.py`), en local;
  la descripción de pantalla oculta secretos y correos porque la línea de tiempo sale al proveedor.
- IDs de historia: Azure DevOps (`172301`) o `HU-n` (`STORY_ID_PATTERN`). Para buscarlos en texto
  libre usar `domain/models.py: find_story_ids` (exige contexto: "historia 172301"). Regla 2
  (`validation.id_evidence`): voz, pantalla o título; sin evidencia, solo un ID del catálogo de
  historias conocidas, y siempre en revisión.

## Configuración (RNF-02, RNF-03)

- Todo sale de variables de entorno con prefijo `QA_` vía `config.py` (pydantic-settings).
- **Ningún nombre de modelo de IA ni llave en el código**, tampoco como valor por defecto.
  Usar `Settings.require("field")` en el punto donde se necesita.
- **Privacidad (decisión del equipo, 2026-12-04):** toda llamada a OpenRouter (chat, visión,
  especialistas, embeddings y transcripción) lleva `provider: {"data_collection": "deny"}`
  (`config.PRIVATE_PROVIDER`): solo proveedores que no guardan ni entrenan con los datos; si
  ninguno sirve el modelo, la llamada falla. Los modelos `:free` se rechazan al leer el `.env` y
  el catálogo (`config.reject_free_model`). No es configurable a propósito.
- Cada variable nueva se agrega a `.env.example` (hay una prueba que lo verifica).
- Excepción al prefijo: `LANGSMITH_*` las lee el SDK de LangSmith. `config.py: enable_tracing()` las
  copia del `.env` al entorno; las pruebas las apagan (`LANGSMITH_TRACING=false`).
- Embeddings remotos (OpenRouter, `persistence/embeddings.py: RemoteEmbeddings`, misma llave que
  el chat). `QA_DIMS_EMBEDDINGS` debe coincidir con la columna `vector(N)` de la migración vigente.
  Lo que se indexa usa `generate` (`input_type=document`) y lo que se busca, `generate_query`
  (`input_type=query`): Perplexity lo exige y responde 400 sin él. Un texto que supera
  `QA_MAX_TOKENS_EMBEDDINGS` se rechaza, nunca se trunca.
- `ChatOpenAI` renombra `max_tokens` a `max_completion_tokens`; por eso `max_tokens` va en
  `extra_body`. En streaming, LangChain descarta el costo en USD de OpenRouter y, con salida
  estructurada, también los tokens; `client.OpenRouterChat` los recupera del último trozo y
  `single_name` limpia el nombre del modelo que LangChain concatena trozo a trozo.

## Modo simulado primero

- Los fixtures tienen exactamente la forma de las respuestas reales de la API.
- No tocar la API de Google hasta la fase 6.
- Datos reales (videos, frames, transcripts) nunca entran a git (RNF-08): van en `data/`.

## Estilo de código

- Python 3.12, `uv` para dependencias. Nunca `pip install` directo.
- **El código se escribe en inglés** (regla del equipo, buena práctica): nombres de variables,
  funciones, clases, módulos, carpetas y archivos; comentarios y docstrings; nombres de pruebas;
  campos de los contratos y del JSON que intercambian las capas; tablas y columnas de Postgres;
  nombres de ramas de git (`feat/mp4-processing`, no `feat/procesamiento-mp4`).
- **En español solo lo que ve o usa la persona**: mensajes de la CLI y de errores, textos de la
  web y su ruta en la barra (`#/historias/<id>`), el texto de los logs, los comandos y opciones de
  la CLI (`qa preprocesar --reunion`), los valores de `QA_MODO`/`--modo` y las variables
  `QA_*`. La API (rutas, eventos del chat, JSON) va en inglés. Los campos de `config.py` van en inglés y se mapean a su `QA_*` con alias.
- `web-videos/` es otro servicio y no se rige por esta regla.
- Mientras dura la migración (rama `refactor/code-in-english`) conviven los dos idiomas; el
  código nuevo se escribe ya en inglés.
- Comentar el *porqué* de las decisiones de arquitectura, no el *qué* evidente.
- Tipos completos; mypy en modo estricto debe pasar.
- Logs: `log = logging.getLogger(__name__)` y el procesamiento de una reunión dentro de
  `with meeting_context(id):` (de `logs.py`), así cada línea JSON lleva el `meeting_id` (RNF-04).
  Las claves del JSON de log van en inglés (`at`, `level`, `message`…); el texto del mensaje, en español.
  Logs a stderr y, salvo `QA_ARCHIVO_LOG=` vacía, a `data/logs/qa-<comando>.log` (rotación diaria UTC,
  fuera de git como todo `data/`); la salida para la persona, a stdout. Los `extra=` no llevan texto de la
  reunión, prompts ni llaves.
- Registrar los tokens de cada llamada a modelos por reunión (RNF-09): `UsageRecorder` se pasa
  como *callback* **por invocación**, nunca fijo en el modelo (que se comparte entre peticiones).

## Pruebas

- pytest para cada requerimiento implementado. Nombres de prueba descriptivos en inglés.
- `tests/unit/`: sin red, sin base de datos real, sin modelos reales. `tests/conftest.py` anula
  `QA_DATABASE_URL` y la llave en todas las pruebas para que nada toque recursos reales por accidente.
- Pruebas `@pytest.mark.db`: Postgres real de `QA_DATABASE_URL`, en el **esquema `pruebas`**
  (`search_path=pruebas,public`), vaciado antes de cada prueba con
  `tests/integration/conftest.py: reiniciar_esquema_de_pruebas`. **Nunca** borrar ni recrear el
  esquema `public` (son los datos de desarrollo). Se saltan si Postgres no responde. Verificar lo
  escrito **desde otra conexión**.
- Las pruebas de integración leen la llave con `tests.conftest.LLAVE_CONFIGURADA` (la fixture global
  la anula en el entorno).
- Dobles de prueba: `tests/unit/fake_clients.py` (`ScriptedModel`), `fake_embeddings.py`,
  `reference_output.py`. `ScriptedModel` responde el guion en orden; la llamada del planificador
  no consume el guion (responde `plan`). Con un modelo guionado, usar `max_reintentos_llm=0`: un
  reintento pediría una respuesta que el guion no tiene. En unitarias del agente, inyectar
  `marks_reader` en vez de tocar la base.
- `tests/integration/`: marcadas con `@pytest.mark.integration`; no corren por defecto (RNF-06).
  Ojo: `-m db` reemplaza el filtro por defecto y **también** corre las que gastan tokens; para solo
  Postgres usar `-m "db and not integration"`.
- Cobertura mínima de 80 % en validación, línea de tiempo y herramientas de QA (RNF-05).

## Comandos

```bash
uv sync
uv run qa ingest --modo simulado --reunion sim-2611
uv run qa videos                           # videos de web-videos y su ID de reunión
uv run qa ingest --modo web-videos --reunion <id>
uv run qa preprocesar --reunion sim-2611
uv run qa preprocesar --reunion <id> --forzar   # rehace transcripción, hablantes y pantallas
uv run qa estructurar --reunion sim-2611   # llama al modelo; deja structure.json en disco
uv run qa guardar --reunion sim-2611       # a Postgres
uv run qa run --modo simulado --reunion sim-2611
uv run qa serve                            # web + API en http://127.0.0.1:8000
uv run qa ask "pregunta"
cd frontend && pnpm install && pnpm build   # recompila la web en web/ (tras cambiar frontend/)
cd frontend && pnpm dev                     # web en caliente en :5173 contra `qa serve` (:8000)
uv run langgraph dev                       # Studio para depurar el agente de QA (langgraph.json)
uv run pytest                              # unitarias + Postgres (si responde); sin tokens
uv run pytest -m "db and not integration"  # solo Postgres (esquema pruebas)
uv run pytest -m integration               # modelos reales (gasta tokens)
uv run ruff format . && uv run ruff check .
uv run mypy
docker compose up -d                       # Postgres + pgvector (alternativa al Postgres local)
```

Antes de dar por terminada una tarea: `ruff format`, `ruff check`, `mypy` y `pytest` en verde.

## Forma de trabajar

- Una fase a la vez, en el orden de la sección 9. No avanzar sin confirmación del usuario.
- Antes de cada fase: listar los archivos a crear y por qué.
- Al terminar cada fase: qué se hizo, decisiones y motivo, cómo correrlo, resultado de pruebas y preguntas.
- Commits pequeños y frecuentes con mensajes en español en formato convencional
  (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), indicando la fase o el requerimiento (RF-xx).
