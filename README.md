# QA de historias de usuario desde Google Meet

Al terminar una reunión de Meet donde se revisan historias de usuario con pantalla
compartida, el sistema descarga la grabación y el transcript, organiza lo dicho y
lo mostrado por historia de usuario, y ofrece un chat para que QA consulte cada
historia con citas al minuto exacto.

Es también un proyecto de aprendizaje: el código separa lo que **decide un modelo
de lenguaje** (dos agentes) de lo que **ejecuta código determinista** (todo lo demás).

La especificación completa está en [`requerimientos-qa-historias.pdf`](requerimientos-qa-historias.pdf).
Las convenciones de código están en [`CLAUDE.md`](CLAUDE.md).

## Arquitectura en una línea

```
Fuente (fixtures | Meet API) → Ingesta → Preprocesamiento → Agente estructurador → Validación → Postgres/pgvector ← Agente de QA ← Web
```

El orden de los pasos está fijo en `pipeline.py`. No hay agente orquestador, y
ningún agente escribe en disco ni en la base.

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala Python 3.12 por su cuenta)
- Docker con Compose (para Postgres + pgvector, desde la fase 4)
- ffmpeg (solo para el modo real, fase 6)

## Puesta en marcha

```bash
uv sync                      # crea .venv con Python 3.12 y las dependencias
cp .env.example .env         # luego ajusta los valores
uv run pytest                # unitarias + Postgres si está arriba (las de modelos reales no corren por defecto)
docker compose up -d         # Postgres + pgvector
```

## Uso

```bash
uv run qa ingest --modo simulado --reunion sim-2611
# Reunión sim-2611: 5 archivo(s) escrito(s) en datos/reuniones/sim-2611: ...
uv run qa ingest --modo simulado --reunion sim-2611
# Reunión sim-2611: sin cambios, ya estaba ingerida en datos/reuniones/sim-2611.
uv run qa preprocesar --reunion sim-2611
# Línea de tiempo de sim-2611 guardada: 40 eventos (30 de voz, 10 de pantalla) en ...
```

```bash
uv run qa estructurar --reunion sim-2611 > resultado.json
# stdout: el resultado validado en JSON; también queda en datos/reuniones/<id>/estructura.json
#         (en disco, no en la base)
# stderr: resumen legible, por ejemplo:
# HU-18: Recuperar contraseña (00:00:42-00:04:30, 00:09:05-00:10:20)
# Sin asignar 00:15:20-00:17:30: ...
```

Base de datos (Postgres + pgvector):

```bash
docker compose up -d
uv run qa migrar                          # aplica migraciones pendientes (también lo hacen los demás comandos)
uv run qa guardar --reunion sim-2611      # lee linea_tiempo.json y estructura.json; no llama al modelo
uv run qa run --modo simulado --reunion sim-2611   # todo de punta a punta
```

Reprocesar una reunión reemplaza sus registros, eventos y fragmentos en una sola
transacción. Los embeddings son remotos (OpenRouter, `QA_MODELO_EMBEDDINGS`, misma
llave que los modelos de chat) y la columna es `vector(1024)` (`QA_DIMS_EMBEDDINGS`).
La migración 002 borró los fragmentos de 384 dimensiones: después de aplicarla, corre
`qa guardar` de nuevo en cada reunión.

`qa estructurar` necesita `QA_OPENROUTER_API_KEY` y `QA_MODELO_ESTRUCTURADOR` en `.env`.
Si la respuesta no es JSON, se reintenta mostrando el error al modelo hasta
`QA_MAX_INTENTOS_ESTRUCTURADOR` veces; los fallos transitorios del proveedor se
reintentan aparte (`QA_MAX_REINTENTOS_LLM`).
Con `anthropic/claude-sonnet-5.5`, sim-2611 cuesta unos 11 500 tokens (≈ USD 0,06) por
ejecución; cada llamada deja una línea de log con tokens y costo.

**Una llamada con varias grabaciones** produce una reunión por grabación: la
primera conserva el ID de la llamada y las demás se llaman `<id>-rec-2`,
`<id>-rec-3`, … Todos los minutos se miden desde el inicio de cada grabación,
así que coinciden con el minuto del video.

Los logs salen en JSON por stderr (una línea por evento, con `reunion_id`); el
resumen para la persona sale por stdout. Para ver solo el resumen:
`uv run qa ingest ... 2>/dev/null`.

Cada reunión ingerida tiene `datos/reuniones/<id>/estado.json` con la huella
(SHA-256) de cada archivo y la fecha de cada paso terminado. Es lo que permite
que una segunda ingesta no cambie nada (RF-03).

## Web y agente de QA

```bash
uv run qa serve                                   # http://127.0.0.1:8000  (API en /docs)
uv run qa ask "¿Cuál es el límite de filas del CSV?"
```

La web lista las historias, muestra el historial de cada una por reunión (con los
casos de prueba enlazados al minuto del video, si la reunión tiene video) y tiene
un chat con el agente de QA. Las conversaciones se guardan en la base; al recargar
la página se recupera la última, y el panel **Conversaciones** junto al chat lista las
anteriores para retomarlas (sus mensajes son el contexto que recibe el agente).

API (documentación interactiva en `/docs`):

| Método | Ruta | Qué devuelve |
|---|---|---|
| GET | `/historias` | Historias con sus reuniones y si alguna está en revisión |
| GET | `/historias/{id}` | Registros por reunión y capturas clave |
| GET | `/reuniones` | Reuniones procesadas |
| POST | `/chat` | Respuesta del agente en streaming (SSE): `conversacion`, `texto`, `herramienta`, `fin`, `error` |
| GET | `/conversaciones` | Conversaciones guardadas, la más reciente primero (`?limite=`, por defecto 50) |
| GET | `/conversaciones/{id}` | Conversación guardada, con las herramientas usadas en cada respuesta |

El agente de QA solo tiene herramientas de lectura (`listar_historias`,
`obtener_historia`, `buscar`, `ver_capturas`, cada una un `@tool` de LangChain con
argumentos Pydantic) y corren en transacciones `READ ONLY`. Cada pregunta cuesta
del orden de USD 0,02 a 0,05 con `anthropic/claude-sonnet-5.5`.

### Cómo está armado el agente de QA

Es el único agente del proyecto que necesita ser agéntico (el estructurador es una
sola llamada sin herramientas). Se arma con `create_agent` de LangChain, que produce
un grafo LangGraph, y los 7 componentes de un sistema agéntico como middlewares
(`agentes/componentes_qa.py`):

| Componente | Middleware | Qué hace |
|---|---|---|
| Goal | `Objetivo` | Fija la pregunta y cuándo está resuelta |
| Coordinate | `Coordinacion` | Lee las marcas que dejó el pipeline en la base (estigmergia, sin mensajes entre agentes) |
| Sense | `Percepcion` | Extrae IDs y pistas de la pregunta; resume lo que devolvieron las herramientas |
| Plan | `Planificacion` | El modelo propone qué consultar (salida estructurada Pydantic) |
| Reason | `Razonamiento` | Arma el prompt de cada ronda; en la ronda `QA_MAX_RONDAS_QA` quita las herramientas |
| Act | `Accion` | Ejecuta las herramientas y registra cada llamada |
| Memory | `Memoria` | Corto plazo: los mensajes de la conversación abierta (de turnos anteriores, solo preguntas y respuestas) |

### Depurar con LangGraph Studio y LangSmith

```bash
uv run langgraph dev        # abre Studio con el grafo "agente_qa" (langgraph.json)
```

Studio usa la base y los modelos de `.env`. Para trazas en LangSmith, pon
`LANGSMITH_TRACING=true` y `LANGSMITH_API_KEY` en `.env` (sirven para `qa ask`,
`qa serve`, `qa estructurar` y `langgraph dev`). Ojo: con trazas activas, las
preguntas y los transcripts salen hacia LangSmith; `LANGSMITH_HIDE_INPUTS=true` y
`LANGSMITH_HIDE_OUTPUTS=true` los ocultan.

## Subir videos (web-videos)

La web para subir videos `.mp4` y la API para descargarlos **no** son parte de
`qa_historias`: son un servicio aparte que vive en la carpeta
[`web-videos/`](web-videos/). Para saber cómo usarla, ponerla en marcha o exponerla
con ngrok, lee [`web-videos/README.md`](web-videos/README.md).

## Calidad

```bash
uv run ruff format .         # formato
uv run ruff check .          # lint
uv run mypy                  # tipos en modo estricto
uv run pytest -m integracion -s  # llaman a modelos reales (el LLM gasta tokens)
uv run pytest -m "db and not integracion"   # solo Postgres (esquema `pruebas`), sin gastar tokens
uv run pytest -m integracion -k apendice -s   # las 6 preguntas del apéndice B (modelo real)
```

## Estado por fases

| Fase | Entregable | Estado |
|---|---|---|
| 0. Base | Repositorio, config, modelos de dominio, docker compose, fixtures | ✅ |
| 1. Ingesta simulada | `FuenteDeReunion` simulada y `qa ingest` | ✅ |
| 2. Línea de tiempo | `linea_tiempo.py` | ✅ |
| 3. Estructurador | Agente, prompt, validación y `qa estructurar` | ✅ |
| 4. Persistencia | Migraciones, repositorios, embeddings y `qa guardar` | ✅ |
| 5. QA | Agente de QA, API y web | ✅ |
| 6. Google real | OAuth, Meet REST API, Drive, ffmpeg y visión | pendiente |
| 7. Automatización | Workspace Events API y Pub/Sub | pendiente |

## Fixtures

`fixtures/reuniones/sim-2611/` contiene la reunión de ejemplo del apéndice A con
la misma forma que las respuestas de la Meet REST API:

| Archivo | Respuesta de la API |
|---|---|
| `conference_record.json` | `conferenceRecords.get` |
| `participants.json` | `conferenceRecords.participants.list` (para saber quién habló) |
| `recordings.json` | `conferenceRecords.recordings.list` |
| `transcript_entries.json` | `conferenceRecords.transcripts.entries.list` |
| `frames.json` | No es de Google: es la salida de visión de RF-05 (`t`, `frame`, `descripcion`, `ids_visibles`) |

## Scopes de OAuth

Se documentarán en la fase 6 (RF-02).
