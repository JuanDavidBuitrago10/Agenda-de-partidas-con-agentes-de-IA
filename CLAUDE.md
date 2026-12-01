# CLAUDE.md: convenciones del proyecto

Proyecto de aprendizaje de agentes de IA. La especificación es
`requerimientos-qa-historias.pdf`. Si algo no está claro en ella, **pregunta en vez de suponer**.

## Principio central

**Los agentes deciden; el código ejecuta los efectos.**

- Hay exactamente dos agentes: el estructurador (`agentes/estructurador.py`) y el de QA (`agentes/qa.py`).
- Solo el de QA es agéntico: `create_agent` de LangChain + los 7 componentes (Goal, Sense, Reason,
  Plan, Act, Memory, Coordinate) como middlewares en `agentes/componentes_qa.py`. El estructurador
  es una cadena LangChain simple (una llamada + reintentos), sin grafo.
- Coordinate es por estigmergia: el agente de QA **lee** las marcas que el pipeline dejó en la base
  (`repositorios.marcas_del_entorno`). No hay mensajes entre agentes ni A2A.
- Los agentes solo devuelven datos (modelos Pydantic). Ninguno escribe en disco ni en la base.
- Las herramientas del agente de QA (`agentes/herramientas_qa.py`) son `@tool` con `args_schema`
  Pydantic v2, de solo lectura, y corren en `SET TRANSACTION READ ONLY`. Nunca darle al agente una
  herramienta que escriba.
- El agente de QA emite eventos (`EventoTexto`, `EventoHerramienta`, `EventoFin`); quien guarda la
  conversación es la API (`api/app.py`).
- El orden del pipeline está fijo en `pipeline.py`. **No crear un agente orquestador.**
- Los agentes dependen de `BaseChatModel` (LangChain), nunca del SDK de un proveedor. El modelo
  real se construye solo en `agentes/cliente.py: crear_modelo_chat` (OpenRouter vía `ChatOpenAI`).
  En pruebas unitarias se usa `tests/unit/clientes_falsos.py: ModeloGuionado`.
- El tope de rondas del agente de QA (`QA_MAX_RONDAS_QA`) y los reintentos (`QA_MAX_INTENTOS_*`,
  `QA_MAX_REINTENTOS_LLM`) los decide el código, no el modelo.
- Los prompts viven en `agentes/prompts/*.md`. **Nunca** usar en un prompt ejemplos tomados de
  `fixtures/`, del apéndice A ni del apéndice B: el criterio de la fase 3 se mide con esa reunión. Hay una prueba
  que lo verifica.
- Toda salida de un modelo se valida con Pydantic y con `dominio/validacion.py` antes de usarse.
  Un registro inválido se rechaza y se reporta; nunca se corrige en silencio.

## Capas y dependencias

```
dominio/  ←  ingesta/, preprocesamiento/, agentes/, persistencia/  ←  pipeline.py  ←  cli.py, api/
```

- `dominio/` no importa nada del resto del proyecto ni de servicios externos.
- Solo `ingesta/` habla con Google. Los modelos de la Meet API viven en `ingesta/modelos_meet.py`,
  y `preprocesamiento/linea_tiempo.py` es el único que los traduce al dominio.
- Las funciones de tiempo (`segundos_a_tiempo`, `tiempo_a_segundos`) viven en `dominio/modelos.py`.
- El pipeline recibe una `FuenteDeReunion` (simulada o Meet) y no sabe cuál es.
- Solo `persistencia/` escribe en Postgres. SQL a mano con psycopg 3, sin ORM; migraciones como
  `persistencia/migraciones/NNN_nombre.sql` (nunca editar una ya aplicada: agregar otra).
- Conexiones **siempre** con `persistencia/db.py: conectar()` (autocommit) y escrituras dentro de
  `with conexion.transaction():`. Sin autocommit todo se deshace al cerrar (bug ya visto).
- `qa estructurar` deja `estructura.json` en disco; `qa guardar` lo lee. El agente no escribe:
  lo hace el pipeline.
- Entre capas se pasan modelos Pydantic, **nunca diccionarios sueltos**.
- Los contratos de `dominio/modelos.py` siguen la sección 6 tal cual. Cambiarlos requiere
  explicarlo y tener aprobación antes.
- Los contratos del dominio heredan de `Contrato` (`extra="forbid"`): un campo fuera del contrato es un error.
- La estructura de carpetas sigue la sección 8. Archivos nuevos fuera de ella se justifican antes.
  Aprobado hasta ahora: `ingesta/modelos_meet.py`, `fixtures/.../participants.json`, `logs.py`,
  `langgraph.json`, `agentes/componentes_qa.py` y `agentes/prompts/planificador.md`.
- Los nombres de archivo de una reunión (`ARCHIVO_*`) viven en `ingesta/base.py`; el pipeline
  nunca importa de `ingesta/simulada.py` ni de `ingesta/meet.py`.
- El estado por reunión (`datos/reuniones/<id>/estado.json`, `EstadoReunion` en `pipeline.py`)
  registra huellas de archivos y pasos terminados; cada paso nuevo lo actualiza.

## Reuniones y grabaciones

- **Cada grabación es una reunión.** Una llamada de Meet con varias grabaciones produce
  varias reuniones: la primera conserva el ID de la llamada, las demás `<id>-rec-<n>`
  (`ingesta/base.py: dividir_por_grabacion`).
- Todos los tiempos `hh:mm:ss` se miden **desde el inicio de la grabación**, para que el
  minuto citado coincida con el minuto del video.

## Configuración (RNF-02, RNF-03)

- Todo sale de variables de entorno con prefijo `QA_` vía `config.py` (pydantic-settings).
- **Ningún nombre de modelo de IA ni llave en el código**, tampoco como valor por defecto.
  Usar `Configuracion.requerir("campo")` en el punto donde se necesita.
- Cada variable nueva se agrega a `.env.example` (hay una prueba que lo verifica).
- Excepción al prefijo: `LANGSMITH_*` las lee el SDK de LangSmith. `config.py: activar_trazas()` las
  copia del `.env` al entorno; las pruebas las apagan (`LANGSMITH_TRACING=false`).
- Embeddings remotos (OpenRouter, `persistencia/embeddings.py: EmbeddingsRemotos`).
  `QA_DIMS_EMBEDDINGS` debe coincidir con la columna `vector(N)` de la migración vigente.

## Modo simulado primero

- Los fixtures tienen exactamente la forma de las respuestas reales de la API.
- No tocar la API de Google hasta la fase 6.
- Datos reales (videos, frames, transcripts) nunca entran a git (RNF-08): van en `datos/`.

## Estilo de código

- Python 3.12, `uv` para dependencias. Nunca `pip install` directo.
- Identificadores, comentarios, docstrings y mensajes en **español**, como la especificación.
  Excepción: los campos que reflejan una API externa (por ejemplo, `start_time` de Meet).
- Comentar el *porqué* de las decisiones de arquitectura, no el *qué* evidente.
- Tipos completos; mypy en modo estricto debe pasar.
- Logs: `log = logging.getLogger(__name__)` y el procesamiento de una reunión dentro de
  `with contexto_reunion(id):` (de `logs.py`), así cada línea JSON lleva el `reunion_id` (RNF-04).
  Logs a stderr; la salida para la persona, a stdout.
- Registrar los tokens de cada llamada a modelos por reunión (RNF-09): `RegistroConsumo` se pasa
  como *callback* **por invocación**, nunca fijo en el modelo (que se comparte entre peticiones).

## Pruebas

- pytest para cada requerimiento implementado. Nombres de prueba descriptivos en español.
- `tests/unit/`: sin red, sin base de datos real, sin modelos reales. `tests/conftest.py` anula
  `QA_DATABASE_URL` y la llave en todas las pruebas para que nada toque recursos reales por accidente.
- Pruebas `@pytest.mark.db`: Postgres real de `QA_DATABASE_URL`, en el **esquema `pruebas`**
  (`search_path=pruebas,public`), vaciado antes de cada prueba con
  `tests/integracion/conftest.py: reiniciar_esquema_de_pruebas`. **Nunca** borrar ni recrear el
  esquema `public` (son los datos de desarrollo). Se saltan si Postgres no responde. Verificar lo
  escrito **desde otra conexión**.
- Las pruebas de integración leen la llave con `tests.conftest.LLAVE_CONFIGURADA` (la fixture global
  la anula en el entorno).
- Dobles de prueba: `tests/unit/clientes_falsos.py` (`ModeloGuionado`), `embeddings_falsos.py`,
  `salida_referencia.py`.
- `tests/integracion/`: marcadas con `@pytest.mark.integracion`; no corren por defecto (RNF-06).
- Cobertura mínima de 80 % en validación, línea de tiempo y herramientas de QA (RNF-05).

## Comandos

```bash
uv sync
uv run qa ingest --modo simulado --reunion sim-2611
uv run qa preprocesar --reunion sim-2611
uv run qa estructurar --reunion sim-2611   # llama al modelo; deja estructura.json en disco
uv run qa guardar --reunion sim-2611       # a Postgres
uv run qa run --modo simulado --reunion sim-2611
uv run qa serve                            # web + API en http://127.0.0.1:8000
uv run qa ask "pregunta"
uv run langgraph dev                       # Studio para depurar el agente de QA (langgraph.json)
uv run pytest                          # unitarias
uv run pytest -m integracion           # integración
uv run ruff format . && uv run ruff check .
uv run mypy
docker compose up -d                   # Postgres + pgvector
```

Antes de dar por terminada una tarea: `ruff format`, `ruff check`, `mypy` y `pytest` en verde.

## Forma de trabajar

- Una fase a la vez, en el orden de la sección 9. No avanzar sin confirmación del usuario.
- Antes de cada fase: listar los archivos a crear y por qué.
- Al terminar cada fase: qué se hizo, decisiones y motivo, cómo correrlo, resultado de pruebas y preguntas.
- Commits pequeños y frecuentes con mensajes en español en formato convencional
  (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), indicando la fase o el requerimiento (RF-xx).
