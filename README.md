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
- ffmpeg (para transcribir MP4 y para el modo real)
- El modelo de OCR en `data/models/ocr/` (ver abajo): sin él, procesar un MP4 falla con
  "No existe el archivo del modelo OCR". No va a git, así que hay que descargarlo en cada máquina
- Node.js + [pnpm](https://pnpm.io/) **solo si vas a cambiar la web** (`frontend/`): el build ya
  viene en `web/`, así que `qa serve` funciona sin Node

## Puesta en marcha

```bash
uv sync                      # crea .venv con Python 3.12 y las dependencias
cp .env.example .env         # luego ajusta los valores
docker compose up -d         # Postgres + pgvector
uv run pytest                # unitarias + Postgres si está arriba (las de modelos reales no corren por defecto)
```

### Modelo de OCR (una vez por máquina)

El OCR lee quién habla y la pantalla compartida de los MP4 (`QA_MODELO_OCR`,
`QA_DICCIONARIO_OCR`). Es un modelo latino PP-OCRv5 de RapidOCR (unos 8 MB) que se descarga
a `data/models/ocr/`, la ruta que trae `.env.example`:

```bash
B=https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master
mkdir -p data/models/ocr
curl -L -o data/models/ocr/latin_PP-OCRv5_rec_mobile.onnx $B/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx
curl -L -o data/models/ocr/ppocrv5_latin_dict.txt $B/paddle/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile/ppocrv5_latin_dict.txt
```

En PowerShell:

```powershell
$B = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master"
New-Item -ItemType Directory -Force data\models\ocr | Out-Null
curl.exe -L -o data\models\ocr\latin_PP-OCRv5_rec_mobile.onnx "$B/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx"
curl.exe -L -o data\models\ocr\ppocrv5_latin_dict.txt "$B/paddle/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile/ppocrv5_latin_dict.txt"
```

Con `QA_DETECTAR_HABLANTES=false` y `QA_LEER_PANTALLA=false` no hace falta, pero entonces
las frases quedan con hablante `Desconocido` y la línea de tiempo, sin pantalla.

## Configuración inicial

El repositorio se explora con un grafo de conocimiento de
[Graphify](https://github.com/safishamsi/graphify) (paquete `graphifyy`). Cada
desarrollador genera su propio grafo en `graphify-out/` (no se versiona, está en
`.gitignore`) y unos ganchos de Git lo mantienen al día. Los ganchos viven en
`.git/hooks/`, que Git no comparte, así que hay que instalarlos una vez en cada
copia del repositorio.

### 1. Instalar Graphify

```bash
uv tool install --python 3.12 graphifyy
graphify --help              # comprobar que quedó en el PATH
```

Se fija Python 3.12 porque con versiones más nuevas `tree-sitter` no trae paquete
compilado y la instalación falla pidiendo `gcc`.

### 2. Correr el script de configuración

```bash
scripts/setup_hooks.sh
```

El script:

1. Verifica que `graphify` esté instalado (si no, dice cómo instalarlo y se detiene).
2. Corre `graphify hook install`.
3. Agrega el bloque del proyecto (`scripts/hooks/post-merge`) a `.git/hooks/post-merge`.
4. Si todavía no hay grafo, crea el primero con `graphify update .`.
5. Muestra el estado con `graphify hook status`.

Se puede correr las veces que haga falta: cada gancho usa bloques con marcadores,
así que nada se duplica y lo que ya hubiera en un gancho se conserva. Vuelve a
correrlo si cambia `scripts/hooks/post-merge` o si actualizas Graphify.

### 3. Qué hace cada gancho

| Gancho | Cuándo corre | Qué hace |
|---|---|---|
| `post-commit` (Graphify) | Después de cada commit | Reconstruye el grafo en segundo plano |
| `post-checkout` (Graphify) | Al cambiar de rama | Reconstruye el grafo en segundo plano |
| `post-merge` (Graphify) | Después de `git pull` o `git merge` | Reconstruye el grafo en segundo plano |
| `post-rewrite` (Graphify) | Después de `git pull --rebase` | Reconstruye el grafo en segundo plano |
| `post-merge` (proyecto) | Después de `git pull` o `git merge` | Avisa si falta `graphify` o `graphify-out/`; si el bloque de Graphify no está, corre `graphify update .` |

- Ninguno bloquea Git: si Graphify falta o falla, se muestra un aviso y la
  operación sigue normal.
- Las reconstrucciones en segundo plano escriben su log en
  `~/.cache/graphify-rebuild.log`.
- Para saltarse los ganchos una vez: `GRAPHIFY_SKIP_HOOK=1 git pull`.
- Los ganchos **solo reextraen código** (análisis estructural, sin modelo de IA).
  Los cambios en documentos (`README.md`, `CLAUDE.md`, prompts, el PDF) no se
  reflejan solos; ver el paso siguiente.

### 4. Actualizar el grafo a mano (solo si hace falta)

En el uso normal no hay que correr nada: los ganchos actualizan el grafo en cada
commit, cambio de rama y pull. Estos comandos son para los casos que no cubren.

| Situación | Comando |
|---|---|
| Editaste código y quieres consultar el grafo **antes de hacer commit** | `graphify update .` |
| Un gancho mostró un aviso (por ejemplo, "no existe graphify-out/" o "falló") | `graphify update .` |
| Hiciste pull con `GRAPHIFY_SKIP_HOOK=1` o sospechas que el grafo está viejo | `graphify update .` |
| Borraste o moviste mucho código y `graphify update .` se niega a escribir ("refused to shrink") | `graphify update . --force` |
| El grafo no se actualiza solo y quieres saber si los ganchos están instalados | `graphify hook status` |
| Cambiaron documentos de forma importante (`README.md`, `CLAUDE.md`, prompts, el PDF) | `/graphify . --update` en Claude Code |

- `graphify update .` solo reextrae código: es rápido y no usa modelo.
- `--force` existe porque Graphify se niega a reemplazar el grafo por uno más
  pequeño, para no perder nodos por error. Úsalo solo cuando la reducción es
  intencional.
- Lo normal en `graphify hook status` es ver los cuatro ganchos como `installed` y
  `merge driver: not registered` (el script lo quita a propósito).
- `/graphify . --update` usa un modelo y consume tokens, porque los ganchos no
  leen documentos. Conviene correrlo de vez en cuando (por ejemplo, al cerrar una
  fase), no en cada cambio.

**Regla práctica:** si cambiaste código, no hagas nada. Si cambiaste documentos,
corre `/graphify . --update` cuando el cambio importe. Si aparece un aviso,
revisa `graphify hook status` y corre `graphify update .`.

### 5. Si ya tenías reuniones procesadas (cambio a código en inglés)

La carpeta de datos pasó de `datos/reuniones/<id>/` a `data/meetings/<id>/`, con nombres y
claves en inglés (`timeline.json`, `structure.json`...). Para no volver a llamar al modelo,
convierte tu carpeta vieja:

```bash
uv run python scripts/migrate_data_folder.py     # lee datos/ y escribe data/
```

No modifica `datos/`: bórrala a mano cuando hayas revisado `data/`. Los videos no ocupan el
doble de espacio (se enlazan). La base de datos se migra sola con el primer comando que la
abra (migración 003). En tu `.env`, `QA_DIR_FIXTURES=fixtures/meetings` y `QA_DIR_DATOS=data`.

## Uso

### Paso a paso de una reunión (no saltarse ninguno)

Una reunión pasa por **cuatro pasos**. Si falta uno, el agente de QA la ve a medias:

| # | Comando | Qué deja | Gasta tokens |
|---|---------|----------|--------------|
| 1 | `qa ingest --modo <modo> --reunion <id>` | Archivos crudos en `data/meetings/<id>/` | No |
| 2 | `qa preprocesar --reunion <id>` | `timeline.json` y los eventos en la base | No |
| 3 | `qa estructurar --reunion <id>` | `structure.json` (historias, casos de prueba, tramos sin asignar) | **Sí** |
| 4 | `qa guardar --reunion <id>` | Historias, participantes y fragmentos en la base | Solo embeddings |

```bash
uv run qa ingest --modo web-videos --reunion "Entrega User Story 172301.mp4"   # → vid-<hash>
uv run qa preprocesar --reunion vid-<hash>
uv run qa estructurar --reunion vid-<hash>
uv run qa guardar --reunion vid-<hash>
# o los cuatro de una vez:
uv run qa run --modo web-videos --reunion "Entrega User Story 172301.mp4"
```

**El olvido típico es parar después del paso 2.** `qa preprocesar` ya guarda los eventos en
la base, así que la reunión existe para el agente de QA, pero sin historias, sin
participantes y sin fragmentos: la búsqueda no la encuentra y el agente dice que solo
tiene la línea de tiempo. Se arregla con los pasos 3 y 4.

Para saber en qué paso va una reunión, mira `steps` en `data/meetings/<id>/state.json`:
debe tener `ingesta`, `preprocesamiento` y `estructuracion` (y, en web-videos,
`transcripcion` y `hablantes`). Si falta `estructuracion`, faltan los pasos 3 y 4.

Si `qa estructurar` imprime `RECHAZADO ...`, esa historia no entra a la base (RF-08).
Revisa el motivo y vuelve a correr `qa estructurar`. El modelo no responde siempre igual
y ya recibió el error en el reintento. Después corre `qa guardar`.

### Ejemplos con la reunión simulada

```bash
uv run qa ingest --modo simulado --reunion sim-2611
# Reunión sim-2611: 5 archivo(s) escrito(s) en data/meetings/sim-2611: ...
uv run qa ingest --modo simulado --reunion sim-2611
# Reunión sim-2611: sin cambios, ya estaba ingerida en data/meetings/sim-2611.
uv run qa preprocesar --reunion sim-2611
# Línea de tiempo de sim-2611 guardada: 40 eventos (30 de voz, 10 de pantalla) en ...
```

```bash
uv run qa estructurar --reunion sim-2611 > resultado.json
# stdout: el resultado validado en JSON; también queda en data/meetings/<id>/structure.json
#         (en disco, no en la base)
# stderr: resumen legible, por ejemplo:
# HU-18: Recuperar contraseña (00:00:42-00:04:30, 00:09:05-00:10:20)
# Sin asignar 00:15:20-00:17:30: ...
```

Base de datos (Postgres + pgvector):

```bash
docker compose up -d
uv run qa migrar                          # aplica migraciones pendientes (también lo hacen los demás comandos)
uv run qa guardar --reunion sim-2611      # lee timeline.json y structure.json; no llama al modelo
uv run qa run --modo simulado --reunion sim-2611   # todo de punta a punta
```

Reprocesar una reunión reemplaza sus registros, eventos y fragmentos en una sola
transacción. Los embeddings son remotos (OpenRouter, `QA_MODELO_EMBEDDINGS`, misma
llave que los modelos de chat) y la columna es `vector(1024)` (`QA_DIMS_EMBEDDINGS`).
La migración 002 borró los fragmentos de 384 dimensiones: después de aplicarla, corre
`qa guardar` de nuevo en cada reunión.

`qa estructurar` necesita `QA_OPENROUTER_API_KEY` y `QA_MODELO_ESTRUCTURADOR` en `.env`.
Si la respuesta no es JSON, o si algún registro no cumple el contrato o las reglas de
RF-08 (por ejemplo, un campo inventado o un minuto que no existe), se reintenta mostrando
los errores al modelo hasta `QA_MAX_INTENTOS_ESTRUCTURADOR` veces en total. Si el último
intento sigue con registros inválidos, se rechazan y se reportan: el código no los corrige. los fallos transitorios del proveedor se
reintentan aparte (`QA_MAX_REINTENTOS_LLM`).
Con `anthropic/claude-sonnet-5.5`, sim-2611 cuesta unos 11 500 tokens (≈ USD 0,06) por
ejecución; cada llamada deja una línea de log con tokens y costo.

**Una llamada con varias grabaciones** produce una reunión por grabación: la
primera conserva el ID de la llamada y las demás se llaman `<id>-rec-2`,
`<id>-rec-3`, … Todos los minutos se miden desde el inicio de cada grabación,
así que coinciden con el minuto del video.

Los logs salen en JSON por stderr (una línea por evento, con `meeting_id`); el
resumen para la persona sale por stdout. Para ver solo el resumen:
`uv run qa ingest ... 2>/dev/null`.

**Logs en archivo.** Las mismas líneas JSON quedan también en `data/logs/`, un archivo por
comando (`data/logs/qa-serve.log`, `data/logs/qa-run.log`, `data/logs/qa-preprocesar.log`…), que rota
a medianoche UTC. `qa serve` guarda ahí también los errores de las peticiones
(`uvicorn.error`). Como todo `data/`, no se sube a git.

| Variable         | Por defecto   | Efecto |
|------------------|---------------|--------|
| `QA_ARCHIVO_LOG` | `data/logs/qa.log` | Ruta base; el comando se agrega al nombre. Vacía = solo stderr. |
| `QA_DIAS_LOG`    | `14`          | Archivos rotados que se conservan por comando (uno por día con actividad). |

```bash
# todo lo de una reunión, en todos los comandos y días
jq -c 'select(.meeting_id == "sim-2611")' data/logs/*.log*
# solo errores del servidor
jq -c 'select(.level == "ERROR")' data/logs/qa-serve.log
# tokens por reunión (líneas "llamada a modelo")
jq -s 'map(select(.usage)) | group_by(.meeting_id)
       | map({meeting_id: .[0].meeting_id,
              input: (map(.usage.input_tokens) | add),
              output: (map(.usage.output_tokens) | add)})' data/logs/*.log*
```

`uv run langgraph dev` no pasa por la CLI y no escribe archivo.

Cada reunión ingerida tiene `data/meetings/<id>/state.json` con la huella
(SHA-256) de cada archivo y la fecha de cada paso terminado. Es lo que permite
que una segunda ingesta no cambie nada (RF-03).

### Grabaciones MP4 del servicio web-videos

Las grabaciones de Meet que el equipo sube a [web-videos](web-videos/README.md) se
procesan igual que una reunión de Meet, pero sin transcript: la voz sale del audio
del video, transcrita por un modelo de OpenRouter (`QA_TRANSCRIPTOR=api`, unos USD 0,30
por hora de reunión) o con Whisper en local (`QA_TRANSCRIPTOR=local`: gratis y sin que el
audio salga de la máquina, pero se equivoca más con términos técnicos).

En `.env`:

```bash
QA_WEB_VIDEOS_URL=https://dig-matriarch-body.ngrok-free.dev
QA_WEB_VIDEOS_API_KEY=...          # pídesela al responsable del servicio
QA_TRANSCRIPTOR=api
QA_MODELO_TRANSCRIPCION=assemblyai/universal-3-6-pro
QA_MODELO_TRANSCRIPCION_RESPALDO=elevenlabs/scribe-v2
```

**Por qué esos dos modelos.** El 2026-12-03 se compararon 8 modelos en 18 tramos de 30 s
de una reunión real, escuchando el audio. AssemblyAI y Scribe acertaron donde Whisper
`small` fallaba ("número del itinerario" y no "número de dinero"; "summary" y no
"Samarit"). Se descartaron `gpt-4o-transcribe` (omite más de la mitad de lo hablado),
`gemini-3.5-transcribe` (deja en blanco los nombres propios), `whisper-large-v3` (inventa
"Gracias.") y `gpt-transcribe` (no devuelve tiempos, y sin tiempos no se puede citar el
minuto). El de respaldo solo se usa para un bloque que el principal no pudo transcribir
después de los reintentos (`QA_MAX_REINTENTOS_LLM`).

```bash
uv run qa videos
# (sin ingerir)   Refinamiento Sprint 12 (PO).mp4   412.3 MB   subido 2026-11-28 09:30

uv run qa ingest --modo web-videos --reunion "Refinamiento Sprint 12 (PO).mp4"
# Video 'Refinamiento Sprint 12 (PO).mp4' → reunión vid-3f9a2c7d1e4b
uv run qa preprocesar --reunion vid-3f9a2c7d1e4b
uv run qa estructurar --reunion vid-3f9a2c7d1e4b   # ¡no olvidarlo! sin esto no hay historias
uv run qa guardar --reunion vid-3f9a2c7d1e4b
uv run qa run --modo web-videos --reunion "Refinamiento Sprint 12 (PO).mp4"   # todo de punta a punta
```

- **ID de la reunión:** `vid-` + los primeros 12 caracteres del SHA-256 del video. La
  primera vez se usa el nombre del video; después, el nombre o el ID. El mismo video
  subido dos veces es una sola reunión y renombrarlo no le cambia el ID. El nombre se
  conserva como **título** de la reunión.
- **Fecha:** la de grabación que trae el MP4; si no la trae, la de subida.
- **OCR:** un modelo latino (PP-OCRv5) que lee español, portugués e inglés con tildes,
  configurado en `QA_MODELO_OCR` y `QA_DICCIONARIO_OCR`. Se descarga una vez a
  `data/models/ocr/` con los comandos de `.env.example`. El modelo que trae RapidOCR es
  chino + inglés y leía los íconos del navegador como caracteres chinos (品, 回).
- **Quién habla:** se lee con OCR local el nombre que Meet muestra bajo la imagen de
  quien habla (`QA_DETECTAR_HABLANTES`). Si no se puede leer, queda `Desconocido`.
  Como el video no trae lista de participantes, `qa guardar` usa como participantes a
  quienes hablaron (sin `Desconocido`).
- **Pantalla:** un cuadro por cada cambio de pantalla, en `data/meetings/<id>/frames/`, con
  el texto leído por OCR y los IDs de historia visibles (`QA_LEER_PANTALLA`). Solo se
  guardan títulos y líneas con IDs, y se ocultan secretos (`pwd=`, `token`...) y correos,
  porque la línea de tiempo se envía al proveedor del modelo.
- **Bloques:** si el audio pasa de `QA_MAX_SEGUNDOS_BLOQUE` o de `QA_MAX_MB_BLOQUE`, se
  transcribe en bloques que se solapan `QA_SOLAPE_SEGUNDOS_BLOQUE`; las frases del solape
  no se repiten.
- **Caché:** el video se descarga una vez a `data/web-videos/`; transcripción, hablantes y
  pantallas quedan en `transcription.json`, `speakers.json` y `screens.json` y no se
  repiten mientras no cambie el video. Si cambias el modelo de OCR o de Whisper con el
  mismo video, rehazlos con `qa preprocesar --reunion <id> --forzar` y luego corre
  `qa estructurar` y `qa guardar`.
- El OCR corre en la máquina, sin costo; vive en `data/models/ocr/`. Con
  `QA_TRANSCRIPTOR=local`, Whisper también, y la primera vez se descarga a la caché del
  usuario. Ninguno entra a git.

**Acelerar Whisper con GPU NVIDIA (CUDA).** Por defecto Whisper corre en CPU. Con una
GPU NVIDIA y su driver instalado:

```bash
uv sync --extra cuda                     # instala cuBLAS y cuDNN para CUDA 12 en .venv (~1 GB)
```

y en `.env`, `QA_DISPOSITIVO_TRANSCRIPCION=cuda`. No hace falta instalar CUDA en el sistema
ni configurar `LD_LIBRARY_PATH`: Whisper (CTranslate2) está compilado contra CUDA 12 y
`qa preprocesar` carga esas librerías desde `.venv` al usar la GPU, aunque el sistema
tenga otra versión de CUDA (sin el extra sale `Library libcublas.so.12 is not found`).
Ojo: un `uv sync` sin `--extra cuda` desinstala el extra; vuelve a correrlo con él.

**Historias de usuario.** Se aceptan IDs de Azure DevOps (`172301`) y `HU-20`. El
estructurador acepta una historia si su ID se dice, se ve en pantalla o está en el título
de la grabación ("Entrega User Story 172301..."). Si se habla de una historia ya
registrada sin nombrarla, puede relacionarla por el tema, pero esa historia **siempre
queda para revisión**.

## Web y agente de QA

```bash
uv run qa serve                                   # http://127.0.0.1:8000  (API en /docs)
uv run qa ask "¿Cuál es el límite de filas del CSV?"
```

La web tiene tres columnas: a la izquierda las **conversaciones** guardadas, en el centro el
**chat** con el agente de QA y a la derecha las **historias de usuario**.

- **Conversaciones:** se guardan en la base. Al recargar la página se recupera la última, y desde la
  lista se puede retomar una anterior (sus mensajes son el contexto que recibe el agente).
- **Chat:** las respuestas llegan en streaming y se muestran en Markdown. Arriba de cada respuesta,
  "N herramientas ejecutadas" despliega las llamadas que hizo el agente para esa respuesta.
- **Historias:** al hacer clic en una se abre su historial por reunión (`#/historias/<id>`), con
  resumen, casos de prueba, casos borde, preguntas abiertas y capturas clave.
- **Minutos:** los del detalle y los que cita el agente ("reunión X, min 13:05") abren el video en
  ese segundo, si la reunión tiene video.
- **Tema claro u oscuro:** botón en la barra superior. Claro: fondo blanco y botones azules;
  oscuro: fondo gris oscuro, botones y selección de texto en naranja. Se recuerda en el navegador.
- **Pantallas angostas** (menos de 1024 px): los paneles laterales empiezan cerrados y se abren
  encima del chat con los botones de la barra superior.

### Cambiar la web (`frontend/`)

La web es React + TypeScript + Tailwind CSS v4 + Radix UI, con Vite. El código vive en
`frontend/` y `pnpm build` lo compila en `web/`, que es lo que sirve `qa serve`. Ese build **sí**
va a git; nunca se edita `web/` a mano.

```bash
cd frontend
pnpm install          # la primera vez
pnpm dev              # http://localhost:5173 con recarga en caliente; la API va a `qa serve` (:8000)
pnpm typecheck        # TypeScript en modo estricto
pnpm build            # recompila web/; hazlo antes de cada commit que toque frontend/
```

| Carpeta / archivo | Qué contiene |
|---|---|
| `src/App.tsx` | Diseño de tres columnas y estado de los paneles |
| `src/components/` | Barra superior, conversaciones, chat, campo de pregunta, historias, herramientas |
| `src/hooks/useChat.ts` | Envío a `POST /chat` y lectura del streaming |
| `src/lib/citations.ts` | Convierte los minutos citados en enlaces al video |
| `src/index.css` | Colores de los dos temas (variables CSS) |
| `src/types.ts` | Tipos de TypeScript de las respuestas de la API |

API (documentación interactiva en `/docs`):

| Método | Ruta | Qué devuelve |
|---|---|---|
| GET | `/stories` | Historias con sus reuniones y si alguna está en revisión |
| GET | `/stories/{id}` | Registros por reunión y capturas clave |
| GET | `/meetings` | Reuniones procesadas |
| POST | `/chat` | Respuesta del agente en streaming (SSE): `conversation`, `text`, `tool`, `end`, `error` |
| GET | `/conversations` | Conversaciones guardadas, la más reciente primero (`?limit=`, por defecto 50) |
| GET | `/conversations/{id}` | Conversación guardada, con las herramientas usadas en cada respuesta |
| DELETE | `/conversations/{id}` | Borra una conversación (en la web, la × de cada conversación; pide confirmación) |

El agente de QA solo tiene herramientas de lectura (`list_stories`,
`get_story`, `search`, `get_screenshots`, `see_moment`, cada una un `@tool` de
LangChain con argumentos Pydantic) y corren en transacciones `READ ONLY`.

- `search` es **híbrida**: une la búsqueda por significado (embeddings) con la de palabras
  exactas (texto completo y trigramas de Postgres, migración 004). Así encuentra rutas,
  IDs y nombres de campos que solo se vieron en pantalla (`GetUpcommingTrip`,
  `x-net-application-id`), incluso con una letra mal leída por el OCR.
- `see_moment` devuelve lo que se dijo, quién lo dijo y lo que se veía en pantalla
  alrededor de un minuto: une la voz con la pantalla de ese momento.

Cada pregunta cuesta del orden de USD 0,02 a 0,05 con `anthropic/claude-sonnet-5.5`, más lo
que gasten los especialistas.

### Orquestador y especialistas (fases 3 y 5)

El agente de QA **orquesta**: primero consulta la base y, cuando el texto extraído no basta o
puede estar mal leído, pide a un especialista que vuelva a la fuente original, eligiendo el
modelo según el caso.

| Especialista | Herramienta | Qué hace |
| --- | --- | --- |
| Analista visual | `analyze_screen` | Mira la captura de un minuto con un modelo de visión y responde una pregunta concreta (una query, una tabla, un valor) |
| Oído | `listen_clip` | Vuelve a transcribir hasta 120 s de audio para confirmar lo dicho |

- **Elige el modelo él mismo**, solo del catálogo `QA_CATALOGO_MODELOS` (económico, balanceado,
  potente, con su uso recomendado). Si una lectura no le convence, escala a otro modelo.
- **Lo exacto se verifica en la fuente:** código, consultas, números o IDs se confirman con la
  captura antes de responder; si difieren de lo guardado, gana la captura y lo avisa.
- **Límites del código:** permisos (`QA_PERMITIR_CAPTURAS`, `QA_PERMITIR_AUDIO`, apagados por
  defecto porque la imagen y el audio salen al proveedor) y presupuesto por pregunta
  (`QA_MAX_CONSULTAS_ESPECIALISTAS`, `QA_MAX_USD_ESPECIALISTAS`).
- **Pantallas con visión al procesar (fase 3):** con `QA_PERMITIR_CAPTURAS=true` cada captura se
  describe además con `QA_MODELO_VISION` (unos USD 0,16 por hora de reunión con
  `google/gemini-3.5-flash-lite`). Para pasar una reunión ya procesada de OCR a visión basta con
  `qa preprocesar --reunion <id>`: reutiliza capturas, transcripción y hablantes.

Medido en la reunión real: el agente encontró una propiedad que solo se vio en pantalla
(`UseSQS`), comparó tres lecturas distintas del OCR y escaló de un modelo económico a uno
balanceado para confirmar el nombre exacto. En otra pregunta detectó que la descripción
guardada había cambiado un dígito de una tabla (`.703` por `.107`) y respondió con el valor de
la captura.

### Cómo está armado el agente de QA

Es el único agente del proyecto que necesita ser agéntico (el estructurador es una
sola llamada sin herramientas). Se arma con `create_agent` de LangChain, que produce
un grafo LangGraph, y los 7 componentes de un sistema agéntico como middlewares
(`agents/qa_components.py`):

| Componente | Middleware | Qué hace |
|---|---|---|
| Goal | `Goal` | Fija la pregunta y cuándo está resuelta |
| Coordinate | `Coordinate` | Lee las marcas que dejó el pipeline en la base (estigmergia, sin mensajes entre agentes) |
| Sense | `Sense` | Extrae IDs y pistas de la pregunta; resume lo que devolvieron las herramientas |
| Plan | `Plan` | El modelo propone qué consultar (salida estructurada Pydantic) |
| Reason | `Reason` | Arma el prompt de cada ronda; en la ronda `QA_MAX_RONDAS_QA` quita las herramientas |
| Act | `Act` | Ejecuta las herramientas y registra cada llamada |
| Memory | `Memory` | Corto plazo: los mensajes de la conversación abierta (de turnos anteriores, solo preguntas y respuestas) |

### Depurar con LangGraph Studio y LangSmith

```bash
uv run langgraph dev        # abre Studio con el grafo "qa_agent" (langgraph.json)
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
(cd frontend && pnpm typecheck)   # TypeScript de la web en modo estricto
uv run pytest -m integration -s  # llaman a modelos reales (el LLM gasta tokens)
uv run pytest -m "db and not integration"   # solo Postgres (esquema `pruebas`), sin gastar tokens
uv run pytest -m integration -k apendice -s   # las 6 preguntas del apéndice B (modelo real)
```

## Estado por fases

| Fase | Entregable | Estado |
|---|---|---|
| 0. Base | Repositorio, config, modelos de dominio, docker compose, fixtures | ✅ |
| 1. Ingesta simulada | `MeetingSource` simulada y `qa ingest` | ✅ |
| 2. Línea de tiempo | `timeline.py` | ✅ |
| 3. Estructurador | Agente, prompt, validación y `qa estructurar` | ✅ |
| 4. Persistencia | Migraciones, repositorios, embeddings y `qa guardar` | ✅ |
| 5. QA | Agente de QA, API y web | ✅ |
| 6. Google real | OAuth, Meet REST API, Drive, ffmpeg y visión | pendiente |
| 7. Automatización | Workspace Events API y Pub/Sub | pendiente |

### Próximos pasos acordados (no implementados todavía)

Estamos en fase de desarrollo y demos; estas mejoras están decididas para más adelante:

- **Estado de procesamiento de cada video** (pendiente → procesando → listo / error) en la API
  y la web, para mostrar "en progreso" mientras se procesa lo que se acaba de subir.

## Fixtures

`fixtures/meetings/sim-2611/` contiene la reunión de ejemplo del apéndice A con
la misma forma que las respuestas de la Meet REST API:

| Archivo | Respuesta de la API |
|---|---|
| `conference_record.json` | `conferenceRecords.get` |
| `participants.json` | `conferenceRecords.participants.list` (para saber quién habló) |
| `recordings.json` | `conferenceRecords.recordings.list` |
| `transcript_entries.json` | `conferenceRecords.transcripts.entries.list` |
| `frames.json` | No es de Google: es la salida de visión de RF-05 (`t`, `frame`, `description`, `visible_ids`) |

## Scopes de OAuth

Se documentarán en la fase 6 (RF-02).
