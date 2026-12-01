# web-videos

> **URL del servicio:** https://dig-matriarch-body.ngrok-free.dev
>
> - Web para subir: https://dig-matriarch-body.ngrok-free.dev/
> - API: `https://dig-matriarch-body.ngrok-free.dev/api/...`, con la cabecera `X-API-Key`
> - Documentación interactiva: https://dig-matriarch-body.ngrok-free.dev/docs
>
> El dominio es fijo, pero el servicio solo responde mientras el equipo que lo aloja lo
> tenga encendido. Pide la llave al responsable del servicio.

Servicio aparte, independiente de `qa_historias`. Tiene dos partes:

- **Una web** donde una persona sube videos `.mp4`, de hasta 2 GB cada uno.
- **Una API** desde la que un cliente lista y descarga esos videos.

Todo lo que está bajo `/api` exige la cabecera `X-API-Key`. Los videos se guardan en
`almacen/` y nunca entran a git.

## Puesta en marcha

Los comandos se corren desde la carpeta `web-videos/`:

```bash
cd web-videos
uv sync
uv run videos generar-llave    # crea .env con VIDEOS_API_KEY y muestra la llave
uv run videos serve            # http://127.0.0.1:8001
```

`generar-llave` no reemplaza una llave existente. Para rotarla, usa `--forzar`.
Si no hay una llave de al menos 32 caracteres, el servidor no arranca.

## Exponerlo con ngrok

El servidor escucha solo en `127.0.0.1`; ngrok es lo que lo publica.

### Instalación (una sola vez, Windows)

```powershell
winget install --id Ngrok.Ngrok --exact --source winget
ngrok update        # winget trae una versión vieja; ngrok rechaza agentes desactualizados
```

Después de instalar, abre una terminal nueva para que el PATH reconozca `ngrok`.

### Token (una sola vez)

1. Crea una cuenta en https://dashboard.ngrok.com/signup.
2. Copia tu token desde https://dashboard.ngrok.com/get-started/your-authtoken.
3. Guárdalo en la configuración de ngrok:

```bash
ngrok config add-authtoken <tu-token>
ngrok config check   # debe decir "Valid configuration file at ..."
```

ngrok **no lee el `.env`**: el token queda en su propio archivo
(`%LOCALAPPDATA%\ngrok\ngrok.yml` en Windows), fuera del repositorio.

### Arrancar

En dos terminales:

```bash
cd web-videos && uv run videos serve                          # terminal 1
ngrok http 8001 --url=dig-matriarch-body.ngrok-free.dev       # terminal 2
```

`dig-matriarch-body.ngrok-free.dev` es el dominio permanente de la cuenta de ngrok de este
servicio. Con otra cuenta, ngrok asigna otro dominio `*.ngrok-free.dev` (se ve en
https://dashboard.ngrok.com/domains y en la línea *Forwarding* al arrancar).

### Uso a través de ngrok

- **La persona que sube** abre esa URL en el navegador y pega la llave. Con el plan
  gratuito, ngrok muestra una pantalla de aviso la primera vez; basta con pulsar *Visit Site*.
- **El cliente** usa `<URL>/api/...` con la cabecera `X-API-Key`. Si recibe el HTML del
  aviso en vez de JSON, debe añadir la cabecera `ngrok-skip-browser-warning: 1`.

Ten en cuenta:

- Revisa los límites de transferencia de tu plan de ngrok: 2 GB por video se acaban rápido.
- El servicio solo está disponible mientras las dos terminales sigan abiertas.
- Comparte la llave (`VIDEOS_API_KEY` en `.env`) por un canal privado, nunca en un chat público.

## API

Base: `https://dig-matriarch-body.ngrok-free.dev`. Todas las rutas exigen `X-API-Key`.

| Método | Ruta | Cuerpo JSON | Respuesta |
|---|---|---|---|
| `GET` | `/api/videos` | (ninguno) | Lista: `[{"nombre", "tamano_bytes", "modificado"}]` |
| `GET` | `/api/videos/descargar-todo` | (ninguno) | `videos.zip` con **todos** los videos |
| `POST` | `/api/videos/descargar` | `{"nombres": ["a.mp4", "b.mp4"]}` | `videos.zip` con **los elegidos** |
| `POST` | `/api/videos/descargar-uno` | `{"nombre": "a.mp4"}` | El video (`video/mp4`) |
| `POST` | `/api/videos/eliminar` | `{"nombre": "a.mp4"}` | `204` sin cuerpo |
| `PUT` | `/api/videos/{nombre}` | Los bytes del mp4 (no JSON) | `201` con `{"nombre", "tamano_bytes", "modificado"}` |

Notas:

- **Nombres en JSON.** Los nombres van en el cuerpo JSON y no en la URL, así que no hay que
  codificar espacios ni tildes. Hay que enviar `Content-Type: application/json`.
- **Validación del cuerpo.** Un campo que sobra o que está mal escrito (por ejemplo
  `"name"` en vez de `"nombre"`) da `422`, en lugar de ignorarse.
- **Subida.** Es la única ruta con el nombre en la URL, porque su cuerpo es el video mismo,
  de hasta 2 GB. Normalmente la hace la web, no el cliente de la API.
- **Duplicados en el ZIP.** Si `nombres` repite un video, en el ZIP aparece una sola vez.
- **Tamaño del ZIP.** Se arma mientras se envía, sin copiar los videos a memoria. Por eso
  no trae `Content-Length` y el cliente no sabe el tamaño total por adelantado.

Códigos de error:

| Código | Cuándo |
|---|---|
| `401` | La llave falta o no coincide. |
| `422` | El cuerpo JSON no tiene la forma esperada: falta el campo, sobra un campo, `nombres` está vacío o no es una lista. |
| `400` | El nombre no es válido: debe terminar en `.mp4` y usar solo letras, números, espacios y `- _ . ( ) [ ]`. |
| `404` | El video no existe. |
| `409` | Al subir: ya existe un video con ese nombre (nunca se sobrescribe). Al eliminar: el video se está descargando en ese momento (Windows no deja borrar un archivo abierto). |
| `413` | El video supera `VIDEOS_MAX_MB`. |
| `415` | El contenido no es un MP4. Se revisa el contenido, no solo la extensión. |

La documentación interactiva está en `/docs`; usa el botón *Authorize* para poner la llave.

### Ejemplos con curl (bash, Git Bash, Linux, macOS)

```bash
URL=https://dig-matriarch-body.ngrok-free.dev
LLAVE=...   # pídesela al responsable del servicio

curl -H "X-API-Key: $LLAVE" $URL/api/videos

curl -H "X-API-Key: $LLAVE" -o todos.zip $URL/api/videos/descargar-todo

curl -H "X-API-Key: $LLAVE" -H "Content-Type: application/json" \
     -d '{"nombres": ["a.mp4", "clase 1.mp4"]}' -o elegidos.zip $URL/api/videos/descargar

curl -H "X-API-Key: $LLAVE" -H "Content-Type: application/json" \
     -d '{"nombre": "clase 1.mp4"}' -o "clase 1.mp4" $URL/api/videos/descargar-uno

curl -H "X-API-Key: $LLAVE" -H "Content-Type: application/json" \
     -d '{"nombre": "clase 1.mp4"}' $URL/api/videos/eliminar

curl -H "X-API-Key: $LLAVE" -T clase.mp4 "$URL/api/videos/clase.mp4"   # subir
```

En Git Bash de Windows, un nombre con tildes o ñ escrito dentro de `-d '...'` no llega en
UTF-8 y el servidor responde `400`. En ese caso, guarda el JSON en un archivo UTF-8 y
envíalo con `--data-binary @cuerpo.json`.

### Ejemplos en PowerShell

`curl.exe` en PowerShell 5.1 altera las comillas de un JSON escrito en línea; con
`Invoke-WebRequest` no hay ese problema:

```powershell
$URL = "https://dig-matriarch-body.ngrok-free.dev"
$H = @{ "X-API-Key" = "..." }   # la llave

Invoke-RestMethod "$URL/api/videos" -Headers $H

Invoke-WebRequest "$URL/api/videos/descargar-todo" -Headers $H -OutFile todos.zip

$cuerpo = @{ nombres = @("a.mp4", "clase 1.mp4") } | ConvertTo-Json
Invoke-WebRequest "$URL/api/videos/descargar" -Method Post -Headers $H `
  -ContentType "application/json" -Body $cuerpo -OutFile elegidos.zip

$cuerpo = @{ nombre = "clase 1.mp4" } | ConvertTo-Json
Invoke-WebRequest "$URL/api/videos/descargar-uno" -Method Post -Headers $H `
  -ContentType "application/json" -Body $cuerpo -OutFile "clase 1.mp4"
Invoke-WebRequest "$URL/api/videos/eliminar" -Method Post -Headers $H `
  -ContentType "application/json" -Body $cuerpo
```

Si el nombre lleva tildes o ñ, en PowerShell 5.1 conviene enviar el cuerpo como UTF-8 de
forma explícita: `-Body ([Text.Encoding]::UTF8.GetBytes($cuerpo))`.

### Ejemplo en Python

```python
import httpx

URL = "https://dig-matriarch-body.ngrok-free.dev"
cabeceras = {"X-API-Key": LLAVE}

nombres = [v["nombre"] for v in httpx.get(f"{URL}/api/videos", headers=cabeceras).json()]

# Descarga en flujo: no carga el ZIP entero en memoria.
with (
    httpx.stream(
        "POST",
        f"{URL}/api/videos/descargar",
        headers=cabeceras,
        json={"nombres": nombres[:2]},
        timeout=None,
    ) as r,
    open("videos.zip", "wb") as f,
):
    r.raise_for_status()
    for parte in r.iter_bytes():
        f.write(parte)

httpx.post(f"{URL}/api/videos/eliminar", headers=cabeceras, json={"nombre": nombres[0]})
```

## Configuración (`.env`)

| Variable | Por defecto | |
|---|---|---|
| `VIDEOS_API_KEY` | (obligatoria) | Mínimo 32 caracteres. |
| `VIDEOS_DIR_ALMACEN` | `almacen` | Carpeta donde se guardan los videos. |
| `VIDEOS_MAX_MB` | `2048` | Tamaño máximo por video, en MB. |
| `VIDEOS_HOST` | `127.0.0.1` | |
| `VIDEOS_PUERTO` | `8001` | |

## Desarrollo

```bash
uv run ruff format . && uv run ruff check .
uv run mypy
uv run pytest
```
