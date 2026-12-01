# web-videos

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

```bash
ngrok config add-authtoken <tu-token>   # una sola vez
ngrok http 8001
```

ngrok entrega una URL pública, por ejemplo `https://abcd-1234.ngrok-free.app`:

- **La persona que sube** abre esa URL en el navegador y pega la llave. Con el plan
  gratuito, ngrok muestra una pantalla de aviso la primera vez; basta con pulsar *Visit Site*.
- **El cliente** usa `<URL>/api/...` con la cabecera `X-API-Key`. Si recibe el HTML del
  aviso en vez de JSON, debe añadir la cabecera `ngrok-skip-browser-warning: 1`.

Ten en cuenta:

- Revisa los límites de transferencia de tu plan de ngrok: 2 GB por video se acaban rápido.
- La URL gratuita cambia cada vez que reinicias ngrok. Si el cliente necesita una fija,
  usa el dominio estático que da ngrok.

## API

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/api/videos` | Lista los videos: `[{nombre, tamano_bytes, modificado}]`. |
| `GET` | `/api/videos/descargar` | Descarga **todos** los videos en `videos.zip`. |
| `GET` | `/api/videos/descargar?nombre=a.mp4&nombre=b.mp4` | Descarga **los elegidos** en `videos.zip`. |
| `GET` | `/api/videos/{nombre}` | Descarga un solo video (`video/mp4`). |
| `PUT` | `/api/videos/{nombre}` | Sube un video. El cuerpo son los bytes del mp4. |
| `DELETE` | `/api/videos/{nombre}` | Elimina un video. Responde `204` sin cuerpo. |

El ZIP se arma mientras se envía, sin copiar los videos a memoria. Por eso no trae
`Content-Length` y el cliente no sabe el tamaño total por adelantado.

Códigos de error:

| Código | Cuándo |
|---|---|
| `401` | La llave falta o no coincide. |
| `400` | El nombre no es válido: debe terminar en `.mp4` y usar solo letras, números, espacios y `- _ . ( ) [ ]`. |
| `404` | El video no existe. |
| `409` | Al subir: ya existe un video con ese nombre (nunca se sobrescribe). Al eliminar: el video se está descargando en ese momento (Windows no deja borrar un archivo abierto). |
| `413` | El video supera `VIDEOS_MAX_MB`. |
| `415` | El contenido no es un MP4. Se revisa el contenido, no solo la extensión. |

La documentación interactiva está en `/docs`; usa el botón *Authorize* para poner la llave.

### Ejemplos (PowerShell: usar `curl.exe`)

```bash
URL=https://abcd-1234.ngrok-free.app
LLAVE=...   # la de .env

curl.exe -H "X-API-Key: $LLAVE" $URL/api/videos
curl.exe -H "X-API-Key: $LLAVE" -OJ "$URL/api/videos/clase%201.mp4"
curl.exe -H "X-API-Key: $LLAVE" -o todos.zip $URL/api/videos/descargar
curl.exe -H "X-API-Key: $LLAVE" -o elegidos.zip "$URL/api/videos/descargar?nombre=a.mp4&nombre=b.mp4"
curl.exe -H "X-API-Key: $LLAVE" -T clase.mp4 "$URL/api/videos/clase.mp4"
curl.exe -H "X-API-Key: $LLAVE" -X DELETE "$URL/api/videos/clase.mp4"
```

En Python:

```python
import httpx

cabeceras = {"X-API-Key": LLAVE}
nombres = [v["nombre"] for v in httpx.get(f"{URL}/api/videos", headers=cabeceras).json()]
with (
    httpx.stream(
        "GET",
        f"{URL}/api/videos/descargar",
        headers=cabeceras,
        params={"nombre": nombres[:2]},
        timeout=None,
    ) as r,
    open("videos.zip", "wb") as f,
):
    r.raise_for_status()
    for parte in r.iter_bytes():
        f.write(parte)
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
