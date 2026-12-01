// Web de subida, sin framework. La llave se guarda en sessionStorage: dura lo que
// dura la pestaña y no queda en el disco del equipo.
"use strict";

const MAX_BYTES = 2 * 1024 * 1024 * 1024;
const CLAVE_ALMACENAMIENTO = "videos-llave";

const $ = (id) => document.getElementById(id);

function leerLlave() {
  try { return sessionStorage.getItem(CLAVE_ALMACENAMIENTO) || ""; } catch { return ""; }
}

function guardarLlave(llave) {
  try { sessionStorage.setItem(CLAVE_ALMACENAMIENTO, llave); } catch { /* modo privado */ }
}

let llave = leerLlave();

function formatearTamano(bytes) {
  const unidades = ["B", "KB", "MB", "GB"];
  let valor = bytes;
  let i = 0;
  while (valor >= 1024 && i < unidades.length - 1) { valor /= 1024; i++; }
  return `${valor.toFixed(i === 0 ? 0 : 1)} ${unidades[i]}`;
}

async function pedir(ruta) {
  const respuesta = await fetch(ruta, { headers: { "X-API-Key": llave } });
  if (!respuesta.ok) {
    const cuerpo = await respuesta.json().catch(() => ({}));
    throw new Error(cuerpo.detail || `Error ${respuesta.status}`);
  }
  return respuesta.json();
}

let nombresEnServidor = new Set();

async function cargarLista() {
  const tabla = $("lista");
  if (!llave) {
    $("estado-llave").textContent = "Pega la llave para ver y subir videos.";
    return;
  }
  try {
    const videos = await pedir("api/videos");
    $("estado-llave").textContent = "Llave válida.";
    nombresEnServidor = new Set(videos.map((v) => v.nombre));
    tabla.replaceChildren(...videos.map((v) => {
      const fila = document.createElement("tr");
      const celdas = [v.nombre, formatearTamano(v.tamano_bytes), new Date(v.modificado).toLocaleString()];
      celdas.forEach((texto, i) => {
        const celda = document.createElement("td");
        celda.textContent = texto;
        if (i === 1) celda.className = "num";
        fila.append(celda);
      });
      return fila;
    }));
    $("vacio").hidden = videos.length > 0;
  } catch (error) {
    $("estado-llave").textContent = error.message;
    tabla.replaceChildren();
  }
}

function agregarSubida(nombre) {
  const item = document.createElement("li");
  const titulo = document.createElement("span");
  titulo.className = "nombre";
  titulo.textContent = nombre;
  const barra = document.createElement("progress");
  barra.max = 100;
  barra.value = 0;
  const estado = document.createElement("span");
  estado.className = "estado";
  item.append(titulo, barra, estado);
  $("subidas").prepend(item);
  return {
    progreso: (p) => { barra.value = p; estado.textContent = `${p} %`; },
    fin: (texto, ok) => {
      barra.remove();
      estado.textContent = texto;
      item.classList.add(ok ? "ok" : "error");
    },
  };
}

// XMLHttpRequest y no fetch: fetch no informa el progreso de subida.
function subir(archivo) {
  const vista = agregarSubida(archivo.name);
  if (!archivo.name.toLowerCase().endsWith(".mp4")) return vista.fin("No es un .mp4", false);
  if (archivo.size > MAX_BYTES) return vista.fin("Supera 2 GB", false);
  if (nombresEnServidor.has(archivo.name)) return vista.fin("Ya existe un video con ese nombre", false);

  return new Promise((resolver) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", `api/videos/${encodeURIComponent(archivo.name)}`);
    xhr.setRequestHeader("X-API-Key", llave);
    xhr.setRequestHeader("Content-Type", "video/mp4");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) vista.progreso(Math.floor((e.loaded / e.total) * 100));
    };
    xhr.onload = () => {
      if (xhr.status === 201) {
        vista.fin("Subido", true);
      } else {
        let detalle = `Error ${xhr.status}`;
        try { detalle = JSON.parse(xhr.responseText).detail || detalle; } catch { /* sin JSON */ }
        vista.fin(detalle, false);
      }
      resolver();
    };
    xhr.onerror = () => { vista.fin("Error de red", false); resolver(); };
    xhr.send(archivo);
  });
}

async function subirTodos(archivos) {
  if (!llave) {
    $("estado-llave").textContent = "Primero guarda la llave.";
    return;
  }
  await cargarLista();
  // Uno a la vez: varias subidas de 2 GB en paralelo saturan la conexión de ngrok.
  for (const archivo of archivos) await subir(archivo);
  await cargarLista();
}

$("form-llave").addEventListener("submit", (e) => {
  e.preventDefault();
  llave = $("llave").value.trim();
  guardarLlave(llave);
  $("llave").value = "";
  cargarLista();
});

$("archivos").addEventListener("change", (e) => {
  subirTodos([...e.target.files]);
  e.target.value = "";
});

const zona = $("zona");
["dragenter", "dragover"].forEach((tipo) => zona.addEventListener(tipo, (e) => {
  e.preventDefault();
  zona.classList.add("encima");
}));
["dragleave", "drop"].forEach((tipo) => zona.addEventListener(tipo, () => zona.classList.remove("encima")));
zona.addEventListener("drop", (e) => {
  e.preventDefault();
  subirTodos([...e.dataTransfer.files]);
});

$("recargar").addEventListener("click", cargarLista);
cargarLista();
