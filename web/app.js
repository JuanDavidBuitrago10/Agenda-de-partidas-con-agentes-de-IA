// Web de QA (RF-12). JavaScript sin framework ni paso de compilación.
//
// Estructura:
//   1. utilidades (fetch, escapar HTML, minutos)
//   2. vistas: lista de historias y detalle de una historia (rutas con #)
//   3. chat: envía a POST /chat y lee la respuesta en streaming (SSE); la lista
//      lateral (GET /conversaciones) permite retomar una conversación anterior.
//      Los mensajes de la conversación abierta son el contexto (memoria de corto
//      plazo) que la API le pasa al agente en cada pregunta.
//
// La web es solo presentación: todo dato viene de la API.

"use strict";

const CLAVE_CONVERSACION = "qa-historias:conversacion";
const vista = document.getElementById("vista");
let reuniones = new Map(); // id -> ResumenReunion (para saber si hay video)

// --- 1. Utilidades ------------------------------------------------------------

async function api(ruta) {
  const respuesta = await fetch(ruta);
  if (!respuesta.ok) {
    const cuerpo = await respuesta.json().catch(() => ({}));
    throw new Error(cuerpo.detail || `Error ${respuesta.status}`);
  }
  return respuesta.json();
}

function escapar(texto) {
  return String(texto)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function segundos(t) {
  const partes = t.split(":").map(Number);
  return partes.reduce((total, parte) => total * 60 + parte, 0);
}

// "00:09:05" -> "09:05" (las horas solo si hacen falta)
function corto(t) {
  return t.startsWith("00:") ? t.slice(3) : t;
}

// Enlace al minuto del video. Sin video (modo simulado) se muestra el minuto sin enlace.
function minuto(reunionId, t) {
  const reunion = reuniones.get(reunionId);
  if (reunion && reunion.tiene_video) {
    const url = `/reuniones/${encodeURIComponent(reunionId)}/video#t=${segundos(t)}`;
    return `<a class="minuto" href="${url}" target="_blank" rel="noopener">${corto(t)}</a>`;
  }
  return `<span class="minuto" title="Esta reunión no tiene video (modo simulado)">${corto(t)}</span>`;
}

// --- 2. Vistas -----------------------------------------------------------------

async function mostrarLista() {
  vista.innerHTML = `<h1>Historias de usuario</h1><p class="muted">Cargando…</p>`;
  const historias = await api("/historias");
  if (historias.length === 0) {
    vista.innerHTML = `<h1>Historias de usuario</h1>
      <p class="muted">Aún no hay reuniones procesadas. Corre <code>qa run</code>.</p>`;
    return;
  }
  const filas = historias.map((h) => `
    <li><a href="#/historias/${encodeURIComponent(h.id)}">
      <span><span class="id">${escapar(h.id)}</span>${escapar(h.titulo)}</span>
      <span>
        ${h.en_revision ? '<span class="etiqueta revision">revisión</span>' : ""}
        <span class="etiqueta">${h.reuniones.length} reunión${h.reuniones.length === 1 ? "" : "es"}</span>
      </span>
    </a></li>`).join("");
  vista.innerHTML = `<h1>Historias de usuario</h1>
    <p class="muted">Abre una historia para ver su historial por reunión y sus casos de prueba.</p>
    <ul class="historias">${filas}</ul>`;
}

function lista(titulo, elementos, formato = escapar) {
  if (!elementos.length) return "";
  return `<h3>${titulo}</h3><ul class="lista">${elementos.map((e) => `<li>${formato(e)}</li>`).join("")}</ul>`;
}

function seccionReunion(r, capturas) {
  const reg = r.registro;
  const segmentos = reg.segmentos.map((s) => `${minuto(r.reunion_id, s.inicio)}–${minuto(r.reunion_id, s.fin)}`).join(", ");
  const casos = reg.casos_de_prueba.map((c) => ({ ...c }));
  const mias = capturas.filter((c) => c.reunion_id === r.reunion_id);
  return `
    <article class="reunion">
      <div class="reunion-cabecera">
        <strong>Reunión ${escapar(r.reunion_id)} · ${escapar(r.fecha)}</strong>
        <span class="muted">Segmentos: ${segmentos}</span>
      </div>
      ${r.revision ? `<div class="aviso">Marcado para revisión (confianza ${reg.confianza_id}): ${escapar(reg.motivo_confianza)}</div>` : ""}
      <p>${escapar(reg.resumen)}</p>
      ${lista("Casos de prueba", casos, (c) => `${escapar(c.descripcion)} ${minuto(r.reunion_id, c.minuto)}`)}
      ${lista("Comportamiento esperado", reg.comportamiento_esperado)}
      ${lista("Casos borde", reg.casos_borde)}
      ${lista("Preguntas abiertas", reg.preguntas_abiertas)}
      ${lista("Capturas clave", mias, (c) => `${escapar(c.descripcion || c.frame)} ${c.t ? minuto(r.reunion_id, c.t) : ""}`)}
    </article>`;
}

async function mostrarHistoria(id) {
  vista.innerHTML = `<p class="muted">Cargando ${escapar(id)}…</p>`;
  try {
    const h = await api(`/historias/${encodeURIComponent(id)}`);
    const reunionesHtml = [...h.registros].reverse().map((r) => seccionReunion(r, h.capturas)).join("");
    vista.innerHTML = `
      <p><a href="#/">← Todas las historias</a></p>
      <h1><span class="id">${escapar(h.id)}</span>${escapar(h.titulo)}</h1>
      <p class="muted">Discutida en ${h.registros.length} reunión${h.registros.length === 1 ? "" : "es"}; la más reciente primero.</p>
      ${reunionesHtml}`;
  } catch (error) {
    vista.innerHTML = `<p><a href="#/">← Todas las historias</a></p><p class="aviso">${escapar(error.message)}</p>`;
  }
}

async function enrutar() {
  const ruta = location.hash.replace(/^#/, "") || "/";
  const coincidencia = ruta.match(/^\/historias\/([^/]+)$/);
  try {
    if (coincidencia) await mostrarHistoria(decodeURIComponent(coincidencia[1]));
    else await mostrarLista();
  } catch (error) {
    vista.innerHTML = `<p class="aviso">No se pudo cargar: ${escapar(error.message)}</p>`;
  }
}

// --- 3. Chat -----------------------------------------------------------------------

const contenedor = document.getElementById("mensajes");
const formulario = document.getElementById("formulario");
const campo = document.getElementById("pregunta");
const boton = document.getElementById("enviar");

// En las respuestas, "(reunión sim-2611, min 13:05)" se convierte en enlace al minuto.
function formatearRespuesta(texto) {
  return escapar(texto).replace(
    /\(reunión ([\w-]+), min (\d{1,2}:\d{2}(?::\d{2})?)\)/g,
    (_, reunion, t) => `(reunión ${reunion}, min ${minuto(reunion, t.length === 5 ? `00:${t}` : t)})`,
  );
}

function etiquetasHerramientas(herramientas) {
  if (!herramientas || !herramientas.length) return "";
  const etiquetas = herramientas.map((h) => {
    const args = Object.entries(h.argumentos || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
    const titulo = h.error ? `Error: ${h.error}` : `${h.resultados ?? "?"} resultado(s)`;
    return `<span class="herramienta" title="${escapar(titulo)}">${escapar(h.nombre)}(${escapar(args)})</span>`;
  });
  return `<div class="herramientas">${etiquetas.join("")}</div>`;
}

function agregarMensaje(rol, texto, herramientas = []) {
  contenedor.querySelector(".vacio")?.remove();
  const div = document.createElement("div");
  div.className = `mensaje ${rol}`;
  div.innerHTML = (rol === "asistente" ? formatearRespuesta(texto) : escapar(texto)) + etiquetasHerramientas(herramientas);
  contenedor.appendChild(div);
  contenedor.scrollTop = contenedor.scrollHeight;
  return div;
}

function chatVacio() {
  contenedor.innerHTML = `<p class="vacio">Pregunta, por ejemplo, qué casos de prueba tiene una historia o qué quedó pendiente.</p>`;
}

// --- Conversaciones anteriores ------------------------------------------------

const listaConversaciones = document.getElementById("lista-conversaciones");
const panelConversaciones = document.getElementById("conversaciones");
const alternarConversaciones = document.getElementById("alternar-conversaciones");

function fecha(iso) {
  return new Date(iso).toLocaleString("es", { dateStyle: "medium", timeStyle: "short" });
}

function marcarActual() {
  const actual = localStorage.getItem(CLAVE_CONVERSACION);
  for (const boton of listaConversaciones.querySelectorAll("button")) {
    boton.setAttribute("aria-current", String(boton.dataset.id === actual));
  }
}

async function cargarListaConversaciones() {
  try {
    const conversaciones = await api("/conversaciones");
    if (!conversaciones.length) {
      listaConversaciones.innerHTML = `<li class="vacio">Aún no hay conversaciones guardadas.</li>`;
      return;
    }
    listaConversaciones.innerHTML = conversaciones.map((c) => `
      <li><button type="button" data-id="${escapar(c.id)}" title="${escapar(c.titulo)}">
        <span class="titulo">${escapar(c.titulo)}</span>
        <span class="detalle">${fecha(c.actualizada_en)} · ${c.mensajes} mensaje${c.mensajes === 1 ? "" : "s"}</span>
      </button></li>`).join("");
    marcarActual();
  } catch (error) {
    listaConversaciones.innerHTML = `<li class="vacio">No se pudo cargar la lista: ${escapar(error.message)}</li>`;
  }
}

listaConversaciones.addEventListener("click", (evento) => {
  const elegido = evento.target.closest("button[data-id]");
  // Mientras llega una respuesta no se cambia de conversación: se mezclarían.
  if (!elegido || boton.disabled) return;
  localStorage.setItem(CLAVE_CONVERSACION, elegido.dataset.id);
  marcarActual();
  cargarConversacion();
  campo.focus();
});

alternarConversaciones.addEventListener("click", () => {
  panelConversaciones.hidden = !panelConversaciones.hidden;
  alternarConversaciones.setAttribute("aria-expanded", String(!panelConversaciones.hidden));
});

async function cargarConversacion() {
  const id = localStorage.getItem(CLAVE_CONVERSACION);
  if (!id) return chatVacio();
  try {
    const conversacion = await api(`/conversaciones/${id}`);
    contenedor.innerHTML = "";
    if (!conversacion.mensajes.length) chatVacio();
    for (const m of conversacion.mensajes) agregarMensaje(m.rol, m.texto, m.herramientas);
  } catch {
    localStorage.removeItem(CLAVE_CONVERSACION); // ya no existe en el servidor
    chatVacio();
  }
}

// Lee un flujo SSE ("event: x\ndata: {...}\n\n") desde fetch.
async function* leerEventos(respuesta) {
  const lector = respuesta.body.getReader();
  const decodificador = new TextDecoder();
  let pendiente = "";
  while (true) {
    const { value, done } = await lector.read();
    if (done) break;
    pendiente += decodificador.decode(value, { stream: true });
    let fin;
    while ((fin = pendiente.indexOf("\n\n")) >= 0) {
      const bloque = pendiente.slice(0, fin);
      pendiente = pendiente.slice(fin + 2);
      const evento = bloque.match(/^event: (.*)$/m)?.[1];
      const datos = bloque.match(/^data: (.*)$/m)?.[1];
      if (evento && datos) yield { evento, datos: JSON.parse(datos) };
    }
  }
}

async function enviar(pregunta) {
  agregarMensaje("usuario", pregunta);
  const burbuja = agregarMensaje("asistente", "…");
  boton.disabled = true;
  let texto = "";
  const herramientas = [];
  try {
    const respuesta = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mensaje: pregunta, conversacion_id: localStorage.getItem(CLAVE_CONVERSACION) }),
    });
    if (!respuesta.ok) throw new Error((await respuesta.json().catch(() => ({}))).detail || `Error ${respuesta.status}`);

    for await (const { evento, datos } of leerEventos(respuesta)) {
      if (evento === "conversacion") localStorage.setItem(CLAVE_CONVERSACION, datos.id);
      else if (evento === "texto") texto += datos.texto;
      else if (evento === "herramienta") herramientas.push(datos);
      else if (evento === "fin") texto = datos.texto;
      else if (evento === "error") throw new Error(datos.mensaje);
      burbuja.innerHTML = formatearRespuesta(texto || "…") + etiquetasHerramientas(herramientas);
      contenedor.scrollTop = contenedor.scrollHeight;
    }
  } catch (error) {
    burbuja.classList.add("error");
    burbuja.textContent = `No se pudo responder: ${error.message}`;
  } finally {
    boton.disabled = false;
    campo.focus();
    cargarListaConversaciones(); // la conversación nueva o actualizada sube al inicio
  }
}

formulario.addEventListener("submit", (evento) => {
  evento.preventDefault();
  const pregunta = campo.value.trim();
  if (!pregunta || boton.disabled) return;
  campo.value = "";
  enviar(pregunta);
});

campo.addEventListener("keydown", (evento) => {
  if (evento.key === "Enter" && !evento.shiftKey) {
    evento.preventDefault();
    formulario.requestSubmit();
  }
});

document.getElementById("nueva-conversacion").addEventListener("click", () => {
  if (boton.disabled) return;
  localStorage.removeItem(CLAVE_CONVERSACION);
  marcarActual();
  chatVacio();
});

// --- Arranque ------------------------------------------------------------------------

async function iniciar() {
  try {
    const lista = await api("/reuniones");
    reuniones = new Map(lista.map((r) => [r.id, r]));
    document.getElementById("resumen-reuniones").textContent =
      `${lista.length} reunión${lista.length === 1 ? "" : "es"} procesada${lista.length === 1 ? "" : "s"}`;
  } catch { /* la vista mostrará el error */ }
  window.addEventListener("hashchange", enrutar);
  await Promise.all([enrutar(), cargarConversacion(), cargarListaConversaciones()]);
}

iniciar();
