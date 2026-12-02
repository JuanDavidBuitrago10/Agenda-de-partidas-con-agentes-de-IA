// QA web (RF-12). Plain JavaScript, no framework and no build step.
//
// Layout:
//   1. utilities (fetch, HTML escaping, minutes)
//   2. views: story list and story detail (hash routes)
//   3. chat: posts to POST /chat and reads the streamed answer (SSE); the side
//      list (GET /conversations) lets the person resume an earlier conversation.
//      The open conversation's messages are the context (short-term memory) the
//      API hands the agent on every question.
//
// The web is presentation only: every piece of data comes from the API.
// Text shown to the person stays in Spanish (team rule).

"use strict";

const CONVERSATION_KEY = "qa-stories:conversation";
const view = document.getElementById("view");
let meetings = new Map(); // id -> MeetingSummary (to know whether there is a video)

// --- 1. Utilities ----------------------------------------------------------------

async function api(path) {
  const response = await fetch(path);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Error ${response.status}`);
  }
  return response.json();
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function toSeconds(t) {
  const parts = t.split(":").map(Number);
  return parts.reduce((total, part) => total * 60 + part, 0);
}

// "00:09:05" -> "09:05" (hours only when needed)
function shortTime(t) {
  return t.startsWith("00:") ? t.slice(3) : t;
}

// Link to the video minute. Without a video (simulated mode) the minute has no link.
function minuteLink(meetingId, t) {
  const meeting = meetings.get(meetingId);
  if (meeting && meeting.has_video) {
    const url = `/meetings/${encodeURIComponent(meetingId)}/video#t=${toSeconds(t)}`;
    return `<a class="minute" href="${url}" target="_blank" rel="noopener">${shortTime(t)}</a>`;
  }
  return `<span class="minute" title="Esta reunión no tiene video (modo simulado)">${shortTime(t)}</span>`;
}

// --- 2. Views --------------------------------------------------------------------

async function showStoryList() {
  view.innerHTML = `<h1>Historias de usuario</h1><p class="muted">Cargando…</p>`;
  const stories = await api("/stories");
  if (stories.length === 0) {
    view.innerHTML = `<h1>Historias de usuario</h1>
      <p class="muted">Aún no hay reuniones procesadas. Corre <code>qa run</code>.</p>`;
    return;
  }
  const rows = stories.map((s) => `
    <li><a href="#/historias/${encodeURIComponent(s.id)}">
      <span><span class="id">${escapeHtml(s.id)}</span>${escapeHtml(s.title)}</span>
      <span>
        ${s.in_review ? '<span class="tag review">revisión</span>' : ""}
        <span class="tag">${s.meetings.length} reunión${s.meetings.length === 1 ? "" : "es"}</span>
      </span>
    </a></li>`).join("");
  view.innerHTML = `<h1>Historias de usuario</h1>
    <p class="muted">Abre una historia para ver su historial por reunión y sus casos de prueba.</p>
    <ul class="stories">${rows}</ul>`;
}

function listSection(title, items, format = escapeHtml) {
  if (!items.length) return "";
  return `<h3>${title}</h3><ul class="list">${items.map((item) => `<li>${format(item)}</li>`).join("")}</ul>`;
}

function meetingSection(entry, screenshots) {
  const record = entry.record;
  const meetingId = entry.meeting_id;
  const segments = record.segments
    .map((s) => `${minuteLink(meetingId, s.start)}–${minuteLink(meetingId, s.end)}`)
    .join(", ");
  const own = screenshots.filter((s) => s.meeting_id === meetingId);
  return `
    <article class="meeting">
      <div class="meeting-header">
        <strong>Reunión ${escapeHtml(meetingId)} · ${escapeHtml(entry.meeting_date)}</strong>
        <span class="muted">Segmentos: ${segments}</span>
      </div>
      ${entry.needs_review ? `<div class="warning">Marcado para revisión (confianza ${record.id_confidence}): ${escapeHtml(record.confidence_reason)}</div>` : ""}
      <p>${escapeHtml(record.summary)}</p>
      ${listSection("Casos de prueba", record.test_cases, (c) => `${escapeHtml(c.description)} ${minuteLink(meetingId, c.minute)}`)}
      ${listSection("Comportamiento esperado", record.expected_behavior)}
      ${listSection("Casos borde", record.edge_cases)}
      ${listSection("Preguntas abiertas", record.open_questions)}
      ${listSection("Capturas clave", own, (s) => `${escapeHtml(s.description || s.frame)} ${s.t ? minuteLink(meetingId, s.t) : ""}`)}
    </article>`;
}

async function showStory(id) {
  view.innerHTML = `<p class="muted">Cargando ${escapeHtml(id)}…</p>`;
  try {
    const story = await api(`/stories/${encodeURIComponent(id)}`);
    const meetingsHtml = [...story.records].reverse().map((r) => meetingSection(r, story.screenshots)).join("");
    view.innerHTML = `
      <p><a href="#/">← Todas las historias</a></p>
      <h1><span class="id">${escapeHtml(story.id)}</span>${escapeHtml(story.title)}</h1>
      <p class="muted">Discutida en ${story.records.length} reunión${story.records.length === 1 ? "" : "es"}; la más reciente primero.</p>
      ${meetingsHtml}`;
  } catch (error) {
    view.innerHTML = `<p><a href="#/">← Todas las historias</a></p><p class="warning">${escapeHtml(error.message)}</p>`;
  }
}

// The address-bar route (#/historias/<id>) is what the person sees: it stays in Spanish.
async function route() {
  const path = location.hash.replace(/^#/, "") || "/";
  const storyMatch = path.match(/^\/historias\/([^/]+)$/);
  try {
    if (storyMatch) await showStory(decodeURIComponent(storyMatch[1]));
    else await showStoryList();
  } catch (error) {
    view.innerHTML = `<p class="warning">No se pudo cargar: ${escapeHtml(error.message)}</p>`;
  }
}

// --- 3. Chat ---------------------------------------------------------------------

const messageList = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const questionField = document.getElementById("question");
const sendButton = document.getElementById("send");

// In answers, "(reunión sim-2611, min 13:05)" becomes a link to that minute.
function formatAnswer(text) {
  return escapeHtml(text).replace(
    /\(reunión ([\w-]+), min (\d{1,2}:\d{2}(?::\d{2})?)\)/g,
    (_, meetingId, t) => `(reunión ${meetingId}, min ${minuteLink(meetingId, t.length === 5 ? `00:${t}` : t)})`,
  );
}

function toolTags(tools) {
  if (!tools || !tools.length) return "";
  const tags = tools.map((tool) => {
    const args = Object.entries(tool.arguments || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
    const title = tool.error ? `Error: ${tool.error}` : `${tool.results ?? "?"} resultado(s)`;
    return `<span class="tool" title="${escapeHtml(title)}">${escapeHtml(tool.name)}(${escapeHtml(args)})</span>`;
  });
  return `<div class="tools">${tags.join("")}</div>`;
}

function addMessage(role, text, tools = []) {
  messageList.querySelector(".empty")?.remove();
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.innerHTML = (role === "assistant" ? formatAnswer(text) : escapeHtml(text)) + toolTags(tools);
  messageList.appendChild(div);
  messageList.scrollTop = messageList.scrollHeight;
  return div;
}

function showEmptyChat() {
  messageList.innerHTML = `<p class="empty">Pregunta, por ejemplo, qué casos de prueba tiene una historia o qué quedó pendiente.</p>`;
}

// --- Earlier conversations ------------------------------------------------------

const conversationList = document.getElementById("conversation-list");
const conversationsPanel = document.getElementById("conversations");
const toggleConversations = document.getElementById("toggle-conversations");

function formatDate(iso) {
  return new Date(iso).toLocaleString("es", { dateStyle: "medium", timeStyle: "short" });
}

function markCurrent() {
  const current = localStorage.getItem(CONVERSATION_KEY);
  for (const button of conversationList.querySelectorAll("button")) {
    button.setAttribute("aria-current", String(button.dataset.id === current));
  }
}

async function loadConversationList() {
  try {
    const conversations = await api("/conversations");
    if (!conversations.length) {
      conversationList.innerHTML = `<li class="empty">Aún no hay conversaciones guardadas.</li>`;
      return;
    }
    conversationList.innerHTML = conversations.map((c) => `
      <li><button type="button" data-id="${escapeHtml(c.id)}" title="${escapeHtml(c.title)}">
        <span class="title">${escapeHtml(c.title)}</span>
        <span class="detail">${formatDate(c.updated_at)} · ${c.messages} mensaje${c.messages === 1 ? "" : "s"}</span>
      </button></li>`).join("");
    markCurrent();
  } catch (error) {
    conversationList.innerHTML = `<li class="empty">No se pudo cargar la lista: ${escapeHtml(error.message)}</li>`;
  }
}

conversationList.addEventListener("click", (event) => {
  const chosen = event.target.closest("button[data-id]");
  // While an answer is arriving the conversation does not change: they would mix.
  if (!chosen || sendButton.disabled) return;
  localStorage.setItem(CONVERSATION_KEY, chosen.dataset.id);
  markCurrent();
  loadConversation();
  questionField.focus();
});

toggleConversations.addEventListener("click", () => {
  conversationsPanel.hidden = !conversationsPanel.hidden;
  toggleConversations.setAttribute("aria-expanded", String(!conversationsPanel.hidden));
});

async function loadConversation() {
  const id = localStorage.getItem(CONVERSATION_KEY);
  if (!id) return showEmptyChat();
  try {
    const conversation = await api(`/conversations/${id}`);
    messageList.innerHTML = "";
    if (!conversation.messages.length) showEmptyChat();
    for (const m of conversation.messages) addMessage(m.role, m.text, m.tools);
  } catch {
    localStorage.removeItem(CONVERSATION_KEY); // it no longer exists on the server
    showEmptyChat();
  }
}

// Reads an SSE stream ("event: x\ndata: {...}\n\n") from fetch.
async function* readEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    let end;
    while ((end = pending.indexOf("\n\n")) >= 0) {
      const block = pending.slice(0, end);
      pending = pending.slice(end + 2);
      const name = block.match(/^event: (.*)$/m)?.[1];
      const data = block.match(/^data: (.*)$/m)?.[1];
      if (name && data) yield { name, data: JSON.parse(data) };
    }
  }
}

async function send(question) {
  addMessage("user", question);
  const bubble = addMessage("assistant", "…");
  sendButton.disabled = true;
  let text = "";
  const tools = [];
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, conversation_id: localStorage.getItem(CONVERSATION_KEY) }),
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `Error ${response.status}`);

    for await (const { name, data } of readEvents(response)) {
      if (name === "conversation") localStorage.setItem(CONVERSATION_KEY, data.id);
      else if (name === "text") text += data.text;
      else if (name === "tool") tools.push(data);
      else if (name === "end") text = data.text;
      else if (name === "error") throw new Error(data.message);
      bubble.innerHTML = formatAnswer(text || "…") + toolTags(tools);
      messageList.scrollTop = messageList.scrollHeight;
    }
  } catch (error) {
    bubble.classList.add("error");
    bubble.textContent = `No se pudo responder: ${error.message}`;
  } finally {
    sendButton.disabled = false;
    questionField.focus();
    loadConversationList(); // the new or updated conversation moves to the top
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionField.value.trim();
  if (!question || sendButton.disabled) return;
  questionField.value = "";
  send(question);
});

questionField.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

document.getElementById("new-conversation").addEventListener("click", () => {
  if (sendButton.disabled) return;
  localStorage.removeItem(CONVERSATION_KEY);
  markCurrent();
  showEmptyChat();
});

// --- Startup -----------------------------------------------------------------------

async function start() {
  try {
    const list = await api("/meetings");
    meetings = new Map(list.map((m) => [m.id, m]));
    document.getElementById("meetings-summary").textContent =
      `${list.length} reunión${list.length === 1 ? "" : "es"} procesada${list.length === 1 ? "" : "s"}`;
  } catch { /* the view will show the error */ }
  window.addEventListener("hashchange", route);
  await Promise.all([route(), loadConversation(), loadConversationList()]);
}

start();
