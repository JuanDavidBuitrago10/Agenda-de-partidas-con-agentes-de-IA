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

// --- Answers in Markdown ------------------------------------------------------------------
// The agent answers in Markdown. This small renderer covers what it writes (code blocks,
// inline code, bold, italics, lists, tables, headings, links) without a library, so the
// page keeps working offline. Safety: every piece of text is HTML-escaped *before* any
// tag is added, so an answer can never inject markup.

const LIST_ITEM = /^(\s*)([-*•]|\d+[.)])\s+/;

// "(reunión sim-2611, min 13:05)" or "(reunión X, min 00:56:38–00:57:26)" link to the video.
function citeMinutes(html) {
  const fullTime = (t) => (t.length === 5 ? `00:${t}` : t);
  return html.replace(
    /\(reunión ([\w-]+), min (\d{1,2}:\d{2}(?::\d{2})?)(?:\s*[–-]\s*(\d{1,2}:\d{2}(?::\d{2})?))?\)/g,
    (_, meetingId, start, end) => {
      const range = end ? `–${minuteLink(meetingId, fullTime(end))}` : "";
      return `(reunión ${meetingId}, min ${minuteLink(meetingId, fullTime(start))}${range})`;
    },
  );
}

// Inline formatting of one already-escaped line or paragraph.
function renderInline(escaped) {
  const codes = [];
  let html = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0000${codes.length - 1}\u0000`;
  });
  html = html
    .replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^\w*])\*([^*\s][^*\n]*?)\*(?![\w*])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  html = citeMinutes(html);
  return html.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
}

function inline(text) {
  return renderInline(escapeHtml(text)).replaceAll("\n", "<br>");
}

function codeBlock(code, language) {
  return `<div class="code-block">
    <div class="code-head"><span>${escapeHtml(language || "código")}</span>
      <button type="button" class="copy" title="Copiar al portapapeles">Copiar</button></div>
    <pre><code>${escapeHtml(code)}</code></pre></div>`;
}

function tableRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
}

function renderMarkdown(text) {
  const lines = text.replaceAll("\r", "").split("\n");
  let html = "";
  let paragraph = [];
  const flush = () => {
    if (paragraph.length) html += `<p>${inline(paragraph.join("\n"))}</p>`;
    paragraph = [];
  };
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^\s*```\s*([\w+#.-]*)\s*$/);
    if (fence) {
      // While streaming, an unclosed fence is shown as code until it closes.
      flush();
      const code = [];
      for (i += 1; i < lines.length && !/^\s*```\s*$/.test(lines[i]); i += 1) code.push(lines[i]);
      i += 1;
      html += codeBlock(code.join("\n"), fence[1]);
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      flush();
      const level = Math.min(heading[1].length + 2, 6);
      html += `<h${level}>${inline(heading[2])}</h${level}>`;
      i += 1;
      continue;
    }
    if (line.trim().startsWith("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1])) {
      flush();
      const head = tableRow(line);
      const rows = [];
      for (i += 2; i < lines.length && lines[i].trim().startsWith("|"); i += 1) rows.push(tableRow(lines[i]));
      html += `<div class="table-wrap"><table><thead><tr>${head.map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
      continue;
    }
    if (LIST_ITEM.test(line)) {
      flush();
      const ordered = /^\s*\d+[.)]\s+/.test(line);
      const items = [];
      while (i < lines.length && LIST_ITEM.test(lines[i])) {
        const [marker, indent, bullet] = lines[i].match(LIST_ITEM);
        // A top-level item of the other kind (bullets vs numbers) starts a new list.
        if (indent.length < 2 && /\d/.test(bullet) !== ordered) break;
        items.push({ sub: indent.length >= 2, text: lines[i].slice(marker.length) });
        i += 1;
        // Indented lines under an item belong to it.
        while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !LIST_ITEM.test(lines[i])) {
          items[items.length - 1].text += `\n${lines[i].trim()}`;
          i += 1;
        }
      }
      const tag = ordered ? "ol" : "ul";
      html += `<${tag}>${items.map((it) => `<li${it.sub ? ' class="sub"' : ""}>${inline(it.text)}</li>`).join("")}</${tag}>`;
      continue;
    }
    if (!line.trim()) flush();
    else paragraph.push(line);
    i += 1;
  }
  flush();
  return `<div class="markdown">${html}</div>`;
}

function formatAnswer(text) {
  return renderMarkdown(text);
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
  for (const button of conversationList.querySelectorAll("button[data-id]")) {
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
      </button><button type="button" class="delete" data-delete-id="${escapeHtml(c.id)}"
        title="Eliminar conversación" aria-label="Eliminar conversación: ${escapeHtml(c.title)}">×</button></li>`).join("");
    markCurrent();
  } catch (error) {
    conversationList.innerHTML = `<li class="empty">No se pudo cargar la lista: ${escapeHtml(error.message)}</li>`;
  }
}

conversationList.addEventListener("click", async (event) => {
  const remove = event.target.closest("button[data-delete-id]");
  if (remove) {
    await deleteConversation(remove.dataset.deleteId);
    return;
  }
  const chosen = event.target.closest("button[data-id]");
  // While an answer is arriving the conversation does not change: they would mix.
  if (!chosen || sendButton.disabled) return;
  localStorage.setItem(CONVERSATION_KEY, chosen.dataset.id);
  markCurrent();
  loadConversation();
  questionField.focus();
});

// Deleting cannot be undone, so it asks first. Not while an answer is arriving: that
// conversation is about to be saved again.
async function deleteConversation(id) {
  if (sendButton.disabled) return;
  if (!window.confirm("¿Eliminar esta conversación? No se puede deshacer.")) return;
  try {
    const response = await fetch(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!response.ok && response.status !== 404) throw new Error(`Error ${response.status}`);
  } catch (error) {
    window.alert(`No se pudo eliminar: ${error.message}`);
    return;
  }
  if (localStorage.getItem(CONVERSATION_KEY) === id) {
    localStorage.removeItem(CONVERSATION_KEY);
    showEmptyChat();
  }
  loadConversationList();
}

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

// "Copiar" on code blocks. navigator.clipboard needs a secure context; 127.0.0.1 is one.
messageList.addEventListener("click", async (event) => {
  const button = event.target.closest(".copy");
  if (!button) return;
  const code = button.closest(".code-block").querySelector("code").textContent;
  try {
    await navigator.clipboard.writeText(code);
    button.textContent = "Copiado";
  } catch {
    button.textContent = "No se pudo copiar";
  }
  setTimeout(() => { button.textContent = "Copiar"; }, 1500);
});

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
