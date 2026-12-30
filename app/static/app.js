"use strict";

const $ = (sel) => document.querySelector(sel);
const thread = $("#thread");
const questionEl = $("#question");
const sendBtn = $("#send");
let view = "ask";
let sessionId = sessionStorage.getItem("kb-session") || null;
let busy = false;

// ---------- helpers ----------------------------------------------------------------------
async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return body;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

// Minimal, safe Markdown: text is HTML-escaped first, then bold / italics / lists / paragraphs.
function renderRich(segments) {
  const MARK = "\u0000";
  let source = "";
  for (const seg of segments) {
    source += escapeHtml(seg.text);
    for (const n of seg.citations) source += `${MARK}${n}${MARK}`;
  }
  const inline = (s) => s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    .replace(new RegExp(`${MARK}(\\d+)${MARK}`, "g"), '<button type="button" class="cite" data-n="$1">$1</button>');

  const html = [];
  let list = null;
  const closeList = () => { if (list) { html.push(`</${list}>`); list = null; } };
  for (const block of source.split(/\n{2,}/)) {
    const lines = block.split("\n");
    let para = [];
    const flushPara = () => { if (para.length) { html.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };
    for (const line of lines) {
      const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
      const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (bullet || numbered) {
        flushPara();
        const type = bullet ? "ul" : "ol";
        if (list !== type) { closeList(); html.push(`<${type}>`); list = type; }
        html.push(`<li>${inline((bullet || numbered)[1])}</li>`);
      } else if (line.trim() && list && /^\s{2,}/.test(line)) {
        html[html.length - 1] = html[html.length - 1].replace(/<\/li>$/, ` ${inline(line.trim())}</li>`);
      } else if (line.trim()) {
        closeList();
        para.push(line);
      }
    }
    flushPara();
    closeList();
  }
  return html.join("");
}

function fmt(n, digits = 3) { return n == null ? "–" : Number(n).toFixed(digits); }

function scrollToBottom() { thread.scrollTop = thread.scrollHeight; }

function hideWelcome() { const w = $("#welcome"); if (w) w.remove(); }

// ---------- sidebar ----------------------------------------------------------------------
async function loadStatus() {
  try {
    const s = await api("/api/status");
    const dl = $("#status");
    dl.replaceChildren();
    const rows = [
      ["Documents", `${s.documents} (${s.chunks} chunks)`],
      ["Embeddings", s.embedder],
      ["Vector store", s.vector_store],
      ["Keyword search", "BM25"],
      ["Fusion", `RRF (k=${s.retrieval.rrf_k})`],
      ["Reranker", s.reranker || "off (set COHERE_API_KEY)"],
      ["LLM", s.llm_model],
    ];
    for (const [k, v] of rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
    const warn = $("#stale-warning");
    warn.hidden = !s.index_stale;
    if (s.index_stale) {
      warn.replaceChildren(
        `The index was built with a different embedding model (${s.index_signature}). `,
        el("button", { class: "ghost", type: "button", text: "Reindex now", onclick: reindex }),
      );
    }
  } catch (err) {
    $("#status").replaceChildren(el("dt", { text: "Error" }), el("dd", { text: err.message }));
  }
}

async function reindex() {
  const warn = $("#stale-warning");
  warn.textContent = "Reindexing…";
  try { await api("/api/reindex", { method: "POST" }); } catch (err) { warn.textContent = err.message; return; }
  await loadStatus();
}

async function loadDocuments() {
  const list = $("#doc-list");
  try {
    const { documents } = await api("/api/documents");
    list.replaceChildren(...documents.map((d) => el("li", {},
      el("span", { class: "doc-type", text: d.file_type }),
      el("span", { class: "doc-name", text: d.filename, title: d.filename }),
      el("span", { class: "doc-meta", text: `${d.num_chunks} ch.` }),
      el("button", {
        class: "icon-btn", type: "button", title: `Delete ${d.filename}`, "aria-label": `Delete ${d.filename}`, text: "×",
        onclick: () => deleteDocument(d),
      }),
    )));
    $("#doc-empty").hidden = documents.length > 0;
  } catch (err) {
    list.replaceChildren(el("li", { class: "err", text: err.message }));
  }
}

async function deleteDocument(doc) {
  if (!confirm(`Remove "${doc.filename}" from the knowledge base?`)) return;
  try { await api(`/api/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" }); }
  catch (err) { alert(err.message); }
  await Promise.all([loadDocuments(), loadStatus()]);
}

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const log = $("#upload-log");
  log.replaceChildren(el("div", { class: "muted", text: `Uploading ${files.length} file(s)… parsing, chunking and embedding.` }));
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name));
  try {
    const { results } = await api("/api/documents", { method: "POST", body: form });
    log.replaceChildren(...results.map((r) => r.ok
      ? el("div", { text: `✓ ${r.filename}: ${r.duplicate ? "already indexed" : `${r.document.num_chunks} chunks indexed`}` })
      : el("div", { class: "err", text: `✗ ${r.filename}: ${r.error}` })));
  } catch (err) {
    log.replaceChildren(el("div", { class: "err", text: `✗ ${err.message}` }));
  }
  await Promise.all([loadDocuments(), loadStatus()]);
}

// ---------- rendering --------------------------------------------------------------------
function retrievalDetails(retrieval, standalone) {
  const rows = retrieval.chunks.map((rc) => el("tr", {},
    el("td", { text: String(rc.rank) }),
    el("td", { text: rc.chunk.filename }),
    el("td", { text: rc.chunk.location }),
    el("td", { text: rc.bm25_rank ?? "–" }),
    el("td", { text: rc.vector_rank ?? "–" }),
    el("td", { text: fmt(rc.rrf_score, 4) }),
    el("td", { text: fmt(rc.rerank_score) }),
    el("td", { class: "text-cell", text: rc.chunk.text.length > 160 ? rc.chunk.text.slice(0, 160) + "…" : rc.chunk.text }),
  ));
  const timings = Object.entries(retrieval.timings_ms).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(" · ");
  return el("details", { class: "retrieval" },
    el("summary", { text: `Retrieval details · ${retrieval.chunks.length} passages · ${retrieval.mode}${retrieval.reranked ? " + rerank" : ""}` }),
    standalone ? el("div", { class: "rewrite", text: `Search query: “${standalone}”` }) : null,
    el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["#", "File", "Location", "BM25", "Vector", "RRF", "Rerank", "Text"].map((h) => el("th", { text: h })))),
      el("tbody", {}, ...rows),
    )),
    el("div", { class: "timings", text: timings }),
  );
}

function renderAnswer(resp) {
  const { answer, retrieval } = resp;
  const card = el("div", { class: "msg-bot" });
  if (resp.standalone_query && resp.standalone_query !== resp.question) {
    card.append(el("div", { class: "rewrite", text: `Interpreted as: “${resp.standalone_query}”` }));
  }
  const body = el("div", { class: "answer" });
  body.innerHTML = renderRich(answer.segments); // safe: renderRich escapes all model text first
  card.append(body);
  if (answer.notice) card.append(el("div", { class: "notice", text: answer.notice }));

  if (answer.sources.length) {
    const sources = el("div", { class: "sources" }, el("h3", { text: "Sources" }));
    for (const s of answer.sources) {
      sources.append(el("div", { class: "source", "data-n": String(s.number) },
        el("div", { class: "source-head" },
          el("span", { class: "source-num", text: `[${s.number}]` }),
          el("span", { class: "source-file", text: s.filename }),
          el("span", { class: "source-loc", text: s.location })),
        ...s.quotes.slice(0, 3).map((q) => el("blockquote", { text: q })),
        el("details", {}, el("summary", { text: "Show full passage" }), el("div", { class: "passage", text: s.text })),
      ));
    }
    card.append(sources);
    body.addEventListener("click", (e) => {
      const btn = e.target.closest(".cite");
      if (!btn) return;
      const target = sources.querySelector(`.source[data-n="${btn.dataset.n}"]`);
      if (!target) return;
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      target.classList.add("flash");
      setTimeout(() => target.classList.remove("flash"), 1200);
    });
  }
  card.append(retrievalDetails(retrieval, null));
  return card;
}

function renderSearch(result) {
  const card = el("div", { class: "msg-bot" });
  if (!result.chunks.length) {
    card.append(el("div", { class: "answer", text: "No matching passages." }));
    return card;
  }
  card.append(el("div", { class: "details-title", text: `${result.chunks.length} passages · ${result.mode}${result.reranked ? " + rerank" : ""}` }));
  for (const rc of result.chunks) {
    const scores = [
      rc.bm25_rank != null ? `BM25 #${rc.bm25_rank}` : null,
      rc.vector_rank != null ? `vector #${rc.vector_rank}` : null,
      `RRF ${fmt(rc.rrf_score, 4)}`,
      rc.rerank_score != null ? `rerank ${fmt(rc.rerank_score)}` : null,
    ].filter(Boolean).join(" · ");
    card.append(el("div", { class: "source", style: "margin-top:8px" },
      el("div", { class: "source-head" },
        el("span", { class: "source-num", text: `#${rc.rank}` }),
        el("span", { class: "source-file", text: rc.chunk.filename }),
        el("span", { class: "source-loc", text: rc.chunk.location })),
      el("div", { class: "source-loc", text: scores }),
      el("div", { class: "passage", text: rc.chunk.text })));
  }
  card.append(el("div", { class: "timings", text: Object.entries(result.timings_ms).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(" · ") }));
  return card;
}

// ---------- actions ----------------------------------------------------------------------
async function submit(question) {
  if (busy || !question.trim()) return;
  busy = true;
  sendBtn.disabled = true;
  hideWelcome();
  thread.append(el("div", { class: "msg-user", text: question }));
  const pending = el("div", { class: "msg-bot" }, el("div", { class: "typing", "aria-label": "Working" }, el("span"), el("span"), el("span")));
  thread.append(pending);
  scrollToBottom();
  try {
    let card;
    if (view === "ask") {
      const resp = await api("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, session_id: sessionId }),
      });
      sessionId = resp.session_id;
      sessionStorage.setItem("kb-session", sessionId);
      card = renderAnswer(resp);
    } else {
      const result = await api("/api/search", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: question, mode: $("#search-mode").value, rerank: $("#search-rerank").checked }),
      });
      card = renderSearch(result);
    }
    pending.replaceWith(card);
  } catch (err) {
    pending.replaceWith(el("div", { class: "msg-bot msg-error", text: err.message }));
  } finally {
    busy = false;
    sendBtn.disabled = false;
    scrollToBottom();
    questionEl.focus();
  }
}

async function newConversation() {
  if (sessionId) {
    try { await api(`/api/chat/${encodeURIComponent(sessionId)}`, { method: "DELETE" }); } catch { /* ignore */ }
  }
  sessionId = null;
  sessionStorage.removeItem("kb-session");
  thread.replaceChildren();
  thread.append(el("div", { class: "welcome", id: "welcome" },
    el("h2", { text: view === "ask" ? "New conversation" : "Search the knowledge base" }),
    el("p", { class: "muted", text: view === "ask"
      ? "Ask a question; follow-ups keep the context."
      : "Inspect what each retriever returns, without calling the LLM." })));
}

// ---------- wiring -----------------------------------------------------------------------
$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = questionEl.value;
  questionEl.value = "";
  questionEl.style.height = "";
  submit(q);
});
questionEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
});
questionEl.addEventListener("input", () => {
  questionEl.style.height = "auto";
  questionEl.style.height = `${Math.min(questionEl.scrollHeight, 180)}px`;
});
document.querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => submit(b.textContent)));
$("#new-chat").addEventListener("click", newConversation);
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  view = tab.dataset.view;
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t === tab);
    t.setAttribute("aria-selected", String(t === tab));
  });
  $("#search-options").hidden = view !== "search";
  sendBtn.textContent = view === "ask" ? "Ask" : "Search";
  questionEl.placeholder = view === "ask" ? "Ask a question…" : "Search query…";
  $("#new-chat").hidden = view !== "ask";
}));

const dropzone = $("#dropzone");
$("#file-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });
["dragenter", "dragover"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));

loadStatus();
loadDocuments();
