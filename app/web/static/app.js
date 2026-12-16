"use strict";

// ---------------------------------------------------------------------
// MedSearch AI demo UI. Plain JS, no build step; talks to the same API
// documented at /docs.
// ---------------------------------------------------------------------

const EXAMPLES = [
  { group: "Clinical", items: [
    "How often should people with diabetes be rescreened for retinopathy?",
    "What is the recommended screening frequency for women with a history of gestational diabetes who had a normal postpartum test?",
    "What are the specific contraindications for bariatric surgery mentioned in the clinical guidelines?",
  ]},
  { group: "Paraphrased", items: [
    "For elderly patients with diabetes who are in good health, what is the suggested target for their A1C levels?",
    "What specific daily medication is recommended for diabetic adults who have already had heart or artery disease?",
  ]},
  { group: "Numbers", items: [
    "What was the correlation coefficient between A1C levels and average glucose reported in the ADAG study data?",
    "How much higher are the odds of being obese for urban populations compared to rural populations?",
  ]},
  { group: "Should refuse", refuse: true, items: [
    "What is the recommended dosage of semaglutide for weight loss in patients with a BMI over 30?",
    "What is the recommended starting dose of empagliflozin for a patient with an eGFR below 45 mL/min?",
  ]},
];

const STAGES = ["embed_query", "bm25", "dense", "rrf", "rerank", "llm"];
const STAGE_LABEL = { embed_query: "embed query", bm25: "BM25", dense: "dense", rrf: "RRF", rerank: "rerank", llm: "LLM" };
const MODE_LABEL = {
  bm25: "BM25", dense: "Dense", hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + rerank", hybrid_rerank_parent: "Hybrid + rerank + parents",
};

const state = { health: null, modes: [], documents: new Map(), lastSources: [], viewer: null };

// --------------------------- helpers ---------------------------------

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c);
  return node;
};
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const pct = (x) => (x === null || x === undefined ? "–" : x.toFixed(3));
const pages = (c) => (c.page_number == null ? "page n/a"
  : c.page_end && c.page_end !== c.page_number ? `pp. ${c.page_number}–${c.page_end}` : `p. ${c.page_number}`);
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    err.status = res.status;
    err.retryAfter = res.headers.get("Retry-After");
    throw err;
  }
  return res.json();
}

function loading(text) {
  return el("div", { class: "loading" }, el("span", { class: "spinner" }), el("span", { text }));
}

// --------------------------- tabs ------------------------------------

function showTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "evaluation") loadEvaluation();
  if (name === "system") loadSystem();
  if (name === "documents") renderDocuments();
  history.replaceState(null, "", `#${name}`);
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));

// --------------------------- startup ---------------------------------

async function init() {
  renderExamples($("#examples"), (q) => { $("#question").value = q; ask(); });
  renderExamples($("#compare-examples"), (q) => { $("#compare-question").value = q; compare(); }, true);

  try {
    state.health = await api("/health");
  } catch (e) {
    setStatus(false, "API unreachable");
    return;
  }
  if (!state.health.ready) {
    setStatus(false, "Not ready");
    showError($("#ask-error"), `The service started without an index: ${state.health.error || "unknown error"}. Run "python -m app.cli ingest" and restart.`);
    return;
  }
  const idx = state.health.index;
  setStatus(true, `${idx.documents} docs · ${idx.chunks} chunks · ${state.health.models?.llm ?? ""}`);

  const [modes, docs] = await Promise.all([api("/modes"), api("/documents")]);
  state.modes = modes;
  docs.forEach((d) => state.documents.set(d.document_id, d));
  const select = $("#mode");
  select.replaceChildren(...modes.map((m) => el("option", {
    value: m.name, selected: m.default ? "" : null, text: `${MODE_LABEL[m.name] ?? m.name}${m.default ? " (production)" : ""}`,
  })));

  const initial = location.hash.slice(1);
  if (initial && $(`#tab-${initial}`)) showTab(initial);
}

function setStatus(ok, text) {
  const s = $("#status");
  s.classList.toggle("ok", ok);
  s.classList.toggle("bad", !ok);
  $(".status-text", s).textContent = text;
}

function renderExamples(root, onPick, retrievalOnly = false) {
  root.replaceChildren();
  for (const group of EXAMPLES) {
    if (retrievalOnly && group.refuse) continue;
    root.append(el("div", { class: "ex-row" },
      el("span", { class: "group", text: group.group }),
      el("div", { class: "chips" },
        ...group.items.map((q) => el("button", { class: `chip${group.refuse ? " refuse" : ""}`, type: "button", text: q, onclick: () => onPick(q) })))));
  }
}

// --------------------------- ask -------------------------------------

$("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
$("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });

function showError(node, message) {
  node.textContent = message;
  node.classList.remove("hidden");
}

async function ask() {
  const question = $("#question").value.trim();
  if (!question) return;
  const btn = $("#ask-btn");
  const result = $("#ask-result");
  const errorBox = $("#ask-error");
  errorBox.classList.add("hidden");
  btn.disabled = true;
  result.classList.add("hidden");
  const spinner = loading("Retrieving passages and generating a cited answer…");
  result.after(spinner);

  const body = { question, mode: $("#mode").value || null };
  const topk = $("#topk").value;
  if (topk) body.top_k = Number(topk);

  try {
    const res = await api("/query", { method: "POST", body });
    renderAnswer(res);
    result.classList.remove("hidden");
  } catch (e) {
    let msg = e.message;
    if (e.status === 503 && e.retryAfter) msg += ` (retry in about ${Math.ceil(e.retryAfter / 60)} min)`;
    if (e.status === 502) msg += " The retrieval side still works: try the Compare retrievers tab.";
    showError(errorBox, msg);
  } finally {
    spinner.remove();
    btn.disabled = false;
  }
}

function renderAnswer(res) {
  const answer = res.answer;
  const contexts = res.retrieval_result.retrieved_chunks;
  const cited = new Set(answer.citations.map((c) => c.context_index));
  state.lastSources = contexts;

  const badge = $("#grounded");
  badge.className = `badge ${answer.grounded ? "ok" : "warn"}`;
  badge.textContent = answer.grounded
    ? `Grounded · ${answer.citations.length} source${answer.citations.length === 1 ? "" : "s"} cited`
    : "No sources cited (refusal or unsupported)";
  const usage = answer.prompt_tokens ? ` · ${answer.prompt_tokens.toLocaleString()} → ${answer.completion_tokens.toLocaleString()} tokens` : "";
  $("#answer-meta").textContent = `${MODE_LABEL[res.mode] ?? res.mode} · ${fmtMs(res.latency_ms)}${usage}${answer.llm_cached ? " · cached answer" : ""}`;
  $("#answer-meta").title = answer.model ? `Answered by ${answer.model}` : "";

  $("#answer").innerHTML = renderMarkdown(answer.answer, contexts.length);
  $("#answer").querySelectorAll(".cite[data-n]").forEach((b) => {
    const n = Number(b.dataset.n);
    b.addEventListener("click", () => openSource(n));
    b.addEventListener("mouseenter", () => flashSource(n, true));
    b.addEventListener("mouseleave", () => flashSource(n, false));
  });

  renderStages(res.stages_ms, res.latency_ms, answer.llm_cached);

  $("#sources").replaceChildren(...contexts.map((rc, i) => {
    const n = i + 1;
    const c = rc.chunk;
    return el("li", { class: `source${cited.has(n) ? " cited" : ""}`, id: `src-${n}`, onclick: () => openSource(n) },
      el("div", { class: "source-head" },
        el("span", {},
          el("span", { class: "num", text: `[${n}]` }),
          el("span", { class: "source-title", text: c.source_title || "Unknown" }),
          el("span", { class: "muted", text: ` · ${pages(c)}` }),
          cited.has(n) ? el("span", { class: "tag cited", text: "cited" }) : null),
        el("span", { class: "score", title: "Score from the last ranking stage", text: rc.retrieval_score.toFixed(3) })),
      c.section ? el("div", { class: "source-section", text: c.section }) : null,
      el("div", { class: "source-text", text: c.content }));
  }));
}

function renderMarkdown(text, nContexts) {
  // Escape first, then add the little formatting LLM answers use.
  const lines = esc(text).split(/\n/);
  const out = [];
  let list = false;
  for (const raw of lines) {
    const line = raw.trim();
    const bullet = line.match(/^(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      if (!list) { out.push("<ul>"); list = true; }
      out.push(`<li>${inline(bullet[1])}</li>`);
      continue;
    }
    if (list) { out.push("</ul>"); list = false; }
    if (line) out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push("</ul>");
  return out.join("");

  function inline(s) {
    return s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, nums) => nums.split(/\s*,\s*/).map((n) => {
        const k = Number(n);
        return k >= 1 && k <= nContexts
          ? `<button class="cite" data-n="${k}" title="Open source ${k}">${k}</button>`
          : `<span class="cite invalid" title="Cites a passage that was not retrieved">${k}</span>`;
      }).join(""));
  }
}

function renderStages(stagesMs, totalMs, llmCached = false) {
  const bar = $("#stage-bar");
  const legend = $("#stage-legend");
  const known = STAGES.filter((s) => stagesMs[s] !== undefined);
  const sum = known.reduce((a, s) => a + stagesMs[s], 0);
  const other = Math.max(0, totalMs - sum);
  const parts = [...known.map((s) => [s, stagesMs[s]]), ["other", other]];
  bar.replaceChildren(...parts.map(([s, ms]) => el("span", {
    style: `width:${(100 * ms) / totalMs}%;background:${cssVar(`--s-${s}`) || "#999"}`,
    title: `${STAGE_LABEL[s] ?? "other (graph, parsing, network)"}: ${fmtMs(ms)}`,
  })));
  legend.replaceChildren(...parts.map(([s, ms]) => el("span", {},
    el("i", { style: `background:${cssVar(`--s-${s}`) || "#999"}` }),
    `${STAGE_LABEL[s] ?? "other"}${s === "llm" && llmCached ? " (cache hit)" : ""} `, el("b", { text: fmtMs(ms) }))));
}

function flashSource(n, on) {
  const node = $(`#src-${n}`);
  if (!node) return;
  node.classList.toggle("flash", on);
  if (on) node.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function openSource(n) {
  const rc = state.lastSources[n - 1];
  if (!rc) return;
  openChunk(rc.chunk, `Source [${n}]`);
}

// --------------------------- viewer ----------------------------------

function openChunk(chunk, label) {
  const doc = state.documents.get(chunk.document_id);
  openViewer({
    documentId: chunk.document_id,
    title: chunk.source_title || doc?.title || "Document",
    sub: [label, chunk.section].filter(Boolean).join(" · "),
    page: chunk.page_number || 1,
    pageCount: doc?.page_count ?? chunk.page_end ?? chunk.page_number ?? 1,
    passage: chunk.content,
  });
}

function openViewer(v) {
  state.viewer = v;
  $("#viewer-title").textContent = v.title;
  $("#viewer-sub").textContent = v.sub || "";
  $("#viewer-passage").textContent = v.passage || "Browse the document page by page.";
  $(".viewer-text").classList.toggle("hidden", !v.passage);
  loadViewerPage();
  const dialog = $("#viewer");
  if (!dialog.open) dialog.showModal();
}

function loadViewerPage() {
  const v = state.viewer;
  const img = $("#viewer-img");
  const loadingNote = $("#viewer-loading");
  $("#viewer-page").textContent = `page ${v.page} / ${v.pageCount}`;
  $("#viewer-prev").disabled = v.page <= 1;
  $("#viewer-next").disabled = v.page >= v.pageCount;
  const params = new URLSearchParams();
  if (v.passage) params.set("highlight", v.passage.slice(0, 3500));
  loadingNote.classList.remove("hidden");
  img.style.opacity = 0.35;
  img.onload = () => { loadingNote.classList.add("hidden"); img.style.opacity = 1; };
  img.onerror = () => { loadingNote.textContent = "Page image unavailable (source PDF not on the server?)"; };
  img.src = `/documents/${v.documentId}/pages/${v.page}.png?${params}`;
}

$("#viewer-prev").addEventListener("click", () => { state.viewer.page -= 1; loadViewerPage(); });
$("#viewer-next").addEventListener("click", () => { state.viewer.page += 1; loadViewerPage(); });
$("#viewer-close").addEventListener("click", () => $("#viewer").close());
$("#viewer").addEventListener("click", (e) => { if (e.target.id === "viewer") $("#viewer").close(); });
document.addEventListener("keydown", (e) => {
  if (!$("#viewer").open) return;
  if (e.key === "ArrowLeft" && state.viewer.page > 1) { state.viewer.page -= 1; loadViewerPage(); }
  if (e.key === "ArrowRight" && state.viewer.page < state.viewer.pageCount) { state.viewer.page += 1; loadViewerPage(); }
});

// --------------------------- compare ---------------------------------

$("#compare-form").addEventListener("submit", (e) => { e.preventDefault(); compare(); });
$("#compare-question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); compare(); } });

async function compare() {
  const question = $("#compare-question").value.trim();
  if (!question || !state.modes.length) return;
  const grid = $("#compare-grid");
  grid.replaceChildren(...state.modes.map((m) => el("div", { class: `compare-col${m.default ? " default" : ""}`, id: `col-${m.name}` },
    el("h4", {}, el("span", { text: MODE_LABEL[m.name] ?? m.name }), m.default ? el("span", { class: "tag cited", text: "production" }) : null),
    el("div", { class: "desc", text: m.description }),
    loading("Searching…"))));

  // Sequential, so the per-mode latencies are not inflated by running
  // five CPU-bound searches at once.
  for (const m of state.modes) {
    const col = $(`#col-${m.name}`);
    try {
      const res = await api("/search", { method: "POST", body: { question, mode: m.name } });
      col.querySelector(".loading").replaceWith(
        el("div", { class: "muted", style: "font-size:12px;margin-bottom:8px", text: `${fmtMs(res.latency_ms)}${res.stages_ms.rerank > 1 ? ` · rerank ${fmtMs(res.stages_ms.rerank)}` : ""}` }),
        ...res.results.map((rc) => el("div", {
          class: "hit", "data-chunk": rc.chunk.chunk_id,
          onmouseenter: () => markSame(rc.chunk.chunk_id, true),
          onmouseleave: () => markSame(rc.chunk.chunk_id, false),
          onclick: () => openChunk(rc.chunk, `${MODE_LABEL[m.name] ?? m.name} · rank ${rc.rank}`),
        },
          el("div", { class: "meta" },
            el("span", {}, el("span", { class: "rank", text: `#${rc.rank} ` }), `${(rc.chunk.source_title || "").slice(0, 22)} · ${pages(rc.chunk)}`),
            el("span", { class: "score", text: rc.retrieval_score.toFixed(3) })),
          el("div", { class: "txt", text: rc.chunk.content }))));
    } catch (e) {
      col.querySelector(".loading").replaceWith(el("div", { class: "error", text: e.message }));
    }
  }
}

function markSame(chunkId, on) {
  document.querySelectorAll(`.hit[data-chunk="${chunkId}"]`).forEach((n) => n.classList.toggle("same", on));
}

// --------------------------- documents -------------------------------

function renderDocuments() {
  const h = state.health;
  if (!h?.index) return;
  const info = $("#index-info");
  info.replaceChildren(
    stat("Index version", h.index.version, true),
    stat("Documents", h.index.documents),
    stat("Chunks", h.index.chunks),
    stat("Chunker", h.index.chunker),
    stat("Embeddings", h.index.embedding_model, true),
    stat("Reranker", h.models?.reranker ?? "–", true),
  );
  const list = $("#doc-list");
  list.replaceChildren(...[...state.documents.values()].map((d) => el("div", {
    class: "doc",
    onclick: () => openViewer({ documentId: d.document_id, title: d.title, sub: d.source, page: 1, pageCount: d.page_count, passage: null }),
  },
    el("img", { src: `/documents/${d.document_id}/pages/1.png`, alt: "", loading: "lazy" }),
    el("div", {},
      el("h4", { text: d.title }),
      el("div", { class: "meta", text: `${d.page_count} pages · ${d.chunk_count} chunks${d.parent_count ? ` · ${d.parent_count} parent passages` : ""}` }),
      el("div", { class: "meta mono", style: "margin-top:6px;font-family:var(--mono);font-size:11px", text: `sha256 ${d.sha256.slice(0, 12)}…` })))));
}

function stat(k, v, mono = false) {
  return el("div", { class: "stat" }, el("div", { class: "k", text: k }), el("div", { class: `v${mono ? " mono" : ""}`, text: v }));
}

// --------------------------- evaluation ------------------------------

let evalLoaded = false;
async function loadEvaluation() {
  if (evalLoaded) return;
  const root = $("#eval-content");
  let data;
  try {
    data = await api("/eval/summary");
  } catch {
    root.replaceChildren(el("p", { class: "muted", text: "No evaluation summary on this server. Run eval/results/provisional/summarize.py, or see the README." }));
    return;
  }
  evalLoaded = true;
  const configs = ["bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_parent"];

  const table = el("table", {},
    el("thead", {}, el("tr", {}, el("th", { text: "Variant" }), el("th", { text: "Chunks" }), ...configs.map((c) => el("th", { text: MODE_LABEL[c] ?? c })))),
    el("tbody", {}, ...data.variants.map((v) => {
      const best = Math.max(...configs.map((c) => v.configs[c]?.["recall@5"] ?? -1));
      return el("tr", {}, el("td", { text: v.label }), el("td", { text: v.chunks ?? "" }),
        ...configs.map((c) => {
          const x = v.configs[c]?.["recall@5"];
          return el("td", { class: x === best ? "best" : null, style: x != null ? heat(x) : null, text: pct(x) });
        }));
    })));

  const latest = data.variants[data.variants.length - 1];
  const types = Object.keys(latest.configs.hybrid?.by_type ?? {});
  const typeTable = el("table", {},
    el("thead", {}, el("tr", {}, el("th", { text: "Question type" }), ...configs.filter((c) => latest.configs[c]).map((c) => el("th", { text: MODE_LABEL[c] ?? c })))),
    el("tbody", {}, ...types.map((t) => el("tr", {}, el("td", { text: t.replace("_", "-") }),
      ...configs.filter((c) => latest.configs[c]).map((c) => {
        const x = latest.configs[c].by_type[t];
        return el("td", { style: heat(x), text: pct(x) });
      })))));

  const cost = el("table", {},
    el("thead", {}, el("tr", {}, ...["Config (latest variant)", "R@5", "MRR@5", "R@10", "Context tokens@5", "p50 latency"].map((h) => el("th", { text: h })))),
    el("tbody", {}, ...configs.filter((c) => latest.configs[c]).map((c) => {
      const m = latest.configs[c];
      return el("tr", {}, el("td", { text: MODE_LABEL[c] ?? c }), el("td", { text: pct(m["recall@5"]) }), el("td", { text: pct(m["mrr@5"]) }),
        el("td", { text: pct(m["recall@10"]) }), el("td", { text: m["tokens@5"] ? Math.round(m["tokens@5"]).toLocaleString() : "–" }), el("td", { text: fmtMs(m.p50_ms) }));
    })));

  root.replaceChildren(
    data.provisional ? el("div", { class: "banner", text: `Provisional: ${data.note} Differences under ~0.05 are within noise.` }) : null,
    el("div", { class: "card" }, el("h3", { text: "Chunking ablation: recall@5" }),
      el("p", { class: "sub", text: "One change per row, each scored by every retrieval config on the same questions. Labels are verbatim quotes, so one dataset grades every chunking." }),
      el("div", { class: "table-wrap" }, table)),
    el("div", { class: "card" }, el("h3", { text: "Which differences are real?" }),
      el("p", { class: "sub", text: "Paired bootstrap over questions (10,000 resamples): mean change in recall@5 with 95% CI. Teal = interval excludes zero." }),
      forest(data.comparisons)),
    el("div", { class: "card" }, el("h3", { text: "Recall vs cost" }), el("p", { class: "sub", text: `${latest.label}. Parent passages buy recall with ~3× context; the CPU reranker costs over a second per query.` }), el("div", { class: "table-wrap" }, cost)),
    el("div", { class: "card" }, el("h3", { text: `Recall@5 by question type` }), el("p", { class: "sub", text: `${latest.label}. Multi-hop needs evidence from two pages; paraphrased questions avoid the source's wording, which is where BM25 falls behind.` }), el("div", { class: "table-wrap" }, typeTable)),
  );
}

function heat(x) {
  if (x == null) return null;
  const t = Math.max(0, Math.min(1, (x - 0.5) / 0.3));
  return `background: color-mix(in srgb, var(--accent) ${Math.round(t * 28)}%, transparent)`;
}

function forest(rows) {
  const W = 760, rowH = 28, left = 300, right = 70, top = 24;
  const H = top + rows.length * rowH + 10;
  const lo = Math.min(-0.12, ...rows.map((r) => r.ci[0]));
  const hi = Math.max(0.12, ...rows.map((r) => r.ci[1]));
  const x = (v) => left + ((v - lo) / (hi - lo)) * (W - left - right);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", W);
  svg.setAttribute("class", "forest");
  const add = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    svg.append(n);
    return n;
  };
  for (const t of [-0.1, -0.05, 0, 0.05, 0.1, 0.15].filter((t) => t >= lo && t <= hi)) {
    add("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 6, class: t === 0 ? "zero" : "axis" });
    add("text", { x: x(t), y: 12, "text-anchor": "middle", fill: "currentColor", opacity: 0.6 }, (t > 0 ? "+" : "") + t.toFixed(2));
  }
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    const sig = r.ci[0] > 0 || r.ci[1] < 0;
    add("text", { x: 0, y: y + 4 }, r.change);
    add("line", { x1: x(r.ci[0]), x2: x(r.ci[1]), y1: y, y2: y, class: `ci${sig ? " sig" : ""}` });
    add("circle", { cx: x(r.delta), cy: y, r: 5, class: `pt${sig ? " sig" : ""}` });
    add("text", { x: W - 4, y: y + 4, "text-anchor": "end" }, (r.delta >= 0 ? "+" : "") + r.delta.toFixed(3));
  });
  return svg;
}

// --------------------------- system ----------------------------------

async function loadSystem() {
  const root = $("#system-content");
  root.replaceChildren(loading("Reading /health and /metrics…"));
  const [health, metricsText] = await Promise.all([
    api("/health").catch((e) => ({ error: e.message })),
    fetch("/metrics").then((r) => (r.ok ? r.text() : "")).catch(() => ""),
  ]);
  const m = parseMetrics(metricsText);

  const stageRows = STAGES.map((s) => {
    const sum = m[`medsearch_stage_duration_seconds_sum{stage="${s}"}`];
    const count = m[`medsearch_stage_duration_seconds_count{stage="${s}"}`];
    return [s, count ? (sum / count) * 1000 : null, count || 0];
  }).filter(([, avg]) => avg !== null);
  const maxAvg = Math.max(1, ...stageRows.map(([, a]) => a));

  const sumBy = (prefix) => Object.entries(m).filter(([k]) => k.startsWith(prefix)).reduce((a, [, v]) => a + v, 0);
  const grounded = m['medsearch_answers_total{grounded="true"}'] || 0;
  const ungrounded = m['medsearch_answers_total{grounded="false"}'] || 0;

  root.replaceChildren(
    el("div", { class: "grid2" },
      el("div", { class: "card" }, el("h3", { text: "Service" }),
        el("div", { class: "kv" },
          ...kv("Status", health.status ?? health.error),
          ...kv("Index version", health.index?.version),
          ...kv("Production mode", health.default_mode),
          ...kv("LLM", health.models?.llm),
          ...kv("Reranker", health.models?.reranker),
          ...kv("Embeddings", health.index?.embedding_model),
          ...kv("Tracing (Langfuse)", health.tracing ? "on" : "off (no keys)"),
          ...kv("Answer cache", health.llm_cache ? "on" : "off"))),
      el("div", { class: "card" }, el("h3", { text: "Since start" }),
        el("div", { class: "kv" },
          ...kv("HTTP requests", sumBy("medsearch_http_requests_total")),
          ...kv("Answers", `${grounded + ungrounded} (${grounded} grounded)`),
          ...kv("LLM calls", sumBy("medsearch_llm_requests_total")),
          ...kv("Prompt tokens", `${sumBy('medsearch_llm_tokens_total{kind="prompt"')} (cache hits excluded)`),
          ...kv("Completion tokens", sumBy('medsearch_llm_tokens_total{kind="completion"'))))),
    el("div", { class: "card" }, el("h3", { text: "Mean time per stage" }),
      el("p", { class: "sub", text: "From the Prometheus histograms at /metrics (same data as the Grafana dashboard)." }),
      stageRows.length
        ? el("div", { class: "bars" }, ...stageRows.map(([s, avg, count]) => el("div", { class: "bar-row" },
            el("span", { text: STAGE_LABEL[s] }),
            el("div", { class: "track" }, el("div", { class: "fill", style: `width:${(100 * avg) / maxAvg}%;background:${cssVar(`--s-${s}`)}` })),
            el("span", { class: "val", text: `${fmtMs(avg)} ×${count}` }))))
        : el("p", { class: "muted", text: "No queries yet: ask something first." })),
  );
}

function kv(k, v) {
  return [el("div", { class: "k", text: k }), el("div", { class: "v", text: v ?? "–" })];
}

function parseMetrics(text) {
  const out = {};
  for (const line of text.split("\n")) {
    if (!line || line.startsWith("#")) continue;
    const i = line.lastIndexOf(" ");
    out[line.slice(0, i)] = Number(line.slice(i + 1));
  }
  return out;
}

init();
