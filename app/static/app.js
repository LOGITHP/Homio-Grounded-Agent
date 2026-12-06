const state = {
  mode: "demo",
  lastResult: null,
  selectedSentenceIndex: null,
  traceEvents: [],
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function highlightCitations(text) {
  return escapeHtml(text).replace(
    /\[S(\d+)\]/gi,
    '<span class="cite-tag">[S$1]</span>'
  );
}

async function initConfig() {
  const resp = await fetch("/api/config");
  const cfg = await resp.json();

  const chipsWrap = el("topicChips");
  chipsWrap.innerHTML = "";
  cfg.demo_topics.forEach((topic, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "topic-chip";
    btn.textContent = `${topic.category}: ${topic.label}`;
    btn.addEventListener("click", () => {
      el("questionInput").value = topic.question;
    });
    chipsWrap.appendChild(btn);
    if (idx === 0 && !el("questionInput").value) {
      el("questionInput").value = topic.question;
    }
  });

  const presetSelect = el("presetSelect");
  presetSelect.innerHTML = "";
  cfg.provider_presets.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.label;
    opt.dataset.baseUrl = p.base_url;
    opt.dataset.model = p.model;
    presetSelect.appendChild(opt);
  });
  presetSelect.addEventListener("change", () => {
    const chosen = presetSelect.options[presetSelect.selectedIndex];
    el("llmBaseUrlInput").value = chosen.dataset.baseUrl;
    el("llmModelInput").value = chosen.dataset.model;
  });

  setMode(cfg.default_mode || "demo");
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  el("demoScenarioWrap").style.display = mode === "demo" ? "flex" : "none";
  el("liveLlmFields").style.display = mode === "live" ? "grid" : "none";
  if (mode === "live") {
    el("advancedDrawer").open = true;
  }
}

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    el(btn.dataset.tab).classList.add("active");
  });
});

function renderTasks(tasks) {
  const container = el("pipelineList");
  if (!tasks || !tasks.length) {
    container.innerHTML = '<div class="empty-state">No tasks yet.</div>';
    return;
  }
  container.innerHTML = tasks
    .map(
      (t) => `
      <div class="task-item">
        <div class="task-top">
          <span class="task-id">${escapeHtml(t.id.toUpperCase())} · ${escapeHtml(t.stage)}</span>
          <span class="status-chip ${escapeHtml(t.status)}">${escapeHtml(t.status)}</span>
        </div>
        <div class="task-label">${escapeHtml(t.label)}</div>
        <div class="task-detail">${escapeHtml(t.detail)}</div>
      </div>`
    )
    .join("");
}

function renderMetrics(metrics) {
  if (!metrics) return;
  const callsLimit = metrics.calls_limit || 16;
  const tokLimit = metrics.tokens_limit || 16000;
  el("budgetValue").textContent = `${metrics.total_calls} / ${callsLimit} calls · ${metrics.total_tokens.toLocaleString()} / ${tokLimit.toLocaleString()} tok`;
  const pct = Math.min(100, Math.round((metrics.total_tokens / tokLimit) * 100));
  el("budgetBar").style.width = `${pct}%`;

  const mem = metrics.memory_stats || {};
  const hitPct = ((mem.cache_hit_rate || 0) * 100).toFixed(1);
  const lookups = (mem.cache_hits || 0) + (mem.cache_misses || 0);
  el("cacheHitValue").textContent = `${hitPct}%`;
  el("cacheDetailText").textContent = `${mem.cache_hits || 0} hits / ${lookups} lookups`;

  el("dedupValue").textContent = `${mem.canonical_sources || 0} canonical sources`;
  el("dedupDetailText").textContent = `${mem.urls_deduplicated || 0} duplicate URLs · ${mem.quotes_deduplicated || 0} duplicate quotes`;
  el("runDurationTag").textContent = `${metrics.duration_ms || 0} ms`;

  const tbody = el("spendTableBody");
  if (metrics.agent_spends && metrics.agent_spends.length) {
    tbody.innerHTML = metrics.agent_spends
      .map(
        (a) => `
        <tr>
          <td>${escapeHtml(a.agent_id)}</td>
          <td>${escapeHtml(a.role)}</td>
          <td>${a.calls_used} / ${a.calls_limit}</td>
          <td>${a.prompt_tokens}</td>
          <td>${a.completion_tokens}</td>
          <td>${a.total_tokens} / ${a.tokens_limit}</td>
        </tr>`
      )
      .join("");
  }
}

function renderSources(sources) {
  el("sourceCountTag").textContent = `${sources.length} sources`;
  if (!sources.length) {
    el("sourcesList").innerHTML = '<div class="empty-state">No canonical sources registered.</div>';
    return;
  }
  el("sourcesList").innerHTML = sources
    .map(
      (s) => `
      <div class="source-item">
        <div class="task-top">
          <span class="cite-tag">[${escapeHtml(s.source_id)}]</span>
          <span class="mono-tag">${s.raw_urls.length} URL variant(s)</span>
        </div>
        <div class="task-label">${escapeHtml(s.title || s.canonical_url)}</div>
        <a class="source-url" href="${escapeHtml(s.canonical_url)}" target="_blank" rel="noopener">${escapeHtml(s.canonical_url)}</a>
        ${s.quotes.map((q) => `<div class="quote-snippet">${escapeHtml(q)}</div>`).join("")}
      </div>`
    )
    .join("");
}

function inspectSentence(sentenceAudit) {
  state.selectedSentenceIndex = sentenceAudit.index;
  document.querySelectorAll(".sentence-card").forEach((c) => {
    c.classList.toggle("selected", Number(c.dataset.index) === sentenceAudit.index);
  });

  el("sentenceInspector").innerHTML = `
    <h3>Sentence #${sentenceAudit.index} · <span class="pill ${sentenceAudit.status}">${sentenceAudit.status}</span></h3>
    <div class="score-grid">
      <div class="score-cell"><div class="lbl">Lexical</div><div class="val">${(sentenceAudit.lexical_score * 100).toFixed(0)}%</div></div>
      <div class="score-cell"><div class="lbl">Semantic</div><div class="val">${(sentenceAudit.semantic_score * 100).toFixed(0)}%</div></div>
      <div class="score-cell"><div class="lbl">Combined</div><div class="val">${(sentenceAudit.combined_score * 100).toFixed(0)}%</div></div>
    </div>
    <p class="task-detail"><strong>Auditor Note:</strong> ${escapeHtml(sentenceAudit.reason)}</p>
    <p class="task-detail"><strong>Cited IDs:</strong> ${sentenceAudit.cited_ids.length ? sentenceAudit.cited_ids.map((i) => `<span class="cite-tag">[${escapeHtml(i)}]</span>`).join(" ") : "None"}</p>
    ${
      sentenceAudit.best_quote
        ? `<div class="quote-snippet"><strong>Best Matched Quote (${escapeHtml(sentenceAudit.best_source_id || "")}):</strong><br/>${escapeHtml(sentenceAudit.best_quote)}</div>`
        : ""
    }
  `;
}

function renderAudit(audit, revisionAttempted) {
  const badge = el("gateBadge");
  badge.className = `gate-badge ${audit.decision}`;
  badge.textContent = audit.decision.toUpperCase();
  el("groundingRateText").textContent =
    `${(audit.grounding_rate * 100).toFixed(0)}% grounded` +
    (revisionAttempted ? " (after 1 revision pass)" : "");

  const c = audit.counts;
  el("auditCountsBar").innerHTML = `
    <span class="pill ok">ok: ${c.ok}</span>
    <span class="pill uncited">uncited: ${c.uncited}</span>
    <span class="pill unknown_id">unknown_id: ${c.unknown_id}</span>
    <span class="pill unsupported">unsupported: ${c.unsupported}</span>
  `;

  const stream = el("sentencesStream");
  if (!audit.sentences.length) {
    stream.innerHTML = '<div class="empty-state">No auditable sentences found.</div>';
    return;
  }

  stream.innerHTML = audit.sentences
    .map(
      (s) => `
      <div class="sentence-card ${s.status}" data-index="${s.index}">
        <div class="sentence-meta">
          <span>Sentence #${s.index}</span>
          <span class="pill ${s.status}">${s.status} · ${(s.combined_score * 100).toFixed(0)}%</span>
        </div>
        <div class="sentence-body">${highlightCitations(s.sentence)}</div>
      </div>`
    )
    .join("");

  stream.querySelectorAll(".sentence-card").forEach((card, idx) => {
    card.addEventListener("click", () => inspectSentence(audit.sentences[idx]));
  });

  // Auto-select first flagged sentence if any, else first sentence
  const firstFlagged = audit.sentences.find((s) => s.status !== "ok");
  inspectSentence(firstFlagged || audit.sentences[0]);
}

function renderTrace(events, planResult) {
  const box = el("schemaGateBox");
  if (planResult) {
    box.style.display = "block";
    box.innerHTML = `
      <strong>Planner Schema Gate:</strong> ${planResult.tasks.length} accepted task(s),
      ${planResult.retries_used} schema retry/retries,
      ${planResult.deduplicated_count} overlapping question(s) deduplicated.
    `;
  }
  el("traceTimeline").innerHTML = events
    .map(
      (e) => `
      <div class="trace-row">
        <div class="trace-row-head">
          <span>[${escapeHtml(e.stage.toUpperCase())}] ${escapeHtml(e.agent_id)} · ${escapeHtml(e.event_type)}</span>
          <span>${escapeHtml(e.timestamp.split("T")[1]?.slice(0, 8) || "")}</span>
        </div>
        <div>${escapeHtml(e.message)}</div>
      </div>`
    )
    .join("");
}

el("downloadTraceBtn").addEventListener("click", () => {
  if (!state.lastResult) return;
  const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `homio-trace-${state.lastResult.run_id}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

el("runForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const runBtn = el("runBtn");
  runBtn.disabled = true;
  runBtn.textContent = "Running Pipeline...";
  state.traceEvents = [];
  el("downloadTraceBtn").disabled = true;
  el("gateBadge").className = "gate-badge neutral";
  el("gateBadge").textContent = "RUNNING";
  el("groundingRateText").textContent = "Streaming live agent trace...";

  const payload = {
    question: el("questionInput").value.trim(),
    mode: state.mode,
    demo_scenario: el("scenarioSelect").value,
    max_tasks: Number(el("maxTasksInput").value) || 4,
    strict_blocking: el("strictBlockInput").checked,
    enable_revision: el("enableRevisionInput").checked,
    lexical_threshold: Number(el("lexThreshInput").value) || 0.22,
    semantic_threshold: Number(el("semThreshInput").value) || 0.28,
    llm_base_url: state.mode === "live" ? el("llmBaseUrlInput").value.trim() : null,
    llm_model: state.mode === "live" ? el("llmModelInput").value.trim() : null,
    llm_api_key: state.mode === "live" ? el("llmApiKeyInput").value.trim() || "ollama" : null,
  };

  try {
    const resp = await fetch("/api/run/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        const lines = block.split("\n");
        let eventName = "message";
        let dataLine = "";
        for (const line of lines) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);

        if (eventName === "progress") {
          state.traceEvents.push(parsed.event);
          renderTasks(parsed.snapshot.tasks);
          renderMetrics(parsed.snapshot.metrics);
          renderTrace(state.traceEvents, null);
        } else if (eventName === "complete") {
          const res = parsed.result;
          state.lastResult = res;
          renderTasks(res.tasks);
          renderMetrics(res.metrics);
          renderSources(res.sources);
          renderAudit(res.audit, res.revision_attempted);
          renderTrace(res.trace, res.plan);
          el("downloadTraceBtn").disabled = false;
        } else if (eventName === "error") {
          el("gateBadge").className = "gate-badge blocked";
          el("gateBadge").textContent = "ERROR";
          el("groundingRateText").textContent = parsed.detail || "Execution error";
        }
      }
    }
  } catch (err) {
    el("gateBadge").className = "gate-badge blocked";
    el("gateBadge").textContent = "ERROR";
    el("groundingRateText").textContent = String(err);
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = "Run Grounded Research";
  }
});

initConfig();
