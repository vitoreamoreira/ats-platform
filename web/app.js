const DEFAULT_FILTERS = {
  tab: "ALL_ACTIVE",
  search: "",
  modality: "ALL",
  region: "ALL",
  archetype: "ALL",
  aiStatus: "ALL",
  minScore: 0,
  sortBy: "date_desc",
  pageSize: 25,
};

const state = {
  ...DEFAULT_FILTERS,
  page: 1,
  totalPages: 1,
  selectedJobId: null,
  activeWorkerAction: null,
  workers: {},
  jobsAbortController: null,
  searchDebounceTimer: null,
  fetchCoalesceTimer: null,
  lastLocalMutationAt: 0,
};

function safeExternalUrl(raw) {
  if (!raw) return "#";
  try {
    const parsed = new URL(String(raw).trim());
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    // Reject invalid or relative URLs so untrusted values cannot hit local API paths.
  }
  return "#";
}

function safeParseJson(raw) {
  if (typeof raw !== "string") return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function toSafeInt(value, fallback = 0) {
  const num = Number(value);
  return Number.isFinite(num) ? Math.round(num) : fallback;
}

function createEl(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== null && text !== undefined) {
    node.textContent = String(text);
  }
  return node;
}

function describeFunnelLayer(job) {
  const model = String(job?.ai_model || "").trim();
  const isCloud = Boolean(job?.evaluated_by_cloud) || /gemini/i.test(model);
  const isLlm = Boolean(job?.evaluated_by_llm);

  if (isCloud) {
    return {
      badge: "L3 Cloud • Gemini",
      className: "chip chip-sky",
      summary: "Layer 3: Cloud Gemini structured output (92-pt cap)",
    };
  }
  if (isLlm) {
    return {
      badge: "L2 Local • Ollama",
      className: "chip chip-emerald",
      summary: "Layer 2: Local Ollama structured extraction (92-pt cap)",
    };
  }
  if (job?.status === "REJECTED") {
    return {
      badge: "L1 Rules • Gate",
      className: "chip chip-rose",
      summary: "Layer 1: Deterministic domain / knockout gate",
    };
  }
  return {
    badge: "L1 Rules • Fallback",
    className: "chip chip-amber",
    summary: "Layer 1: Deterministic heuristic fallback (78-pt cap, pending LLM)",
  };
}

function scheduleFetchJobs(delayMs = 150) {
  clearTimeout(state.fetchCoalesceTimer);
  state.fetchCoalesceTimer = setTimeout(() => {
    fetchJobs();
  }, delayMs);
}

const el = (id) => document.getElementById(id);

function showToast(message) {
  const container = el("toast-container");
  const node = document.createElement("div");
  node.className = "toast";
  node.textContent = message;
  container.appendChild(node);
  setTimeout(() => node.remove(), 3800);
}

function setUIButtonState(button, busy, busyLabel = "Working...") {
  if (!button) return;
  if (busy) {
    if (!button.dataset.originalText) {
      button.dataset.originalText = button.textContent;
    }
    button.disabled = true;
    button.textContent = busyLabel;
  } else {
    button.disabled = false;
    if (button.dataset.originalText) {
      button.textContent = button.dataset.originalText;
    }
  }
}

function transitionModalState(open) {
  const overlay = el("job-modal-overlay");
  if (open) {
    overlay.classList.remove("hidden");
    overlay.setAttribute("aria-hidden", "false");
    document.body.classList.add("modal-open");
  } else {
    overlay.classList.add("hidden");
    overlay.setAttribute("aria-hidden", "true");
    document.body.classList.remove("modal-open");
    state.selectedJobId = null;
  }
}

function renderKPIs(kpis) {
  if (!kpis) return;
  el("kpi-approved").textContent = kpis.approved_active ?? 0;
  el("kpi-high-match").textContent = kpis.high_match_count ?? 0;
  el("kpi-ready").textContent = kpis.ready_to_apply_count ?? 0;
  el("kpi-sent").textContent = kpis.sent_count ?? 0;
  el("kpi-interviews").textContent = (kpis.interview_count ?? 0) + (kpis.offer_count ?? 0);
  el("kpi-pending-ai").textContent = kpis.pending_ai_count ?? 0;
  el("kpi-avg-score").textContent = `${kpis.avg_compatibility_score ?? 0}%`;

  el("pill-count-active").textContent = kpis.approved_active ?? 0;
  el("pill-count-todo").textContent = kpis.todo_count ?? 0;
  el("pill-count-ready").textContent = kpis.ready_to_apply_count ?? 0;
  el("pill-count-sent").textContent = kpis.sent_count ?? 0;
  el("pill-count-interview").textContent = kpis.interview_count ?? 0;
  el("pill-count-quarantine").textContent = kpis.quarantine_count ?? 0;
  el("pill-count-rejected").textContent = kpis.rejected_count ?? 0;
  el("pill-count-all").textContent = kpis.total_jobs ?? 0;
}

function scoreClass(score) {
  if (score >= 75) return "score-high";
  if (score >= 58) return "score-mid";
  return "score-low";
}

function formatPubDate(raw) {
  if (!raw) return "Unknown";
  return String(raw).slice(0, 10);
}

function renderJobsTable(data) {
  const tbody = el("jobs-tbody");
  state.totalPages = toSafeInt(data.total_pages, 1) || 1;
  el("pagination-summary").textContent = `${toSafeInt(data.total, 0)} total results`;
  el("pagination-page-label").textContent = `Page ${toSafeInt(data.page, 1)} of ${state.totalPages}`;
  el("btn-prev-page").disabled = toSafeInt(data.page, 1) <= 1;
  el("btn-next-page").disabled = toSafeInt(data.page, 1) >= state.totalPages;

  if (!data.items || data.items.length === 0) {
    const emptyRow = document.createElement("tr");
    const emptyCell = createEl("td", "empty-cell", "No jobs match the current filters.");
    emptyCell.colSpan = 7;
    emptyRow.appendChild(emptyCell);
    tbody.replaceChildren(emptyRow);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const job of data.items) {
    const jobId = String(job.id ?? "");
    const compatScore = toSafeInt(job.compatibility_score, 0);
    const strategicScore = toSafeInt(job.strategic_score, 0);
    const semPct = Math.round((Number(job.semantic_similarity) || 0) * 100);
    const srcStr =
      Array.isArray(job.sources) && job.sources.length
        ? job.sources.join(", ")
        : job.source || "Manual";
    const funnel = describeFunnelLayer(job);

    const tr = document.createElement("tr");
    tr.dataset.jobId = jobId;

    // Role & Company
    const roleTd = document.createElement("td");
    const roleTitle = createEl("div", "role-title js-inspect", job.title || "Untitled Role");
    roleTitle.dataset.id = jobId;
    const companySub = createEl(
      "div",
      "company-sub",
      job.primary_stack ? `${job.company || "Unknown Company"} • ${job.primary_stack}` : job.company || "Unknown Company"
    );
    const skillsWrap = createEl("div", "chip-wrap");
    for (const skill of (job.matched_skills || []).slice(0, 4)) {
      skillsWrap.appendChild(createEl("span", "chip", skill));
    }
    roleTd.append(roleTitle, companySub, skillsWrap);

    // Location & Modality
    const locTd = document.createElement("td");
    locTd.append(
      createEl("div", "", job.location || "Remote"),
      createEl("div", "company-sub", `${job.country || "Unknown"} • ${job.work_modality || "UNKNOWN"}`)
    );

    // Compatibility Score
    const scoreTd = document.createElement("td");
    scoreTd.append(
      createEl("span", `score-pill ${scoreClass(compatScore)}`, `${compatScore} / 100`),
      createEl("div", "company-sub", `Strategic: ${strategicScore}`)
    );

    // Technical Match & Hybrid Funnel Layer
    const matchTd = document.createElement("td");
    const layerBadge = createEl("span", `${funnel.className} funnel-chip`, funnel.badge);
    layerBadge.title = funnel.summary;
    matchTd.append(
      createEl("div", "", `${semPct}% semantic`),
      layerBadge,
      createEl("div", "company-sub", job.ai_model || "Deterministic Engine")
    );

    // Pipeline Stage
    const stageTd = document.createElement("td");
    stageTd.appendChild(createEl("span", "chip chip-muted", job.pipeline_stage || "TODO"));

    // Published & Source
    const pubTd = document.createElement("td");
    pubTd.append(
      createEl("div", "", formatPubDate(job.publication_date)),
      createEl("div", "company-sub", srcStr)
    );

    // Actions
    const actionsTd = document.createElement("td");
    const actionsWrap = createEl("div", "row-actions");

    const inspectBtn = createEl("button", "btn btn-secondary btn-sm js-inspect", "Inspect");
    inspectBtn.type = "button";
    inspectBtn.dataset.id = jobId;

    const genBtn = createEl("button", "btn btn-ghost btn-sm js-quick-gen", "CV+CL");
    genBtn.type = "button";
    genBtn.dataset.id = jobId;

    const archBtn = createEl("button", "btn btn-ghost btn-sm js-quick-archive", "Archive");
    archBtn.type = "button";
    archBtn.dataset.id = jobId;

    actionsWrap.append(inspectBtn, genBtn, archBtn);
    actionsTd.appendChild(actionsWrap);

    tr.append(roleTd, locTd, scoreTd, matchTd, stageTd, pubTd, actionsTd);
    fragment.appendChild(tr);
  }

  tbody.replaceChildren(fragment);
}

async function fetchJobs() {
  if (state.jobsAbortController) {
    state.jobsAbortController.abort();
  }
  state.jobsAbortController = new AbortController();

  const params = new URLSearchParams({
    tab: state.tab,
    search: state.search,
    min_score: String(state.minScore),
    modality: state.modality,
    region: state.region,
    archetype: state.archetype,
    ai_status: state.aiStatus,
    sort_by: state.sortBy,
    page: String(state.page),
    page_size: String(state.pageSize),
  });

  try {
    const resp = await fetch(`/api/jobs?${params.toString()}`, {
      signal: state.jobsAbortController.signal,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    renderJobsTable(data);
    if (data.kpis) renderKPIs(data.kpis);
  } catch (err) {
    if (err.name === "AbortError") return;
    showToast(`Failed to load jobs: ${err.message}`);
  }
}

async function fetchStatus() {
  try {
    const resp = await fetch("/api/status");
    if (!resp.ok) return;
    const status = await resp.json();

    const ollamaReady = Boolean(status.ollama_online && status.ollama_model_installed !== false);
    const ollamaPill = el("ollama-pill");
    if (status.ollama_online && status.ollama_model_installed === false) {
      ollamaPill.textContent = `Ollama: Model Missing (${status.ollama_model})`;
      ollamaPill.classList.remove("online");
    } else if (status.ollama_online) {
      ollamaPill.textContent = `Ollama: Online (${status.ollama_model})`;
      ollamaPill.classList.add("online");
    } else {
      ollamaPill.textContent = "Ollama: Offline";
      ollamaPill.classList.remove("online");
    }

    const geminiReady = Boolean(status.gemini_configured);
    const geminiPill = el("gemini-pill");
    geminiPill.textContent = geminiReady ? "Gemini: Ready" : "Gemini: Key Missing";
    geminiPill.classList.toggle("online", geminiReady);

    const funnelPill = el("funnel-pill");
    if (funnelPill) {
      if (ollamaReady && geminiReady) {
        funnelPill.textContent = "Funnel: L1 -> L2 -> L3 Active";
        funnelPill.classList.add("online");
      } else if (ollamaReady) {
        funnelPill.textContent = "Funnel: L1 -> L2 Local (Cloud Fallback)";
        funnelPill.classList.add("online");
      } else if (geminiReady) {
        funnelPill.textContent = "Funnel: L1 -> L3 Cloud (Local Offline)";
        funnelPill.classList.add("online");
      } else {
        funnelPill.textContent = "Funnel: L1 Heuristic Fallback";
        funnelPill.classList.remove("online");
      }
      if (status.hybrid_funnel && Number.isFinite(Number(status.hybrid_funnel.gemini_min_local_score))) {
        const groundingText = status.hybrid_funnel.search_grounding_enabled ? "ON" : "OFF";
        funnelPill.title = `Gemini escalation threshold: ${toSafeInt(status.hybrid_funnel.gemini_min_local_score, 70)} | Search grounding: ${groundingText}`;
      }
    }

    if (status.kpis) renderKPIs(status.kpis);
    state.workers = { ...(status.workers || {}) };
    syncWorkerBanner(state.workers);
  } catch {
    // Non-fatal status check failure
  }
}

function syncWorkerBanner(workersMap) {
  const banner = el("worker-banner");
  const text = el("worker-banner-text");
  let active = null;
  for (const w of Object.values(workersMap)) {
    if (w && (w.status === "RUNNING" || w.status === "CANCELLING")) {
      active = w;
      break;
    }
  }
  if (active) {
    state.activeWorkerAction = active.action;
    banner.classList.remove("hidden");
    text.textContent = `[${active.action.toUpperCase()} - ${active.status}] ${active.message || ""}`;
  } else {
    state.activeWorkerAction = null;
    banner.classList.add("hidden");
  }
}

function renderJobModal(job) {
  state.selectedJobId = job.id;
  const funnel = describeFunnelLayer(job);
  el("modal-archetype").textContent = job.role_archetype || "GENERAL_SOFTWARE_ENG";
  el("modal-title").textContent = job.title || "Untitled Role";
  el("modal-company-meta").textContent = `${job.company || "Unknown Company"} • ${job.location || "Remote"} (${job.country || "Unknown"}) • ${job.work_modality || "UNKNOWN"} • Published ${formatPubDate(job.publication_date)}`;
  el("modal-compat-score").textContent = `${toSafeInt(job.compatibility_score, 0)} / 100`;
  el("modal-strategic-score").textContent = `${toSafeInt(job.strategic_score, 0)} / 100`;
  el("modal-semantic-score").textContent = `${Math.round((Number(job.semantic_similarity) || 0) * 100)}%`;

  const funnelBadge = el("modal-funnel-badge");
  funnelBadge.className = funnel.className;
  funnelBadge.textContent = funnel.badge;
  funnelBadge.title = funnel.summary;
  el("modal-ai-model").textContent = job.ai_model || "Deterministic Engine";

  const applyLink = el("modal-apply-link");
  const safeHref = safeExternalUrl(job.url);
  applyLink.href = safeHref;
  applyLink.setAttribute("aria-disabled", safeHref === "#" ? "true" : "false");
  applyLink.classList.toggle("disabled", safeHref === "#");

  el("modal-stage-select").value = job.pipeline_stage || "TODO";
  el("modal-notes").value = job.notes || "";
  el("modal-description").textContent = job.description || "No job description stored.";

  const pdfWrap = el("modal-pdf-links");
  const cvLink = el("link-download-cv");
  const clLink = el("link-download-cl");
  if (job.cv_path || job.cover_letter_path) {
    pdfWrap.classList.remove("hidden");
    cvLink.href = `/api/job/${encodeURIComponent(job.id)}/download/cv`;
    clLink.href = `/api/job/${encodeURIComponent(job.id)}/download/cover_letter`;
  } else {
    pdfWrap.classList.add("hidden");
  }

  const matchedWrap = el("modal-matched-skills");
  if (Array.isArray(job.matched_skills) && job.matched_skills.length > 0) {
    matchedWrap.replaceChildren(
      ...job.matched_skills.map((s) => createEl("span", "chip chip-emerald", s))
    );
  } else {
    matchedWrap.replaceChildren(createEl("span", "company-sub", "None detected yet"));
  }

  const missingWrap = el("modal-missing-skills");
  if (Array.isArray(job.missing_skills) && job.missing_skills.length > 0) {
    missingWrap.replaceChildren(
      ...job.missing_skills.map((s) => createEl("span", "chip chip-rose", s))
    );
  } else {
    missingWrap.replaceChildren(createEl("span", "company-sub", "No gaps flagged"));
  }

  el("modal-benchmark").textContent = `Salary Benchmark: ${job.salary_benchmark || "N/A"} | Disclosed: ${job.salary_range || "Undisclosed"} | Min Experience: ${Number(job.detected_min_years) || 0} yrs`;

  const reasoningEl = el("modal-ai-reasoning");
  reasoningEl.textContent = job.ai_reasoning
    ? `${funnel.summary} | ${job.ai_reasoning}`
    : funnel.summary;

  const rej = el("modal-rejection-reason");
  if (job.rejection_reason) {
    rej.textContent = `Rejection Reason: ${job.rejection_reason}`;
    rej.classList.remove("hidden");
  } else {
    rej.classList.add("hidden");
  }

  const strengthsList = el("modal-strengths");
  if (Array.isArray(job.strengths) && job.strengths.length > 0) {
    strengthsList.replaceChildren(...job.strengths.map((s) => createEl("li", "", s)));
  } else {
    strengthsList.replaceChildren(
      createEl("li", "", "Run AI evaluation to populate tailored strengths.")
    );
  }

  const weaknessesList = el("modal-weaknesses");
  const combinedGaps = [
    ...(Array.isArray(job.weaknesses) ? job.weaknesses : []),
    ...(Array.isArray(job.red_flags) ? job.red_flags : []),
  ];
  if (combinedGaps.length > 0) {
    weaknessesList.replaceChildren(...combinedGaps.map((w) => createEl("li", "", w)));
  } else {
    weaknessesList.replaceChildren(createEl("li", "", "No critical blockers identified."));
  }

  const prepSection = el("modal-prep-section");
  if (job.interview_prep_guide) {
    prepSection.classList.remove("hidden");
    el("modal-prep-text").textContent = job.interview_prep_guide;
  } else {
    prepSection.classList.add("hidden");
  }

  transitionModalState(true);
}

async function openJobDetail(jobId) {
  try {
    const resp = await fetch(`/api/job/${encodeURIComponent(jobId)}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const job = await resp.json();
    renderJobModal(job);
  } catch (err) {
    showToast(`Failed to open job: ${err.message}`);
  }
}

async function postJson(url, body = {}) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function initSSE() {
  const pill = el("sse-indicator");
  const label = el("sse-label");
  const source = new EventSource("/api/events/stream");

  source.addEventListener("connected", () => {
    pill.className = "sse-pill sse-live";
    label.textContent = "Live SSE";
  });

  source.addEventListener("worker_state", (evt) => {
    const payload = safeParseJson(evt.data);
    const w = payload.data || {};
    if (w.action) {
      state.workers[w.action] = w;
    }
    syncWorkerBanner(state.workers);
    if (w.status === "COMPLETED" || w.status === "ERROR" || w.status === "CANCELLED") {
      showToast(`Worker ${w.action}: ${w.message}`);
      scheduleFetchJobs(120);
      fetchStatus();
    }
  });

  source.addEventListener("kpis_updated", (evt) => {
    const payload = safeParseJson(evt.data);
    if (payload.data) renderKPIs(payload.data);
  });

  source.addEventListener("job_updated", (evt) => {
    const payload = safeParseJson(evt.data);
    if (Date.now() - state.lastLocalMutationAt < 1000) {
      return;
    }
    scheduleFetchJobs(150);
    if (state.selectedJobId && payload.data && payload.data.id === state.selectedJobId) {
      openJobDetail(state.selectedJobId);
    }
  });

  source.onerror = () => {
    pill.className = "sse-pill sse-error";
    label.textContent = "SSE Reconnecting...";
  };
}

function syncFilterControlsFromState() {
  document.querySelectorAll(".stage-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === state.tab);
  });
  el("filter-search").value = state.search;
  el("filter-modality").value = state.modality;
  el("filter-region").value = state.region;
  el("filter-archetype").value = state.archetype;
  el("filter-ai-status").value = state.aiStatus;
  el("filter-min-score").value = String(state.minScore);
  el("filter-sort").value = state.sortBy;
  el("filter-page-size").value = String(state.pageSize);
}

function resetFilters() {
  Object.assign(state, DEFAULT_FILTERS, { page: 1 });
  syncFilterControlsFromState();
  fetchJobs();
  showToast("Filters reset to defaults.");
}

function bindEvents() {
  document.querySelectorAll(".stage-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".stage-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.tab = btn.dataset.tab;
      state.page = 1;
      fetchJobs();
    });
  });

  el("filter-search").addEventListener("input", (e) => {
    clearTimeout(state.searchDebounceTimer);
    state.searchDebounceTimer = setTimeout(() => {
      state.search = e.target.value.trim();
      state.page = 1;
      fetchJobs();
    }, 220);
  });

  el("filter-modality").addEventListener("change", (e) => {
    state.modality = e.target.value;
    state.page = 1;
    fetchJobs();
  });

  el("filter-region").addEventListener("change", (e) => {
    state.region = e.target.value;
    state.page = 1;
    fetchJobs();
  });

  el("filter-archetype").addEventListener("change", (e) => {
    state.archetype = e.target.value;
    state.page = 1;
    fetchJobs();
  });

  el("filter-ai-status").addEventListener("change", (e) => {
    state.aiStatus = e.target.value;
    state.page = 1;
    fetchJobs();
  });

  el("filter-min-score").addEventListener("change", (e) => {
    state.minScore = Number(e.target.value);
    state.page = 1;
    fetchJobs();
  });

  el("filter-sort").addEventListener("change", (e) => {
    state.sortBy = e.target.value;
    state.page = 1;
    fetchJobs();
  });

  el("filter-page-size").addEventListener("change", (e) => {
    state.pageSize = Number(e.target.value);
    state.page = 1;
    fetchJobs();
  });

  el("btn-reset-filters").addEventListener("click", resetFilters);

  el("btn-prev-page").addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      fetchJobs();
    }
  });

  el("btn-next-page").addEventListener("click", () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      fetchJobs();
    }
  });

  el("jobs-tbody").addEventListener("click", async (e) => {
    const inspectBtn = e.target.closest(".js-inspect");
    if (inspectBtn) {
      await openJobDetail(inspectBtn.dataset.id);
      return;
    }

    const genBtn = e.target.closest(".js-quick-gen");
    if (genBtn) {
      setUIButtonState(genBtn, true, "PDF...");
      try {
        const res = await postJson(`/api/job/${encodeURIComponent(genBtn.dataset.id)}/generate_application`);
        state.lastLocalMutationAt = Date.now();
        showToast(`Generated 1-page CV (${res.cv_pages}p) & Cover Letter (${res.cover_letter_pages}p).`);
        scheduleFetchJobs(80);
      } catch (err) {
        showToast(`Generation failed: ${err.message}`);
      } finally {
        setUIButtonState(genBtn, false);
      }
      return;
    }

    const archBtn = e.target.closest(".js-quick-archive");
    if (archBtn) {
      try {
        await postJson(`/api/job/${encodeURIComponent(archBtn.dataset.id)}/archive`, { archived: true });
        state.lastLocalMutationAt = Date.now();
        showToast("Job archived.");
        scheduleFetchJobs(80);
      } catch (err) {
        showToast(`Archive failed: ${err.message}`);
      }
    }
  });

  // Modal close handlers: Close buttons, Backdrop click, and Escape key
  el("btn-close-modal").addEventListener("click", () => transitionModalState(false));
  el("btn-close-modal-footer").addEventListener("click", () => transitionModalState(false));
  el("job-modal-overlay").addEventListener("click", (e) => {
    if (e.target === el("job-modal-overlay")) {
      transitionModalState(false);
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el("job-modal-overlay").classList.contains("hidden")) {
      transitionModalState(false);
    }
  });

  el("modal-apply-link").addEventListener("click", (e) => {
    if (e.currentTarget.getAttribute("aria-disabled") === "true") {
      e.preventDefault();
      showToast("No valid external posting URL is available.");
    }
  });

  el("btn-save-stage").addEventListener("click", async (e) => {
    if (!state.selectedJobId) return;
    const btn = e.currentTarget;
    setUIButtonState(btn, true, "Saving...");
    try {
      const updated = await postJson(`/api/job/${encodeURIComponent(state.selectedJobId)}/update`, {
        pipeline_stage: el("modal-stage-select").value,
        notes: el("modal-notes").value,
      });
      state.lastLocalMutationAt = Date.now();
      renderJobModal(updated);
      scheduleFetchJobs(80);
      showToast("Job stage and notes saved.");
    } catch (err) {
      showToast(`Save failed: ${err.message}`);
    } finally {
      setUIButtonState(btn, false);
    }
  });

  el("btn-generate-docs").addEventListener("click", async (e) => {
    if (!state.selectedJobId) return;
    const btn = e.currentTarget;
    setUIButtonState(btn, true, "Compiling PDFs...");
    try {
      const res = await postJson(`/api/job/${encodeURIComponent(state.selectedJobId)}/generate_application`);
      state.lastLocalMutationAt = Date.now();
      renderJobModal(res.job);
      scheduleFetchJobs(80);
      showToast(`1-Page PDFs compiled (CV: ${res.cv_pages}p, CL: ${res.cover_letter_pages}p).`);
    } catch (err) {
      showToast(`Compilation error: ${err.message}`);
    } finally {
      setUIButtonState(btn, false);
    }
  });

  el("btn-reevaluate-local").addEventListener("click", async (e) => {
    if (!state.selectedJobId) return;
    const btn = e.currentTarget;
    setUIButtonState(btn, true, "Evaluating...");
    try {
      const updated = await postJson(`/api/job/${encodeURIComponent(state.selectedJobId)}/revaluate`, {
        engine: "auto",
      });
      state.lastLocalMutationAt = Date.now();
      renderJobModal(updated);
      scheduleFetchJobs(80);
      showToast(`Re-evaluated (${updated.compatibility_score}/100).`);
    } catch (err) {
      showToast(`Evaluation error: ${err.message}`);
    } finally {
      setUIButtonState(btn, false);
    }
  });

  el("btn-reextract").addEventListener("click", async (e) => {
    if (!state.selectedJobId) return;
    const btn = e.currentTarget;
    setUIButtonState(btn, true, "Fetching...");
    try {
      const updated = await postJson(`/api/job/${encodeURIComponent(state.selectedJobId)}/reextract`);
      state.lastLocalMutationAt = Date.now();
      renderJobModal(updated);
      showToast("Description refreshed from URL.");
    } catch (err) {
      showToast(`URL fetch error: ${err.message}`);
    } finally {
      setUIButtonState(btn, false);
    }
  });

  el("btn-interview-prep").addEventListener("click", async (e) => {
    if (!state.selectedJobId) return;
    const btn = e.currentTarget;
    setUIButtonState(btn, true, "Generating...");
    try {
      const updated = await postJson(`/api/job/${encodeURIComponent(state.selectedJobId)}/interview_prep`);
      state.lastLocalMutationAt = Date.now();
      renderJobModal(updated);
      showToast("Interview Prep dossier ready.");
    } catch (err) {
      showToast(`Interview Prep error: ${err.message}`);
    } finally {
      setUIButtonState(btn, false);
    }
  });

  document.querySelectorAll("[data-worker]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.worker;
      try {
        const res = await postJson(`/api/workers/${encodeURIComponent(action)}/start`);
        if (res.started) {
          showToast(`Started worker: ${action}`);
        } else {
          showToast(`Worker ${action} is already running.`);
        }
        if (res.worker && res.worker.action) {
          state.workers[res.worker.action] = res.worker;
        }
        syncWorkerBanner(state.workers);
      } catch (err) {
        showToast(`Worker failed to start: ${err.message}`);
      }
    });
  });

  el("btn-worker-stop").addEventListener("click", async () => {
    if (!state.activeWorkerAction) return;
    try {
      await postJson(`/api/workers/${encodeURIComponent(state.activeWorkerAction)}/stop`);
      showToast(`Cancellation requested for ${state.activeWorkerAction}.`);
    } catch (err) {
      showToast(`Stop request failed: ${err.message}`);
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  syncFilterControlsFromState();
  bindEvents();
  initSSE();
  fetchStatus();
  fetchJobs();
});
