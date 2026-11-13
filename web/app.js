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
    const parsed = new URL(String(raw), window.location.origin);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    // invalid URL
  }
  return "#";
}

function scheduleFetchJobs(delayMs = 150) {
  clearTimeout(state.fetchCoalesceTimer);
  state.fetchCoalesceTimer = setTimeout(() => {
    fetchJobs();
  }, delayMs);
}

const el = (id) => document.getElementById(id);

function escapeHtml(raw) {
  return String(raw ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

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
  state.totalPages = data.total_pages || 1;
  el("pagination-summary").textContent = `${data.total ?? 0} total results`;
  el("pagination-page-label").textContent = `Page ${data.page} of ${state.totalPages}`;
  el("btn-prev-page").disabled = data.page <= 1;
  el("btn-next-page").disabled = data.page >= state.totalPages;

  if (!data.items || data.items.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" class="empty-cell">No jobs match the current filters.</td></tr>';
    return;
  }

  tbody.innerHTML = data.items
    .map((job) => {
      const skillsHtml = (job.matched_skills || [])
        .slice(0, 4)
        .map((s) => `<span class="chip">${escapeHtml(s)}</span>`)
        .join("");
      const semPct = Math.round((job.semantic_similarity || 0) * 100);
      const srcStr = (job.sources && job.sources.length ? job.sources.join(", ") : job.source) || "Manual";
      return `
        <tr data-job-id="${escapeHtml(job.id)}">
          <td>
            <div class="role-title js-inspect" data-id="${escapeHtml(job.id)}">${escapeHtml(job.title)}</div>
            <div class="company-sub">${escapeHtml(job.company)} &bull; ${escapeHtml(job.primary_stack || "")}</div>
            <div class="chip-wrap">${skillsHtml}</div>
          </td>
          <td>
            <div>${escapeHtml(job.location)}</div>
            <div class="company-sub">${escapeHtml(job.country)} &bull; ${escapeHtml(job.work_modality)}</div>
          </td>
          <td>
            <span class="score-pill ${scoreClass(job.compatibility_score)}">${job.compatibility_score} / 100</span>
            <div class="company-sub">Strategic: ${job.strategic_score}</div>
          </td>
          <td>
            <div>${semPct}% semantic</div>
            <div class="company-sub">${escapeHtml(job.ai_model || "Engine")}</div>
          </td>
          <td>
            <span class="chip chip-muted">${escapeHtml(job.pipeline_stage)}</span>
          </td>
          <td>
            <div>${escapeHtml(formatPubDate(job.publication_date))}</div>
            <div class="company-sub">${escapeHtml(srcStr)}</div>
          </td>
          <td>
            <div class="row-actions">
              <button class="btn btn-secondary btn-sm js-inspect" data-id="${escapeHtml(job.id)}">Inspect</button>
              <button class="btn btn-ghost btn-sm js-quick-gen" data-id="${escapeHtml(job.id)}">CV+CL</button>
              <button class="btn btn-ghost btn-sm js-quick-archive" data-id="${escapeHtml(job.id)}">Archive</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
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

    const geminiPill = el("gemini-pill");
    geminiPill.textContent = status.gemini_configured ? "Gemini: Ready" : "Gemini: Key Missing";
    geminiPill.classList.toggle("online", Boolean(status.gemini_configured));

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
  el("modal-archetype").textContent = job.role_archetype || "GENERAL_SOFTWARE_ENG";
  el("modal-title").textContent = job.title;
  el("modal-company-meta").textContent = `${job.company} • ${job.location} (${job.country}) • ${job.work_modality} • Published ${formatPubDate(job.publication_date)}`;
  el("modal-compat-score").textContent = `${job.compatibility_score} / 100`;
  el("modal-strategic-score").textContent = `${job.strategic_score} / 100`;
  el("modal-semantic-score").textContent = `${Math.round((job.semantic_similarity || 0) * 100)}%`;
  el("modal-ai-model").textContent = job.ai_model || "Deterministic Engine";

  el("modal-apply-link").href = safeExternalUrl(job.url);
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

  el("modal-matched-skills").innerHTML = (job.matched_skills || []).length
    ? job.matched_skills.map((s) => `<span class="chip chip-emerald">${escapeHtml(s)}</span>`).join("")
    : '<span class="company-sub">None detected yet</span>';

  el("modal-missing-skills").innerHTML = (job.missing_skills || []).length
    ? job.missing_skills.map((s) => `<span class="chip chip-rose">${escapeHtml(s)}</span>`).join("")
    : '<span class="company-sub">No gaps flagged</span>';

  el("modal-benchmark").textContent = `Salary Benchmark: ${job.salary_benchmark || "N/A"} | Disclosed: ${job.salary_range || "Undisclosed"} | Min Experience: ${job.detected_min_years ?? 0} yrs`;

  const rej = el("modal-rejection-reason");
  if (job.rejection_reason) {
    rej.textContent = `Rejection Reason: ${job.rejection_reason}`;
    rej.classList.remove("hidden");
  } else {
    rej.classList.add("hidden");
  }

  el("modal-strengths").innerHTML = (job.strengths || []).length
    ? job.strengths.map((s) => `<li>${escapeHtml(s)}</li>`).join("")
    : "<li>Run AI evaluation to populate tailored strengths.</li>";

  const combinedGaps = [...(job.weaknesses || []), ...(job.red_flags || [])];
  el("modal-weaknesses").innerHTML = combinedGaps.length
    ? combinedGaps.map((w) => `<li>${escapeHtml(w)}</li>`).join("")
    : "<li>No critical blockers identified.</li>";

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
    const payload = JSON.parse(evt.data);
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
    const payload = JSON.parse(evt.data);
    if (payload.data) renderKPIs(payload.data);
  });

  source.addEventListener("job_updated", (evt) => {
    const payload = JSON.parse(evt.data);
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
