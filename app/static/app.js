const state = {
  activeDocId: null,
  activeDetail: null,
  documents: [],
  profiles: [],
  samples: [],
  evalImages: [],
  modelHistory: [],
  attachedImageDataUrl: null,
  attachedImageName: null,
  showTimingDetails: false,
  timerInterval: null,
  timerStartMs: 0,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, type = "ok") {
  const el = $("toastBanner");
  el.textContent = msg;
  el.className = `toast ${type === "error" ? "toast-error" : "toast-ok"}`;
  el.style.display = "block";
  setTimeout(() => {
    el.style.display = "none";
  }, 5500);
}

function statusBadgeClass(status) {
  const s = (status || "").toUpperCase();
  if (["PASS", "ACCEPTABLE", "COMPLETE", "COMPUTED", "ANSWERED", "PROCESSED"].includes(s)) return "badge-pass";
  if (["FAIL", "UNACCEPTABLE", "ERROR"].includes(s)) return "badge-fail";
  if (["REVIEW", "INCOMPLETE", "PARTIAL", "LOW_CONFIDENCE"].includes(s)) return "badge-review";
  if (["NOT_RUN", "UNAVAILABLE", "UNSUPPORTED", "CLARIFICATION_REQUIRED"].includes(s)) return "badge-muted";
  return "badge-info";
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatMarkdownSafe(str) {
  return escapeHtml(str)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function updateRuntimeBanner(llama) {
  const dot = $("runtimeDot");
  const txt = $("runtimeText");
  const btnStart = $("btnStartModel");
  const btnStop = $("btnStopModel");

  const st = llama?.status || "offline";
  dot.className = `dot dot-${st === "online" ? "online" : st === "loading" ? "loading" : "offline"}`;
  txt.textContent = `llama-server (${llama?.model_name || "AuditV4"}): ${st.toUpperCase()}`;

  if (st === "online" || st === "loading") {
    btnStart.style.display = "none";
    btnStop.style.display = llama?.managed_pid ? "inline-flex" : "none";
  } else {
    btnStart.style.display = "inline-flex";
    btnStop.style.display = "none";
  }
}

async function refreshStatus(initial = false) {
  try {
    const data = await apiJson("/api/status");
    updateRuntimeBanner(data.llama_server);

    if (initial) {
      state.profiles = data.profiles || [];
      state.samples = data.samples || [];
      state.evalImages = data.eval_images || [];

      const profileOpts = state.profiles
        .map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`)
        .join("");
      $("sampleProfile").innerHTML = profileOpts;
      $("rerunProfile").innerHTML = profileOpts;

      $("sampleSelect").innerHTML = state.samples
        .map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`)
        .join("");
      if (state.samples.includes("valid_statement.json")) {
        $("sampleSelect").value = "valid_statement.json";
      }

      $("evalImageSelect").innerHTML =
        `<option value="">Or pick evaluation image...</option>` +
        state.evalImages
          .map((img) => `<option value="${escapeHtml(img)}">${escapeHtml(img)}</option>`)
          .join("");

      if (data.default_system_prompt && !$("modelSystemPrompt").value) {
        $("modelSystemPrompt").value = data.default_system_prompt;
      }
    }
  } catch (err) {
    updateRuntimeBanner({ status: "offline" });
  }
}

async function refreshDocuments(selectDocId = null) {
  const data = await apiJson("/api/documents");
  state.documents = data.documents || [];
  renderDocumentList();
  populateDocSelectors();

  const targetId = selectDocId || state.activeDocId || (state.documents[0]?.document_id ?? null);
  if (targetId && state.documents.some((d) => d.document_id === targetId)) {
    await selectDocument(targetId);
  }
}

function renderDocumentList() {
  const container = $("docList");
  if (!state.documents.length) {
    container.innerHTML = `<div class="empty-state">No documents ingested yet. Run a sample or upload a statement.</div>`;
    return;
  }
  container.innerHTML = state.documents
    .map((d) => {
      const isActive = d.document_id === state.activeDocId ? "active" : "";
      return `
        <div class="doc-card ${isActive}" data-doc-id="${escapeHtml(d.document_id)}">
          <div class="doc-card-top">
            <span class="doc-card-id">${escapeHtml(d.document_id)} <span class="muted">v${d.current_version}</span></span>
            <span class="badge ${statusBadgeClass(d.overall_audit_status)}">${escapeHtml(d.overall_audit_status)}</span>
          </div>
          <div class="doc-card-sub">
            ${escapeHtml(d.currency)} · ${d.transaction_count ?? 0} txns · Var: ${escapeHtml(d.closing_balance_variance ?? "—")}
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".doc-card").forEach((el) => {
    el.addEventListener("click", () => selectDocument(el.dataset.docId));
  });
}

function populateDocSelectors() {
  const opts = state.documents
    .map((d) => `<option value="${escapeHtml(d.document_id)}">${escapeHtml(d.document_id)} (${escapeHtml(d.overall_audit_status)})</option>`)
    .join("");
  $("qaCompareDoc").innerHTML = `<option value="">(None)</option>` + opts;
  $("chatDocSelect").innerHTML = `<option value="">(None — attach a file or ask a banking audit question)</option>` + opts;
  if (state.activeDocId && state.documents.some((d) => d.document_id === state.activeDocId)) {
    $("chatDocSelect").value = state.activeDocId;
  }
  $("taxDocSelect").innerHTML = `<option value="">(None — use context box below)</option>` + opts;
  $("cmpLeft").innerHTML = opts;
  $("cmpRight").innerHTML = opts;
  if (state.documents.length >= 2) {
    $("cmpRight").selectedIndex = 1;
  }
}

async function selectDocument(docId, pipelineSteps = null) {
  state.activeDocId = docId;
  renderDocumentList();
  $("qaActiveDoc").textContent = docId;

  const detail = await apiJson(`/api/documents/${encodeURIComponent(docId)}/detail`);
  state.activeDetail = detail;
  renderDashboard(detail, pipelineSteps);
}

function renderDashboard(detail, pipelineSteps = null) {
  $("dashboardEmpty").style.display = "none";
  $("dashboardContent").style.display = "block";

  const doc = detail.document || {};
  const run = detail.current_audit_run || {};
  const sum = detail.financial_summary || {};
  const findings = detail.audit_findings || [];

  $("dashDocId").textContent = doc.document_id || "—";
  const overall = run.overall_audit_status || "NOT_RUN";
  const auditBadge = $("dashAuditBadge");
  auditBadge.textContent = overall;
  auditBadge.className = `badge ${statusBadgeClass(overall)}`;

  $("dashVersionBadge").textContent = `v${doc.version ?? 1}`;
  const qualBadge = $("dashQualityBadge");
  qualBadge.textContent = `${doc.extraction_status || "?"} / ${doc.data_quality_status || "?"}`;
  qualBadge.className = `badge ${statusBadgeClass(doc.data_quality_status)}`;

  $("dashMeta").textContent =
    `Account: ${doc.account_reference || "N/A"} · Currency: ${doc.currency || "N/A"} · Method: ${doc.extraction_method || "N/A"} · Profile: ${run.profile_name || "N/A"}`;

  if (run.profile_name && state.profiles.includes(run.profile_name)) {
    $("rerunProfile").value = run.profile_name;
  }
  $("btnDownloadReport").href = `/api/documents/${encodeURIComponent(doc.document_id)}/report`;

  const steps = pipelineSteps || [
    { step: "ingest", label: "Document Ingest", status: doc.extraction_status || "DONE", detail: `${doc.extraction_method} | v${doc.version}` },
    { step: "validate", label: "3-Layer Validation", status: doc.data_quality_status || "DONE", detail: `Quality=${doc.data_quality_status}` },
    { step: "compute", label: "Decimal Computation", status: "COMPUTED", detail: `Variance=${sum.closing_balance_variance ?? "N/A"}` },
    { step: "audit", label: `Audit (${run.profile_name || "—"})`, status: overall, detail: JSON.stringify(run.status_counts || {}) },
  ];
  $("pipelineStrip").innerHTML = steps
    .map(
      (s) => `
      <div class="pipe-step">
        <div class="pipe-step-top">
          <span>${escapeHtml(s.label)}</span>
          <span class="badge ${statusBadgeClass(s.status)}">${escapeHtml(s.status)}</span>
        </div>
        <div class="pipe-step-detail">${escapeHtml(s.detail)}</div>
      </div>`
    )
    .join("");

  const curr = sum.currency || doc.currency || "";
  const kpis = [
    ["Opening Balance", sum.opening_balance != null ? `${curr} ${sum.opening_balance}` : "N/A"],
    ["Total Credits", sum.total_credits != null ? `${curr} ${sum.total_credits}` : "N/A"],
    ["Total Debits", sum.total_debits != null ? `${curr} ${sum.total_debits}` : "N/A"],
    ["Net Movement", sum.net_movement != null ? `${curr} ${sum.net_movement}` : "N/A"],
    ["Calc / Rep Closing", `${sum.calculated_closing_balance ?? "N/A"} / ${sum.reported_closing_balance ?? "N/A"}`],
    ["Closing Variance", sum.closing_balance_variance != null ? `${curr} ${sum.closing_balance_variance}` : "N/A"],
  ];
  $("kpiGrid").innerHTML = kpis
    .map(
      ([label, val]) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(label)}</div>
        <div class="kpi-value">${escapeHtml(val)}</div>
      </div>`
    )
    .join("");

  $("findingsSubtitle").textContent = `${findings.length} rule(s) evaluated in ${run.audit_run_id || "—"}`;
  $("findingsBody").innerHTML = findings
    .map(
      (f) => `
      <tr>
        <td><strong>${escapeHtml(f.rule_id)}</strong><br><span class="muted">${escapeHtml(f.rule_name)}</span></td>
        <td><span class="badge ${statusBadgeClass(f.status)}">${escapeHtml(f.status)}</span></td>
        <td>${escapeHtml(f.severity)}</td>
        <td>
          <div class="muted">Exp: <code>${escapeHtml(JSON.stringify(f.expected_value))}</code></div>
          <div class="muted">Act: <code>${escapeHtml(JSON.stringify(f.actual_value))}</code></div>
          <div class="muted">Var: <code>${escapeHtml(JSON.stringify(f.variance))}</code></div>
        </td>
        <td>
          <div>${escapeHtml(f.summary)}</div>
          <div class="muted">Reason: <code>${escapeHtml(f.reason_code)}</code> · Refs: <code>${escapeHtml((f.evidence_refs || []).map((r) => (typeof r === "string" ? r : JSON.stringify(r))).join(", ") || "—")}</code></div>
        </td>
      </tr>`
    )
    .join("");

  renderTransactionsTable(detail.transactions || []);
}

function renderTransactionsTable(txns) {
  const q = ($("txnFilterInput").value || "").trim().toLowerCase();
  const filtered = q
    ? txns.filter((t) =>
        `${t.transaction_id} ${t.date} ${t.description} ${t.reference || ""}`.toLowerCase().includes(q)
      )
    : txns;

  if (!filtered.length) {
    $("txnsBody").innerHTML = `<tr><td colspan="8" class="empty-state">No transactions match.</td></tr>`;
    return;
  }

  $("txnsBody").innerHTML = filtered
    .map(
      (t) => `
      <tr>
        <td><code>${escapeHtml(t.transaction_id)}</code></td>
        <td>${escapeHtml(t.date)}</td>
        <td>${escapeHtml(t.description)}</td>
        <td><code>${escapeHtml(t.reference || "—")}</code></td>
        <td class="num">${escapeHtml(t.debit ?? "—")}</td>
        <td class="num">${escapeHtml(t.credit ?? "—")}</td>
        <td class="num">${escapeHtml(t.running_balance ?? "—")}</td>
        <td class="num">${t.extraction_confidence != null ? Number(t.extraction_confidence).toFixed(2) : "—"}</td>
      </tr>`
    )
    .join("");
}

function appendQaMessage(role, htmlBody) {
  const feed = $("qaFeed");
  if (feed.querySelector(".empty-state")) feed.innerHTML = "";
  const div = document.createElement("div");
  div.className = `chat-msg chat-msg-${role}`;
  div.innerHTML = htmlBody;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

function appendModelMessage(role, htmlBody) {
  const feed = $("modelChatFeed");
  if (feed.querySelector(".empty-state")) feed.innerHTML = "";
  const div = document.createElement("div");
  div.className = `chat-msg chat-msg-${role}`;
  div.innerHTML = htmlBody;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function setAttachedImage(dataUrl, name) {
  state.attachedImageDataUrl = dataUrl;
  state.attachedImageName = name;
  if (dataUrl) {
    $("imagePreview").src = dataUrl;
    $("imagePreviewName").textContent = name;
    $("imagePreviewWrap").style.display = "flex";
    $("btnClearImage").style.display = "inline-flex";
  } else {
    $("imagePreview").src = "";
    $("imagePreviewName").textContent = "";
    $("imagePreviewWrap").style.display = "none";
    $("btnClearImage").style.display = "none";
    $("evalImageSelect").value = "";
    $("modelImageInput").value = "";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  // Tab switching
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Run sample pipeline
  $("btnRunSample").addEventListener("click", async () => {
    const btn = $("btnRunSample");
    btn.disabled = true;
    btn.textContent = "Running...";
    try {
      const res = await apiJson("/api/pipeline/run-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: $("sampleSelect").value,
          profile: $("sampleProfile").value,
        }),
      });
      showToast(`Sample ${res.document_id} audited: ${res.run_summary?.overall_audit_status}`);
      await refreshDocuments(res.document_id);
      await selectDocument(res.document_id, res.pipeline_steps);
    } catch (err) {
      showToast(`Sample run failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Sample Pipeline";
    }
  });

  $("btnRefreshDocs").addEventListener("click", () => refreshDocuments());

  $("btnRerunAudit").addEventListener("click", async () => {
    if (!state.activeDocId) return;
    try {
      const res = await apiJson(`/api/documents/${encodeURIComponent(state.activeDocId)}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile: $("rerunProfile").value }),
      });
      showToast(`Re-audited ${res.document_id}: ${res.run_summary?.overall_audit_status}`);
      await refreshDocuments(res.document_id);
      await selectDocument(res.document_id, res.pipeline_steps);
    } catch (err) {
      showToast(`Re-audit failed: ${err.message}`, "error");
    }
  });

  $("txnFilterInput").addEventListener("input", () => {
    if (state.activeDetail) renderTransactionsTable(state.activeDetail.transactions || []);
  });

  // Quick Q&A chips
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("qaInput").value = chip.dataset.q;
      $("qaForm").requestSubmit();
    });
  });

  // Stage-B Q&A submit
  $("qaForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = $("qaInput").value.trim();
    if (!question) return;
    if (!state.activeDocId) {
      showToast("Select or ingest a document first.", "error");
      return;
    }

    $("qaInput").value = "";
    appendQaMessage(
      "user",
      `<div class="chat-msg-meta"><span class="badge badge-info">USER</span> <span>Doc: <code>${escapeHtml(state.activeDocId)}</code></span></div>
       <div class="chat-msg-body">${escapeHtml(question)}</div>`
    );

    const btn = $("btnAskQa");
    btn.disabled = true;
    btn.textContent = "Computing...";
    try {
      const res = await apiJson("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: state.activeDocId,
          question,
          compare_with: $("qaCompareDoc").value || null,
          use_llm: $("useLlmToggle").checked,
        }),
      });
      const zt = await apiJson("/api/qa/zero-trust", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: state.activeDocId,
          question,
          use_llm: $("useLlmToggle").checked,
        }),
      }).catch(() => null);

      const ga = res.grounded_answer || {};
      const reasoningHtml = res.reasoning
        ? `<details><summary>Ministral-3 [THINK] Reasoning</summary><pre class="json-box">${escapeHtml(res.reasoning)}</pre></details>`
        : "";
      const traceHtml = zt
        ? `<details><summary>Verified Calculation Trace (${escapeHtml(zt.verifier_status)} · ${(zt.execution_bundle?.metrics || []).length} formulas)</summary><pre class="json-box">${escapeHtml(JSON.stringify({ qa_id: zt.qa_id, verifier_status: zt.verifier_status, verifier_errors: zt.verifier_errors, execution_bundle: zt.execution_bundle }, null, 2))}</pre></details>`
        : "";
      const fallbackHtml = res.fallback_reason
        ? `<div class="muted" style="margin-top:6px;">Fallback note: ${escapeHtml(res.fallback_reason)}</div>`
        : "";
      const latencyBadge = res.latency_ms ? `<span class="badge badge-muted">${res.latency_ms} ms</span>` : "";
      const verBadge = zt ? `<span class="badge ${zt.verifier_status === "VERIFIED_PASS" || zt.verifier_status === "REPAIRED_PASS" ? "badge-pass" : "badge-review"}">${escapeHtml(zt.verifier_status)}</span>` : "";

      appendQaMessage(
        "assistant",
        `<div class="chat-msg-meta">
           <span class="badge ${statusBadgeClass(ga.result_status)}">Status: ${escapeHtml(ga.result_status)}</span>
           <span class="badge ${statusBadgeClass(ga.answer_status)}">${escapeHtml(ga.answer_status)}</span>
           <span class="badge badge-muted">${escapeHtml(ga.query_category)}</span>
           <span class="badge badge-info">${escapeHtml(res.mode)}</span>
           ${verBadge}
           ${ga.is_hypothetical ? `<span class="badge badge-review">HYPOTHETICAL</span>` : ""}
           ${latencyBadge}
         </div>
         <div class="chat-msg-body">${formatMarkdownSafe(ga.answer)}</div>
         ${fallbackHtml}
         ${traceHtml}
         ${reasoningHtml}
         <details>
           <summary>Verified Evidence &amp; Context JSON (${(ga.evidence_references || []).length} refs)</summary>
           <pre class="json-box">${escapeHtml(JSON.stringify(ga, null, 2))}</pre>
         </details>`
      );
    } catch (err) {
      showToast(`Query failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Ask Engine";
    }
  });

  // Cross-document compare
  $("btnRunCompare").addEventListener("click", async () => {
    const left = $("cmpLeft").value;
    const right = $("cmpRight").value;
    if (!left || !right) {
      showToast("Select both left and right documents.", "error");
      return;
    }
    const btn = $("btnRunCompare");
    btn.disabled = true;
    btn.textContent = "Comparing...";
    try {
      const res = await apiJson("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          left_document_id: left,
          right_document_id: right,
          use_llm: $("useLlmToggle").checked,
        }),
      });
      const ga = res.grounded_answer || {};
      const cmp = ga.grounded_data?.comparison || {};
      $("compareResult").innerHTML = `
        <div class="kpi-grid" style="grid-template-columns: repeat(5, minmax(0, 1fr));">
          <div class="kpi-card"><div class="kpi-label">Matched</div><div class="kpi-value">${cmp.matched_count ?? 0}</div></div>
          <div class="kpi-card"><div class="kpi-label">Conflicting</div><div class="kpi-value">${cmp.conflicting_count ?? 0}</div></div>
          <div class="kpi-card"><div class="kpi-label">Unmatched Left</div><div class="kpi-value">${cmp.unmatched_left_count ?? 0}</div></div>
          <div class="kpi-card"><div class="kpi-label">Unmatched Right</div><div class="kpi-value">${cmp.unmatched_right_count ?? 0}</div></div>
          <div class="kpi-card"><div class="kpi-label">Ambiguous</div><div class="kpi-value">${cmp.ambiguous_count ?? 0}</div></div>
        </div>
        <div class="chat-msg chat-msg-assistant">
          <div class="chat-msg-meta">
            <span class="badge ${statusBadgeClass(ga.result_status)}">${escapeHtml(ga.result_status)}</span>
            <span class="badge badge-info">${escapeHtml(res.mode)}</span>
          </div>
          <div class="chat-msg-body">${escapeHtml(ga.answer)}</div>
          <details open>
            <summary>Detailed Comparison Payload</summary>
            <pre class="json-box">${escapeHtml(JSON.stringify(cmp, null, 2))}</pre>
          </details>
        </div>
      `;
    } catch (err) {
      showToast(`Comparison failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Deterministic Comparison";
    }
  });

  // Model start/stop controls
  $("btnStartModel").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/model/start", { method: "POST" });
      showToast(res.message || "Starting llama-server...");
      updateRuntimeBanner(res);
    } catch (err) {
      showToast(`Failed to start llama-server: ${err.message}`, "error");
    }
  });

  $("btnStopModel").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/model/stop", { method: "POST" });
      showToast(res.message || "Stopped llama-server.");
      updateRuntimeBanner(res);
    } catch (err) {
      showToast(`Failed to stop llama-server: ${err.message}`, "error");
    }
  });

  // Direct Model Runner image handlers
  $("modelImageInput").addEventListener("change", async () => {
    const file = $("modelImageInput").files[0];
    if (!file) return;
    const url = await fileToDataUrl(file);
    setAttachedImage(url, file.name);
  });

  $("evalImageSelect").addEventListener("change", async () => {
    const name = $("evalImageSelect").value;
    if (!name) return;
    try {
      const resp = await fetch(`/api/eval-images/${encodeURIComponent(name)}`);
      const blob = await resp.blob();
      const url = await fileToDataUrl(blob);
      setAttachedImage(url, name);
    } catch (err) {
      showToast(`Could not load evaluation image: ${err.message}`, "error");
    }
  });

  $("btnClearImage").addEventListener("click", () => setAttachedImage(null, null));

  $("btnClearModelChat").addEventListener("click", () => {
    state.modelHistory = [];
    $("modelChatFeed").innerHTML = `<div class="empty-state">Chat cleared.</div>`;
  });

  // Direct Model Runner submit
  $("modelChatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const prompt = $("modelChatInput").value.trim();
    if (!prompt) return;
    $("modelChatInput").value = "";

    const imgNote = state.attachedImageName ? ` · Image: ${escapeHtml(state.attachedImageName)}` : "";
    appendModelMessage(
      "user",
      `<div class="chat-msg-meta"><span class="badge badge-info">USER</span><span class="muted">${imgNote}</span></div>
       <div class="chat-msg-body">${escapeHtml(prompt)}</div>`
    );

    const btn = $("btnSendModelChat");
    btn.disabled = true;
    btn.textContent = "Generating...";
    try {
      const res = await apiJson("/api/model/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          system_prompt: $("modelSystemPrompt").value,
          image_data_url: state.attachedImageDataUrl,
          history: state.modelHistory,
          temperature: Number($("modelTemp").value || 0.2),
          max_tokens: Number($("modelMaxTokens").value || 1536),
        }),
      });

      state.modelHistory.push({ role: "user", content: prompt });
      state.modelHistory.push({ role: "assistant", content: res.answer });

      const reasoningHtml = res.reasoning
        ? `<details><summary>Ministral-3 [THINK] Reasoning</summary><pre class="json-box">${escapeHtml(res.reasoning)}</pre></details>`
        : "";
      const tokens = res.usage?.total_tokens ? `${res.usage.total_tokens} tok` : "";

      appendModelMessage(
        "assistant",
        `<div class="chat-msg-meta">
           <span class="badge badge-pass">AuditV4</span>
           <span class="badge badge-muted">${res.latency_ms} ms</span>
           ${tokens ? `<span class="badge badge-muted">${tokens}</span>` : ""}
         </div>
         <div class="chat-msg-body">${escapeHtml(res.answer)}</div>
         ${reasoningHtml}`
      );
    } catch (err) {
      showToast(`Model chat failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Model";
    }
  });

  // Boot
  initMainChat();
  refreshStatus(true);
  refreshDocuments();
  loadTaxonomyCatalog();
  setInterval(() => refreshStatus(false), 5000);
});

function startLiveTimer() {
  stopLiveTimer();
  state.timerStartMs = performance.now();
  $("timerValue").textContent = "0.0s";
  state.timerInterval = setInterval(() => {
    const secs = (performance.now() - state.timerStartMs) / 1000;
    $("timerValue").textContent = `${secs.toFixed(1)}s`;
  }, 100);
}

function stopLiveTimer(finalMs = null) {
  if (state.timerInterval) {
    clearInterval(state.timerInterval);
    state.timerInterval = null;
  }
  if (finalMs != null) {
    $("timerValue").textContent = `${(finalMs / 1000).toFixed(2)}s`;
  }
}

function appendMainChatMessage(role, htmlBody) {
  const feed = $("mainChatFeed");
  if (feed.querySelector(".empty-state")) feed.innerHTML = "";
  const div = document.createElement("div");
  div.className = `chat-msg chat-msg-${role}`;
  div.innerHTML = htmlBody;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

function initMainChat() {
  const fileIn = $("chatFileInput");
  const chip = $("chatAttachedChip");
  const clearBtn = $("btnChatClearFile");
  const previewBox = $("chatPreviewBox");
  const feed = $("mainChatFeed");
  let lastPreviewDataUrl = null;

  async function showChatFilePreview(file) {
    lastPreviewDataUrl = null;
    if (!file) {
      chip.style.display = "none";
      clearBtn.style.display = "none";
      previewBox.style.display = "none";
      previewBox.innerHTML = "";
      return;
    }

    chip.textContent = `Attached: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    chip.style.display = "inline-block";
    clearBtn.style.display = "inline-flex";
    previewBox.style.display = "flex";

    const lower = file.name.toLowerCase();
    if (lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".webp")) {
      const url = await fileToDataUrl(file);
      lastPreviewDataUrl = url;
      previewBox.innerHTML = `
        <a href="${url}" target="_blank" title="Click to view full size">
          <img src="${url}" class="chat-preview-img" alt="Uploaded document preview" />
        </a>
        <div class="muted"><strong>${escapeHtml(file.name)}</strong><br/>Image ready for Docling + Ministral-3-14B extraction. Ask a question below and click Send.</div>
      `;
    } else if (lower.endsWith(".pdf")) {
      const objUrl = URL.createObjectURL(file);
      previewBox.innerHTML = `
        <iframe src="${objUrl}" class="chat-preview-pdf" title="PDF preview"></iframe>
        <div class="muted"><strong>${escapeHtml(file.name)}</strong><br/>PDF ready for PyMuPDF / Docling extraction. Ask a question below and click Send.</div>
      `;
    } else {
      const txt = await file.text();
      const snippet = txt.split(/\r?\n/).slice(0, 14).join("\n");
      previewBox.innerHTML = `
        <pre class="chat-preview-text">${escapeHtml(snippet)}</pre>
      `;
    }
  }

  fileIn.addEventListener("change", () => showChatFilePreview(fileIn.files[0] || null));

  // Support drag-and-drop directly onto the chat feed
  feed.addEventListener("dragover", (e) => {
    e.preventDefault();
    feed.style.borderColor = "var(--primary)";
  });
  feed.addEventListener("dragleave", () => {
    feed.style.borderColor = "var(--border)";
  });
  feed.addEventListener("drop", (e) => {
    e.preventDefault();
    feed.style.borderColor = "var(--border)";
    if (e.dataTransfer.files[0]) {
      fileIn.files = e.dataTransfer.files;
      showChatFilePreview(e.dataTransfer.files[0]);
    }
  });

  clearBtn.addEventListener("click", () => {
    fileIn.value = "";
    showChatFilePreview(null);
  });

  $("btnNewChat").addEventListener("click", () => {
    stopLiveTimer();
    $("timerValue").textContent = "0.0s";
    fileIn.value = "";
    showChatFilePreview(null);
    feed.innerHTML = `<div class="empty-state">New chat started. Upload or drop a document, or select one above, then ask e.g. <code>"Does this statement reconcile?"</code>.</div>`;
  });

  $("btnTimeElapsed").addEventListener("click", () => {
    state.showTimingDetails = !state.showTimingDetails;
    document.querySelectorAll(".timing-breakdown").forEach((el) => {
      el.style.display = state.showTimingDetails ? "block" : "none";
    });
  });

  document.querySelectorAll(".chat-chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("mainChatInput").value = c.dataset.q;
      $("mainChatForm").requestSubmit();
    });
  });

  $("mainChatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const prompt = $("mainChatInput").value.trim();
    if (!prompt) return;

    const attachedFile = fileIn.files[0] || null;
    const selectedDocId = $("chatDocSelect").value || "";
    const thumbHtml = lastPreviewDataUrl
      ? `<div style="margin-top:6px;"><img src="${lastPreviewDataUrl}" class="chat-preview-img" style="max-height:110px;" alt="Uploaded doc" /></div>`
      : "";
    $("mainChatInput").value = "";

    const attachBadge = attachedFile
      ? `<span class="badge badge-info">File: ${escapeHtml(attachedFile.name)}</span>`
      : selectedDocId
      ? `<span class="badge badge-muted">Doc: ${escapeHtml(selectedDocId)}</span>`
      : "";

    appendMainChatMessage(
      "user",
      `<div class="chat-msg-meta"><span class="badge badge-info">USER</span> ${attachBadge}</div>
       <div class="chat-msg-body">${escapeHtml(prompt)}</div>${thumbHtml}`
    );

    const btn = $("btnSendMainChat");
    btn.disabled = true;
    btn.textContent = "Running...";
    startLiveTimer();

    try {
      const fd = new FormData();
      fd.append("prompt", prompt);
      if (selectedDocId) fd.append("document_id", selectedDocId);
      fd.append("use_llm", $("useLlmToggle").checked ? "true" : "false");
      if (attachedFile) fd.append("file", attachedFile);

      const res = await apiJson("/api/chat", { method: "POST", body: fd });
      stopLiveTimer(res.timings?.total_ms);

      if (attachedFile) {
        fileIn.value = "";
        showChatFilePreview(null);
      }

      if (res.document_id) {
        await refreshDocuments(res.document_id);
        $("chatDocSelect").value = res.document_id;
      }

      const elapsedSec = res.timings?.total_ms != null ? `${(res.timings.total_ms / 1000).toFixed(2)}s` : "—";
      const timingText = Object.entries(res.timings || {})
        .map(([k, v]) => `${k}: ${v} ms`)
        .join(" · ");

      const thinkHtml = res.reasoning
        ? `<details><summary>Ministral-3-14B [THINK] Reasoning</summary><pre class="json-box">${escapeHtml(res.reasoning)}</pre></details>`
        : "";

      appendMainChatMessage(
        "assistant",
        `<div class="chat-msg-meta">
           <span class="badge ${statusBadgeClass(res.result_status)}">Status: ${escapeHtml(res.result_status)}</span>
           <span class="badge badge-info">${escapeHtml(res.route)}</span>
           <span class="badge badge-muted">Intent: ${escapeHtml(res.intent_source)}</span>
           <span class="badge badge-muted">&#9201; ${elapsedSec}</span>
         </div>
         <div class="muted timing-breakdown" style="display:${state.showTimingDetails ? "block" : "none"};margin-bottom:6px;">${escapeHtml(timingText)}</div>
         <div class="chat-msg-body">${formatMarkdownSafe(res.answer)}</div>
         ${thinkHtml}
         <details>
           <summary>Stored SQLite Data / Verified Calculation JSON</summary>
           <pre class="json-box">${escapeHtml(JSON.stringify(res.stored_data || {}, null, 2))}</pre>
         </details>`
      );
    } catch (err) {
      stopLiveTimer();
      showToast(`Chat error: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Send";
    }
  });
}

async function loadTaxonomyCatalog() {
  try {
    const data = await apiJson("/api/taxonomy/catalog");
    const domains = data.domains || [];
    const sel = $("taxPresetSelect");
    const presets = [];
    let html = `<option value="">-- Select a 7-Domain Taxonomy Preset --</option>`;
    for (const d of domains) {
      html += `<optgroup label="${escapeHtml(d.title)}">`;
      for (const s of d.sub_domains || []) {
        presets.push({ ...s, domain_id: d.domain_id });
        html += `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`;
      }
      html += `</optgroup>`;
    }
    sel.innerHTML = html;

    sel.addEventListener("change", () => {
      const match = presets.find((p) => p.id === sel.value);
      if (match) {
        $("taxContextInput").value = match.sample_context || "";
        $("taxQuestionInput").value = match.sample_question || "";
        sel.dataset.domainHint = match.domain_id || "";
      }
    });

    $("taxForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = $("taxQuestionInput").value.trim();
      if (!question) return;
      const btn = $("btnRunTax");
      btn.disabled = true;
      btn.textContent = "Analyzing...";
      try {
        const res = await apiJson("/api/taxonomy/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            context_text: $("taxContextInput").value,
            document_id: $("taxDocSelect").value || null,
            domain_hint: sel.dataset.domainHint || null,
            region: $("taxRegionSelect").value,
            use_llm: $("useLlmToggle").checked,
          }),
        });

        const detHtml = res.deterministic_calculation
          ? `<details open><summary>Deterministic Python Decimal Calculation</summary><pre class="json-box">${escapeHtml(JSON.stringify(res.deterministic_calculation, null, 2))}</pre></details>`
          : "";
        const thinkHtml = res.reasoning
          ? `<details><summary>Ministral-3-14B [THINK] Reasoning</summary><pre class="json-box">${escapeHtml(res.reasoning)}</pre></details>`
          : "";

        $("taxResultBox").innerHTML = `
          <div class="chat-msg chat-msg-assistant">
            <div class="chat-msg-meta">
              <span class="badge badge-info">${escapeHtml(res.sub_domain?.name || "Taxonomy")}</span>
              <span class="badge badge-muted">${escapeHtml(res.routing_mode)}</span>
              <span class="badge badge-pass">${escapeHtml(res.mode)}</span>
              ${res.latency_ms ? `<span class="badge badge-muted">${res.latency_ms} ms</span>` : ""}
            </div>
            <div class="chat-msg-body">${escapeHtml(res.answer)}</div>
            ${detHtml}
            ${thinkHtml}
          </div>
        `;
      } catch (err) {
        showToast(`Taxonomy analysis failed: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Audit Analysis";
      }
    });
  } catch (err) {
    // non-fatal
  }
}
