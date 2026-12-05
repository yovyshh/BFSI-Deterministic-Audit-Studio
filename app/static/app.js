const $ = (id) => document.getElementById(id);

const state = {
  activeDocId: null,
  lastVerificationStatus: null,
  attachedFiles: [],
  isGenerating: false,
  abortController: null,
  userScrolledUp: false,
};

function renderModeBanner() {
  const el = $("modeBanner");
  if (!el) return;
  if (state.activeDocId) {
    const verTxt = state.lastVerificationStatus ? ` • ${state.lastVerificationStatus}` : "";
    el.innerHTML = `<span class="mode-pill mode-pill-verified">Verified Audit Mode • ${escapeHtml(state.activeDocId)}${escapeHtml(verTxt)}</span>`;
  } else {
    el.innerHTML = `<span class="mode-pill mode-pill-general">General Chat Mode (Unverified — Attach a document for Python Decimal verification)</span>`;
  }
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statusPillHtml(label) {
  const up = String(label || "").toUpperCase();
  let cls = "status-muted";
  if (up.includes("VERIFIED_PASS") || up === "VERIFIED" || up === "PASS") cls = "status-pass";
  else if (up.includes("REVIEW") || up.includes("FALLBACK") || up.includes("INCOMPLETE")) cls = "status-review";
  else if (up.includes("FAIL") || up.includes("ERROR") || up.includes("NOT_IN_EVIDENCE")) cls = "status-fail";
  return `<span class="status-pill ${cls}">${escapeHtml(label)}</span>`;
}

function formatInline(raw) {
  let s = escapeHtml(raw);
  // Bold
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Inline code
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Audit status keywords
  s = s.replace(
    /\b(VERIFIED_PASS|REPAIRED_PASS|FALLBACK_DETERMINISTIC_ONLY|NOT_IN_EVIDENCE|REVIEW REQUIRED|VERIFIED|FAILED|INCOMPLETE|PASS|FAIL)\b/g,
    (m) => statusPillHtml(m)
  );
  // Highlight financial values (currency symbols, percentages, negative amounts)
  s = s.replace(
    /(-?(?:₹|\$|€|£)\s?\d[\d,]*(?:\.\d+)?%?|\b\d[\d,]*\.\d{2}%|\b\d+\.\d+%)/g,
    (m) => `<span class="${m.startsWith("-") ? "fin-neg" : "fin-val"}">${m}</span>`
  );
  return s;
}

/**
 * Streaming-safe Markdown formatter:
 * Handles incomplete tables, headings, lists, and fenced code/JSON blocks
 * progressively without breaking the DOM during token streaming.
 */
function renderStreamingMarkdown(rawText) {
  const lines = String(rawText || "").replace(/\r\n/g, "\n").split("\n");
  let html = "";
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // Fenced code / JSON block -> compact expandable technical section
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim() || "code";
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length && lines[i].trim().startsWith("```")) i++;
      html += `<details class="tech-details"><summary>Technical ${escapeHtml(lang.toUpperCase())} Block</summary><pre class="tech-pre">${escapeHtml(codeLines.join("\n"))}</pre></details>`;
      continue;
    }

    // Markdown table (complete or still streaming)
    if (trimmed.startsWith("|")) {
      const tableLines = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tableLines.push(lines[i].trim());
        i++;
      }
      if (tableLines.length >= 2 && /^\|[\s:|\-]+\|?$/.test(tableLines[1])) {
        const parseRow = (rowStr) =>
          rowStr.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(tableLines[0]);
        const bodyRows = tableLines.slice(2).map(parseRow);

        const isNumCol = headers.map((h, colIdx) => {
          if (/amount|total|balance|debit|credit|variance|delta|%|pct/i.test(h)) return true;
          return bodyRows.some((r) => /^-?(?:₹|\$|€|£)?\s*\d[\d,]*(?:\.\d+)?%?$/.test((r[colIdx] || "").trim()));
        });

        html += `<div class="table-wrap"><table class="md-table"><thead><tr>`;
        headers.forEach((h, idx) => {
          html += `<th class="${isNumCol[idx] ? "num" : ""}">${formatInline(h)}</th>`;
        });
        html += `</tr></thead><tbody>`;
        bodyRows.forEach((row) => {
          const rowText = row.join(" ").toLowerCase();
          const isDisc = /discrepancy|variance|delta|fail|overstated|understated/.test(rowText);
          html += `<tr class="${isDisc ? "row-discrepancy" : ""}">`;
          headers.forEach((_, idx) => {
            html += `<td class="${isNumCol[idx] ? "num" : ""}">${formatInline(row[idx] ?? "")}</td>`;
          });
          html += `</tr>`;
        });
        html += `</tbody></table></div>`;
        continue;
      } else {
        html += `<p>${tableLines.map(formatInline).join("<br/>")}</p>`;
        continue;
      }
    }

    // Headings
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      html += `<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`;
      i++;
      continue;
    }

    // Unordered list
    if (/^[-*]\s+/.test(trimmed)) {
      html += `<ul>`;
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        html += `<li>${formatInline(lines[i].trim().replace(/^[-*]\s+/, ""))}</li>`;
        i++;
      }
      html += `</ul>`;
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      html += `<ol>`;
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        html += `<li>${formatInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`;
        i++;
      }
      html += `</ol>`;
      continue;
    }

    // Blank line
    if (!trimmed) {
      i++;
      continue;
    }

    // Paragraph
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("#") &&
      !lines[i].trim().startsWith("|") &&
      !lines[i].trim().startsWith("```") &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim())
    ) {
      pLines.push(lines[i].trim());
      i++;
    }
    html += `<p>${pLines.map(formatInline).join("<br/>")}</p>`;
  }

  return html;
}

function scrollToBottomIfNeeded() {
  if (state.userScrolledUp) return;
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;
}

function updateComposerState() {
  const hasText = $("chatInput").value.trim().length > 0;
  $("sendBtn").disabled = !hasText || state.isGenerating;
  $("sendBtn").style.display = state.isGenerating ? "none" : "inline-block";
  $("stopBtn").style.display = state.isGenerating ? "inline-block" : "none";
}

function autoResizeTextarea() {
  const ta = $("chatInput");
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, 160) + "px";
}

function renderAttachmentBar() {
  const bar = $("attachmentBar");
  if (!state.attachedFiles.length) {
    bar.style.display = "none";
    bar.innerHTML = "";
    return;
  }
  bar.style.display = "flex";
  bar.innerHTML = state.attachedFiles
    .map((item, idx) => {
      const thumbHtml = item.previewUrl
        ? `<img src="${item.previewUrl}" alt="Preview" class="attachment-thumb" />`
        : "";
      return `<span class="attachment-chip">${thumbHtml}<span>${escapeHtml(item.file.name)}</span><button type="button" class="attachment-remove" data-remove-idx="${idx}" title="Remove">&times;</button></span>`;
    })
    .join("");
  bar.querySelectorAll("[data-remove-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-remove-idx"));
      state.attachedFiles.splice(idx, 1);
      $("fileInput").value = "";
      renderAttachmentBar();
    });
  });
}

async function pollRuntimeStatus() {
  try {
    const resp = await fetch("/api/status");
    const data = await resp.json();
    const online = data.llama_server?.status === "online";
    $("statusDot").className = `status-dot ${online ? "online" : "offline"}`;
    $("statusText").textContent = online ? "ONLINE" : "OFFLINE";
  } catch {
    $("statusDot").className = "status-dot offline";
    $("statusText").textContent = "OFFLINE";
  }
}

function appendUserMessage(text, fileName, previewUrl) {
  const welcome = $("welcomeState");
  if (welcome) welcome.remove();
  const el = document.createElement("div");
  el.className = "msg-user";
  const imgHtml = previewUrl ? `<img src="${previewUrl}" alt="${escapeHtml(fileName || "Uploaded image")}" class="msg-user-preview" />` : "";
  const fileHtml = fileName ? `<div class="msg-user-file">Attached: ${escapeHtml(fileName)}</div>\n` : "";
  el.innerHTML = imgHtml + fileHtml + escapeHtml(text);
  $("chatFeed").appendChild(el);
  state.userScrolledUp = false;
  scrollToBottomIfNeeded();
}

function createAssistantTurn() {
  const wrap = document.createElement("div");
  wrap.className = "msg-ai";
  wrap.innerHTML = `
    <div class="msg-ai-meta"></div>
    <div class="thinking-indicator"><span class="pulse-dot"></span><span class="thinking-label">Thinking...</span></div>
    <div class="ai-body"></div>
    <div class="ai-tech"></div>
  `;
  $("chatFeed").appendChild(wrap);
  scrollToBottomIfNeeded();
  return {
    wrap,
    metaEl: wrap.querySelector(".msg-ai-meta"),
    thinkEl: wrap.querySelector(".thinking-indicator"),
    thinkLabel: wrap.querySelector(".thinking-label"),
    bodyEl: wrap.querySelector(".ai-body"),
    techEl: wrap.querySelector(".ai-tech"),
  };
}

async function sendMessage() {
  const prompt = $("chatInput").value.trim();
  if (!prompt || state.isGenerating) return;

  const filesToSend = state.attachedFiles.map((x) => x.file);
  const firstPreview = state.attachedFiles.find((x) => x.previewUrl)?.previewUrl || null;
  const label = filesToSend.length ? filesToSend.map((f) => f.name).join(", ") : null;
  appendUserMessage(prompt, label, firstPreview);

  $("chatInput").value = "";
  autoResizeTextarea();
  if (filesToSend.length) {
    state.attachedFiles = [];
    $("fileInput").value = "";
    renderAttachmentBar();
  }

  state.isGenerating = true;
  state.abortController = new AbortController();
  updateComposerState();

  const turn = createAssistantTurn();
  let rawAnswer = "";
  let reasoningText = "";

  try {
    const fd = new FormData();
    fd.append("prompt", prompt);
    if (state.activeDocId && !filesToSend.length) {
      fd.append("document_id", state.activeDocId);
    }
    fd.append("use_llm", "true");
    if (filesToSend.length === 1) {
      fd.append("file", filesToSend[0]);
    } else if (filesToSend.length > 1) {
      filesToSend.forEach((f) => fd.append("files", f));
    }

    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      body: fd,
      signal: state.abortController.signal,
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let sseBuf = "";

    const handleEvent = (evName, data) => {
      if (evName === "status") {
        turn.thinkEl.style.display = "inline-flex";
        turn.thinkLabel.textContent = data.message || "Thinking...";
      } else if (evName === "meta") {
        if (data.document_id) {
          state.activeDocId = data.document_id;
          renderModeBanner();
        }
      } else if (evName === "thinking") {
        reasoningText += data.delta || "";
        turn.thinkEl.style.display = "inline-flex";
        const speedTxt = data.tok_per_sec ? ` · ${data.tokens} tok · ${data.tok_per_sec} tok/s` : "";
        turn.thinkLabel.textContent = `Reasoning...${speedTxt}`;
      } else if (evName === "delta") {
        turn.thinkEl.style.display = "none";
        rawAnswer += data.delta || "";
        turn.bodyEl.innerHTML = renderStreamingMarkdown(rawAnswer);
        if (data.tok_per_sec) {
          turn.metaEl.innerHTML = `<span>${data.tokens} tokens · ${data.tok_per_sec} tok/s</span>`;
        }
        scrollToBottomIfNeeded();
      } else if (evName === "replace") {
        turn.thinkEl.style.display = "none";
        rawAnswer = data.answer || rawAnswer;
        turn.bodyEl.innerHTML = renderStreamingMarkdown(rawAnswer);
        scrollToBottomIfNeeded();
      } else if (evName === "error") {
        turn.thinkEl.style.display = "none";
        const errDiv = document.createElement("div");
        errDiv.className = "stream-error";
        errDiv.textContent = data.message || "Model disconnected or stream error.";
        turn.wrap.appendChild(errDiv);
      } else if (evName === "done") {
        turn.thinkEl.style.display = "none";
        if (data.document_id) state.activeDocId = data.document_id;
        if (data.verification_status) state.lastVerificationStatus = data.verification_status;
        renderModeBanner();
        if (data.answer && !rawAnswer) {
          rawAnswer = data.answer;
          turn.bodyEl.innerHTML = renderStreamingMarkdown(rawAnswer);
        }
        const badges = [];
        if (data.document_id) {
          const vStatus = data.verification_status || "DETERMINISTIC_ONLY";
          badges.push(`<span class="mode-pill mode-pill-verified">Verified Audit Mode • ${escapeHtml(data.document_id)} • ${escapeHtml(vStatus)}</span>`);
        } else {
          badges.push(`<span class="mode-pill mode-pill-general">General Chat Mode (Unverified — Attach a document for Python Decimal verification)</span>`);
        }
        if (data.result_status) badges.push(statusPillHtml(`AUDIT: ${data.result_status}`));
        if (data.tokens != null) {
          badges.push(`<span>${data.tokens} tokens · ${data.tok_per_sec} tok/s · ${data.elapsed_s}s</span>`);
        }
        turn.metaEl.innerHTML = badges.join(" ");

        const techParts = [];
        const finalReasoning = data.reasoning || reasoningText;
        if (finalReasoning) {
          techParts.push(`<details class="tech-details"><summary>Reasoning Trace</summary><pre class="tech-pre">${escapeHtml(finalReasoning)}</pre></details>`);
        }
        if (data.stored_data && Object.keys(data.stored_data).length > 0) {
          techParts.push(`<details class="tech-details"><summary>Verified Audit &amp; SQLite JSON</summary><pre class="tech-pre">${escapeHtml(JSON.stringify(data.stored_data, null, 2))}</pre></details>`);
        }
        turn.techEl.innerHTML = techParts.join("");
        const errs = data.verifier_errors || data.stored_data?.verifier_errors || [];
        if (data.document_id && errs.some((e) => String(e).includes("EXTRACTION_INVALID"))) {
          renderHitlReviewPanel(turn.wrap, data.document_id);
        }
        scrollToBottomIfNeeded();
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuf += decoder.decode(value, { stream: true });
      const blocks = sseBuf.split("\n\n");
      sseBuf = blocks.pop() || "";
      for (const blk of blocks) {
        let evName = "message";
        let dataLine = "";
        for (const ln of blk.split("\n")) {
          if (ln.startsWith("event:")) evName = ln.slice(6).trim();
          else if (ln.startsWith("data:")) dataLine += ln.slice(5).trim();
        }
        if (!dataLine) continue;
        try {
          handleEvent(evName, JSON.parse(dataLine));
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  } catch (err) {
    turn.thinkEl.style.display = "none";
    if (err.name === "AbortError") {
      turn.metaEl.innerHTML = statusPillHtml("STOPPED");
    } else {
      const errDiv = document.createElement("div");
      errDiv.className = "stream-error";
      errDiv.textContent = `Stream error: ${err.message}`;
      turn.wrap.appendChild(errDiv);
    }
  } finally {
    state.isGenerating = false;
    state.abortController = null;
    updateComposerState();
  }
}

async function renderHitlReviewPanel(container, documentId) {
  try {
    const resp = await fetch(`/api/documents/${encodeURIComponent(documentId)}/review`);
    if (!resp.ok) return;
    const rev = await resp.json();
    const panel = document.createElement("div");
    panel.className = "hitl-panel";
    const rowsHtml = (rev.transactions || [])
      .slice(0, 40)
      .map(
        (r) => `
      <tr data-row-uid="${escapeHtml(r.row_uid)}">
        <td>${escapeHtml(r.sl_no || r.row_uid)}</td>
        <td><input type="text" class="hitl-input hitl-desc" value="${escapeHtml(r.description || "")}" /></td>
        <td><input type="text" class="hitl-input hitl-amt" value="${escapeHtml(r.is_blank_amount ? "" : (r.amount ?? r.raw_amount_text ?? ""))}" placeholder="BLANK" /></td>
      </tr>`
      )
      .join("");
    panel.innerHTML = `
      <div class="hitl-header">
        <strong>HITL Extraction Review Required (${escapeHtml(rev.processing_status)})</strong>
        <span>Correct any misread cell amounts below and click Approve to unlock verified Q&amp;A.</span>
      </div>
      <div class="table-wrap">
        <table class="hitl-table">
          <thead><tr><th>#</th><th>Description</th><th>Amount (${escapeHtml(rev.currency || "")})</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      <div class="hitl-actions">
        <button type="button" class="hitl-approve-btn">Approve &amp; Re-Run Audit</button>
        <span class="hitl-status"></span>
      </div>
    `;
    panel.querySelector(".hitl-approve-btn").addEventListener("click", async () => {
      const btn = panel.querySelector(".hitl-approve-btn");
      const st = panel.querySelector(".hitl-status");
      btn.disabled = true;
      st.textContent = "Re-running deterministic audit...";
      const edited = Array.from(panel.querySelectorAll("tbody tr")).map((tr) => {
        const amt = tr.querySelector(".hitl-amt").value.trim();
        return {
          row_uid: tr.getAttribute("data-row-uid"),
          description: tr.querySelector(".hitl-desc").value,
          amount: amt || null,
          is_blank_amount: amt === "",
        };
      });
      try {
        const ap = await fetch(`/api/documents/${encodeURIComponent(documentId)}/approve-extraction`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ transactions: edited }),
        });
        const apData = await ap.json();
        if (!ap.ok) throw new Error(apData.detail || `HTTP ${ap.status}`);
        const newProc = apData.document?.processing_status || "PROCESSED";
        state.lastVerificationStatus = newProc;
        renderModeBanner();
        st.textContent = `Approved (${newProc}). Ask your question again to run verified Q&A.`;
      } catch (e) {
        st.textContent = `Approval error: ${e.message}`;
        btn.disabled = false;
      }
    });
    container.appendChild(panel);
    scrollToBottomIfNeeded();
  } catch {
    // ignore HITL panel fetch errors
  }
}

document.addEventListener("DOMContentLoaded", () => {
  pollRuntimeStatus();
  setInterval(pollRuntimeStatus, 5000);

  const sc = $("chatScroll");
  sc.addEventListener("scroll", () => {
    const distFromBottom = sc.scrollHeight - sc.scrollTop - sc.clientHeight;
    state.userScrolledUp = distFromBottom > 48;
  });

  $("chatInput").addEventListener("input", () => {
    autoResizeTextarea();
    updateComposerState();
  });

  $("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });

  $("stopBtn").addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
    }
  });

  const attachFileList = (fileList) => {
    const arr = Array.from(fileList || []).filter(Boolean);
    if (!arr.length) return;
    for (const f of arr) {
      const previewUrl = f.type && f.type.startsWith("image/") ? URL.createObjectURL(f) : null;
      state.attachedFiles.push({ file: f, previewUrl });
    }
    renderAttachmentBar();
  };

  $("fileInput").addEventListener("change", () => {
    attachFileList($("fileInput").files);
  });

  // Drag & drop anywhere on the app
  const dropZone = document.body;
  const composerBox = $("chatForm");
  let dragDepth = 0;

  dropZone.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth++;
    composerBox.classList.add("drag-over");
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  });

  dropZone.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) composerBox.classList.remove("drag-over");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    composerBox.classList.remove("drag-over");
    if (e.dataTransfer?.files?.length) {
      attachFileList(e.dataTransfer.files);
    }
  });

  // Also allow pasting an image from clipboard
  $("chatInput").addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    const pasted = [];
    for (const item of items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) pasted.push(f);
      }
    }
    if (pasted.length) attachFileList(pasted);
  });

  updateComposerState();
  renderModeBanner();
});
