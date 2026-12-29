/* InvoiceVLM-IDP — Zero-build vanilla JS client */

(() => {
  "use strict";

  const ALLOWED_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".pdf"]);

  const HEADER_FIELDS = [
    { key: "vendor_name", label: "Vendor Name", mono: false },
    { key: "vendor_tax_id", label: "Vendor Tax ID", mono: true },
    { key: "invoice_number", label: "Invoice Number", mono: true },
    { key: "invoice_date", label: "Invoice Date", mono: true },
    { key: "due_date", label: "Due Date", mono: true },
    { key: "currency", label: "Currency", mono: true },
  ];

  const TOTAL_FIELDS = [
    { key: "subtotal", label: "Subtotal", isTotal: false },
    { key: "discount_amount", label: "Discount", isTotal: false },
    { key: "shipping_amount", label: "Shipping", isTotal: false },
    { key: "tax_amount", label: "Tax", isTotal: false },
    { key: "total_amount", label: "Total", isTotal: true },
  ];

  const state = {
    selectedFile: null,
    previewUrl: null,
    isPdf: false,
    currentPage: 1,
    totalPages: 1,
    isZoomed: false,
    isExtracting: false,
    lastResponse: null,
    maxPages: 10,
    maxFileSizeMb: 20,
    copyTimer: null,
  };

  const els = {
    healthPill: document.getElementById("health-pill"),
    healthText: document.getElementById("health-text"),
    fileInput: document.getElementById("file-input"),
    dropzone: document.getElementById("dropzone"),
    uploadHint: document.getElementById("upload-hint"),
    fileBar: document.getElementById("file-bar"),
    fileName: document.getElementById("file-name"),
    fileSize: document.getElementById("file-size"),
    clearBtn: document.getElementById("clear-btn"),
    extractBtn: document.getElementById("extract-btn"),
    extractBtnLabel: document.getElementById("extract-btn-label"),
    zoomToggleBtn: document.getElementById("zoom-toggle-btn"),
    previewEmpty: document.getElementById("preview-empty"),
    imagePreviewWrap: document.getElementById("image-preview-wrap"),
    imagePreview: document.getElementById("image-preview"),
    pdfPreviewWrap: document.getElementById("pdf-preview-wrap"),
    pageNav: document.getElementById("page-nav"),
    prevPageBtn: document.getElementById("prev-page-btn"),
    nextPageBtn: document.getElementById("next-page-btn"),
    pageIndicator: document.getElementById("page-indicator"),
    telemetryBar: document.getElementById("telemetry-bar"),
    telemetryPages: document.getElementById("telemetry-pages"),
    telemetryLatency: document.getElementById("telemetry-latency"),
    telemetryBackend: document.getElementById("telemetry-backend"),
    errorBanner: document.getElementById("error-banner"),
    errorTitle: document.getElementById("error-title"),
    errorDetail: document.getElementById("error-detail"),
    dismissErrorBtn: document.getElementById("dismiss-error-btn"),
    loadingSkeleton: document.getElementById("loading-skeleton"),
    resultsEmpty: document.getElementById("results-empty"),
    resultsContent: document.getElementById("results-content"),
    verdictBadge: document.getElementById("verdict-badge"),
    verdictSummary: document.getElementById("verdict-summary"),
    tabStructured: document.getElementById("tab-structured"),
    tabJson: document.getElementById("tab-json"),
    panelStructured: document.getElementById("panel-structured"),
    panelJson: document.getElementById("panel-json"),
    warningsList: document.getElementById("warnings-list"),
    checksList: document.getElementById("checks-list"),
    headerGrid: document.getElementById("header-grid"),
    totalsGrid: document.getElementById("totals-grid"),
    itemsCount: document.getElementById("items-count"),
    itemsTbody: document.getElementById("items-tbody"),
    itemsEmpty: document.getElementById("items-empty"),
    copyJsonBtn: document.getElementById("copy-json-btn"),
    downloadJsonBtn: document.getElementById("download-json-btn"),
    rawJsonCode: document.getElementById("raw-json-code"),
  };

  function getFileExtension(name) {
    const dotIndex = name.lastIndexOf(".");
    return dotIndex >= 0 ? name.slice(dotIndex).toLowerCase() : "";
  }

  function formatBytes(bytes) {
    if (bytes < 1024) {
      return `${bytes} B`;
    }
    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatLatency(ms) {
    if (typeof ms !== "number" || Number.isNaN(ms)) {
      return "—";
    }
    if (ms >= 1000) {
      return `${(ms / 1000).toFixed(2)} s`;
    }
    return `${ms.toFixed(1)} ms`;
  }

  function createSvgIcon(paths, size = 14) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    for (const def of paths) {
      const node = document.createElementNS(ns, def.tag);
      for (const [attr, value] of Object.entries(def.attrs)) {
        node.setAttribute(attr, String(value));
      }
      svg.appendChild(node);
    }
    return svg;
  }

  function iconForStatus(status) {
    if (status === "passed") {
      return createSvgIcon([{ tag: "polyline", attrs: { points: "20 6 9 17 4 12" } }], 12);
    }
    if (status === "failed") {
      return createSvgIcon(
        [
          { tag: "line", attrs: { x1: 18, y1: 6, x2: 6, y2: 18 } },
          { tag: "line", attrs: { x1: 6, y1: 6, x2: 18, y2: 18 } },
        ],
        12
      );
    }
    return createSvgIcon([{ tag: "line", attrs: { x1: 5, y1: 12, x2: 19, y2: 12 } }], 12);
  }

  function showError(title, detail) {
    els.errorTitle.textContent = title;
    els.errorDetail.textContent = detail;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.hidden = true;
    els.errorDetail.textContent = "";
  }

  function revokePreviewUrl() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function renderPdfFrame() {
    clearNode(els.pdfPreviewWrap);
    if (!state.previewUrl || !state.isPdf) {
      return;
    }
    const iframe = document.createElement("iframe");
    iframe.className = "pdf-frame";
    iframe.title = `PDF invoice preview — page ${state.currentPage} of ${state.totalPages}`;
    iframe.src = `${state.previewUrl}#page=${state.currentPage}&view=FitH`;
    els.pdfPreviewWrap.appendChild(iframe);
  }

  function updatePageNav() {
    if (!state.isPdf || !state.previewUrl) {
      els.pageNav.hidden = true;
      return;
    }
    const showNav = state.totalPages > 1;
    els.pageNav.hidden = !showNav;
    if (!showNav) {
      return;
    }
    els.pageIndicator.textContent = `Page ${state.currentPage} of ${state.totalPages}`;
    els.prevPageBtn.disabled = state.currentPage <= 1;
    els.nextPageBtn.disabled = state.currentPage >= state.totalPages;
  }

  function renderPreview() {
    if (!state.selectedFile || !state.previewUrl) {
      els.previewEmpty.hidden = false;
      els.imagePreviewWrap.hidden = true;
      els.pdfPreviewWrap.hidden = true;
      clearNode(els.pdfPreviewWrap);
      els.zoomToggleBtn.hidden = true;
      els.pageNav.hidden = true;
      return;
    }

    els.previewEmpty.hidden = true;
    if (state.isPdf) {
      els.imagePreviewWrap.hidden = true;
      els.zoomToggleBtn.hidden = true;
      els.pdfPreviewWrap.hidden = false;
      renderPdfFrame();
      updatePageNav();
    } else {
      els.pdfPreviewWrap.hidden = true;
      clearNode(els.pdfPreviewWrap);
      els.pageNav.hidden = true;
      els.imagePreviewWrap.hidden = false;
      els.imagePreview.src = state.previewUrl;
      els.imagePreview.classList.toggle("is-zoomed", state.isZoomed);
      els.zoomToggleBtn.hidden = false;
      els.zoomToggleBtn.setAttribute("aria-pressed", String(state.isZoomed));
      els.zoomToggleBtn.textContent = state.isZoomed ? "Fit width" : "Zoom in";
    }
  }

  function resetResults() {
    state.lastResponse = null;
    els.resultsContent.hidden = true;
    els.loadingSkeleton.hidden = true;
    els.resultsEmpty.hidden = false;
    els.telemetryBar.hidden = true;
  }

  function setExtracting(active) {
    state.isExtracting = active;
    els.extractBtn.disabled = active;
    els.clearBtn.disabled = active;
    els.extractBtnLabel.textContent = active ? "Extracting…" : "Extract Invoice";
    if (active) {
      els.resultsEmpty.hidden = true;
      els.resultsContent.hidden = true;
      els.loadingSkeleton.hidden = false;
    } else {
      els.loadingSkeleton.hidden = true;
    }
  }

  function handleFileSelection(file) {
    if (!file) {
      return;
    }
    clearError();
    const ext = getFileExtension(file.name);
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      showError(
        "Unsupported file type",
        `Cannot process "${file.name}". Please choose a PNG, JPG, JPEG, WEBP, or PDF file.`
      );
      return;
    }
    const maxBytes = state.maxFileSizeMb * 1024 * 1024;
    if (file.size === 0) {
      showError("Empty file", `"${file.name}" contains 0 bytes. Choose a non-empty invoice file.`);
      return;
    }
    if (file.size > maxBytes) {
      showError(
        "File too large",
        `"${file.name}" is ${formatBytes(file.size)}, exceeding the ${state.maxFileSizeMb} MB limit.`
      );
      return;
    }

    revokePreviewUrl();
    state.selectedFile = file;
    state.previewUrl = URL.createObjectURL(file);
    state.isPdf = ext === ".pdf";
    state.currentPage = 1;
    state.totalPages = 1;
    state.isZoomed = false;

    els.fileName.textContent = file.name;
    els.fileSize.textContent = formatBytes(file.size);
    els.fileBar.hidden = false;

    resetResults();
    renderPreview();
  }

  function clearSelection() {
    revokePreviewUrl();
    state.selectedFile = null;
    state.isPdf = false;
    state.currentPage = 1;
    state.totalPages = 1;
    state.isZoomed = false;
    els.fileInput.value = "";
    els.fileBar.hidden = true;
    clearError();
    resetResults();
    renderPreview();
  }

  function renderVerdict(reconciliation) {
    const warnings = Array.isArray(reconciliation.warnings) ? reconciliation.warnings : [];
    const failedCount = (reconciliation.checks || []).filter((c) => c.status === "failed").length;
    clearNode(els.verdictBadge);
    els.verdictBadge.className = "verdict-badge";

    if (reconciliation.needs_review) {
      els.verdictBadge.classList.add("verdict-fail");
      els.verdictBadge.appendChild(iconForStatus("failed"));
      els.verdictBadge.appendChild(document.createTextNode("Needs Review"));
      els.verdictSummary.textContent =
        failedCount > 0
          ? `${failedCount} accounting check${failedCount > 1 ? "s" : ""} failed. Inspect deltas before posting.`
          : "Total amount is missing or reconciliation requires manual confirmation.";
    } else if (warnings.length > 0) {
      els.verdictBadge.classList.add("verdict-warn");
      els.verdictBadge.appendChild(
        createSvgIcon(
          [
            {
              tag: "path",
              attrs: {
                d: "M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z",
              },
            },
            { tag: "line", attrs: { x1: 12, y1: 9, x2: 12, y2: 13 } },
            { tag: "line", attrs: { x1: 12, y1: 17, x2: 12.01, y2: 17 } },
          ],
          12
        )
      );
      els.verdictBadge.appendChild(document.createTextNode("Pass with Warnings"));
      els.verdictSummary.textContent = `Checks passed with ${warnings.length} accounting warning${warnings.length > 1 ? "s" : ""}.`;
    } else {
      els.verdictBadge.classList.add("verdict-pass");
      els.verdictBadge.appendChild(iconForStatus("passed"));
      els.verdictBadge.appendChild(document.createTextNode("Pass"));
      els.verdictSummary.textContent = "All applicable financial reconciliation checks balanced.";
    }
  }

  function renderReconciliation(reconciliation) {
    const warnings = Array.isArray(reconciliation.warnings) ? reconciliation.warnings : [];
    clearNode(els.warningsList);
    if (warnings.length > 0) {
      for (const warning of warnings) {
        const pill = document.createElement("span");
        pill.className = "warning-pill";
        pill.textContent = String(warning);
        els.warningsList.appendChild(pill);
      }
      els.warningsList.hidden = false;
    } else {
      els.warningsList.hidden = true;
    }

    clearNode(els.checksList);
    const checks = Array.isArray(reconciliation.checks) ? reconciliation.checks : [];
    for (const check of checks) {
      const row = document.createElement("div");
      row.className = "check-row";

      const top = document.createElement("div");
      top.className = "check-top";

      const name = document.createElement("span");
      name.className = "check-name";
      name.textContent = check.name;

      const statusPill = document.createElement("span");
      statusPill.className = `status-pill status-${check.status}`;
      statusPill.appendChild(iconForStatus(check.status));
      statusPill.appendChild(document.createTextNode(check.status));

      top.appendChild(name);
      top.appendChild(statusPill);
      row.appendChild(top);

      if (check.message) {
        const message = document.createElement("p");
        message.className = "check-message";
        message.textContent = check.message;
        row.appendChild(message);
      }

      const hasMetrics =
        check.expected !== null || check.actual !== null || check.delta !== null;
      if (hasMetrics) {
        const metrics = document.createElement("div");
        metrics.className = "check-metrics";
        const pairs = [
          ["Expected", check.expected],
          ["Actual", check.actual],
          ["Delta", check.delta],
        ];
        for (const [label, value] of pairs) {
          if (value === null || value === undefined) {
            continue;
          }
          const span = document.createElement("span");
          span.appendChild(document.createTextNode(`${label}: `));
          const valEl = document.createElement("span");
          valEl.className = "check-metric-value tabular";
          valEl.textContent = String(value);
          span.appendChild(valEl);
          metrics.appendChild(span);
        }
        row.appendChild(metrics);
      }

      els.checksList.appendChild(row);
    }
  }

  function appendFieldItem(container, label, value, { mono = false, isTotal = false } = {}) {
    const wrap = document.createElement("div");
    wrap.className = isTotal ? "field-item field-item-total" : "field-item";

    const dt = document.createElement("dt");
    dt.className = "field-label";
    dt.textContent = label;

    const dd = document.createElement("dd");
    const isMissing = value === null || value === undefined || value === "";
    dd.className = "field-value";
    if (mono && !isMissing) {
      dd.classList.add("field-value-mono");
    }
    if (isMissing) {
      dd.classList.add("field-value-missing");
      dd.textContent = "—";
    } else {
      dd.textContent = String(value);
    }

    wrap.appendChild(dt);
    wrap.appendChild(dd);
    container.appendChild(wrap);
  }

  function renderHeaderAndTotals(extraction) {
    clearNode(els.headerGrid);
    for (const field of HEADER_FIELDS) {
      appendFieldItem(els.headerGrid, field.label, extraction[field.key], { mono: field.mono });
    }

    clearNode(els.totalsGrid);
    for (const field of TOTAL_FIELDS) {
      appendFieldItem(els.totalsGrid, field.label, extraction[field.key], {
        mono: true,
        isTotal: field.isTotal,
      });
    }
  }

  function renderLineItems(lineItems) {
    clearNode(els.itemsTbody);
    const items = Array.isArray(lineItems) ? lineItems : [];
    els.itemsCount.textContent = `${items.length} item${items.length === 1 ? "" : "s"}`;

    if (items.length === 0) {
      els.itemsEmpty.hidden = false;
      return;
    }
    els.itemsEmpty.hidden = true;

    items.forEach((item, index) => {
      const tr = document.createElement("tr");

      const idxTd = document.createElement("td");
      idxTd.className = "col-index";
      idxTd.textContent = String(index + 1);
      tr.appendChild(idxTd);

      const descTd = document.createElement("td");
      descTd.textContent = item.description ?? "—";
      tr.appendChild(descTd);

      const numericValues = [item.quantity, item.unit_price, item.tax_rate, item.amount];
      for (const value of numericValues) {
        const td = document.createElement("td");
        td.className = "col-num";
        td.textContent = value === null || value === undefined ? "—" : String(value);
        tr.appendChild(td);
      }

      els.itemsTbody.appendChild(tr);
    });
  }

  function renderResponse(data) {
    state.lastResponse = data;
    state.totalPages = Math.max(1, Number(data.pages_processed) || 1);
    if (state.currentPage > state.totalPages) {
      state.currentPage = state.totalPages;
    }
    if (state.isPdf) {
      const frame = els.pdfPreviewWrap.querySelector(".pdf-frame");
      if (frame) {
        frame.title = `PDF invoice preview — page ${state.currentPage} of ${state.totalPages}`;
      }
    }
    updatePageNav();

    const pages = state.totalPages;
    els.telemetryPages.textContent = `${pages} page${pages === 1 ? "" : "s"}`;
    els.telemetryLatency.textContent = formatLatency(data.latency_ms);
    els.telemetryBackend.textContent = String(data.backend || "unknown");
    els.telemetryBar.hidden = false;

    renderVerdict(data.reconciliation);
    renderReconciliation(data.reconciliation);
    renderHeaderAndTotals(data.extraction);
    renderLineItems(data.extraction.line_items);

    els.rawJsonCode.textContent = JSON.stringify(data, null, 2);
    els.resultsEmpty.hidden = true;
    els.resultsContent.hidden = false;
  }

  function activateTab(target) {
    const isStructured = target === "structured";
    els.tabStructured.setAttribute("aria-selected", String(isStructured));
    els.tabStructured.tabIndex = isStructured ? 0 : -1;
    els.tabJson.setAttribute("aria-selected", String(!isStructured));
    els.tabJson.tabIndex = isStructured ? -1 : 0;
    els.panelStructured.hidden = !isStructured;
    els.panelJson.hidden = isStructured;
  }

  async function extractInvoice() {
    if (!state.selectedFile || state.isExtracting) {
      return;
    }
    clearError();
    setExtracting(true);
    const formData = new FormData();
    formData.append("file", state.selectedFile);

    try {
      const response = await fetch("/extract", {
        method: "POST",
        body: formData,
      });
      let payload = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }

      if (!response.ok) {
        const detail =
          (payload && typeof payload.detail === "string" && payload.detail) ||
          `Server responded with HTTP ${response.status}. Check the file and try again.`;
        const title =
          response.status >= 500
            ? `Backend error (${response.status})`
            : `Upload rejected (${response.status})`;
        showError(title, detail);
        els.resultsEmpty.hidden = false;
        return;
      }

      renderResponse(payload);
    } catch {
      showError(
        "Network error",
        "Could not reach the extraction API. Verify the FastAPI server is running and try again."
      );
      els.resultsEmpty.hidden = false;
    } finally {
      setExtracting(false);
    }
  }

  async function copyRawJson() {
    if (!state.lastResponse) {
      return;
    }
    const text = JSON.stringify(state.lastResponse, null, 2);
    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch {
        copied = false;
      }
    }
    if (!copied) {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      try {
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      }
      document.body.removeChild(textarea);
    }

    if (copied) {
      els.copyJsonBtn.textContent = "Copied";
      if (state.copyTimer) {
        clearTimeout(state.copyTimer);
      }
      state.copyTimer = setTimeout(() => {
        els.copyJsonBtn.textContent = "Copy JSON";
        state.copyTimer = null;
      }, 1800);
    } else {
      showError("Copy failed", "Select the JSON text manually or use Download JSON.");
    }
  }

  function downloadRawJson() {
    if (!state.lastResponse) {
      return;
    }
    const baseName = state.selectedFile ? state.selectedFile.name.replace(/\.[^.]+$/, "") : "invoice";
    const blob = new Blob([JSON.stringify(state.lastResponse, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${baseName}_extracted.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  async function loadHealth() {
    try {
      const response = await fetch("/health");
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();
      state.maxPages = Number(data.max_pages) || 10;
      state.maxFileSizeMb = Number(data.max_file_size_mb) || 20;

      els.healthPill.className = "health-pill health-ok";
      els.healthText.textContent = `${data.backend} · ${data.model_name} · max ${state.maxPages} pages`;
      els.uploadHint.textContent = `PNG, JPG, WEBP, or PDF · Up to ${state.maxPages} pages · ${state.maxFileSizeMb} MB max`;
    } catch {
      els.healthPill.className = "health-pill health-error";
      els.healthText.textContent = "API unavailable";
    }
  }

  function bindEvents() {
    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    els.dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
    els.dropzone.addEventListener("dragleave", () => {
      els.dropzone.classList.remove("is-dragover");
    });
    els.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("is-dragover");
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length > 0) {
        handleFileSelection(files[0]);
      }
    });

    els.fileInput.addEventListener("change", () => {
      if (els.fileInput.files && els.fileInput.files.length > 0) {
        handleFileSelection(els.fileInput.files[0]);
      }
    });

    els.clearBtn.addEventListener("click", clearSelection);
    els.extractBtn.addEventListener("click", extractInvoice);
    els.dismissErrorBtn.addEventListener("click", clearError);

    els.zoomToggleBtn.addEventListener("click", () => {
      state.isZoomed = !state.isZoomed;
      els.imagePreview.classList.toggle("is-zoomed", state.isZoomed);
      els.zoomToggleBtn.setAttribute("aria-pressed", String(state.isZoomed));
      els.zoomToggleBtn.textContent = state.isZoomed ? "Fit width" : "Zoom in";
    });

    els.prevPageBtn.addEventListener("click", () => {
      if (state.currentPage > 1) {
        state.currentPage -= 1;
        renderPdfFrame();
        updatePageNav();
      }
    });
    els.nextPageBtn.addEventListener("click", () => {
      if (state.currentPage < state.totalPages) {
        state.currentPage += 1;
        renderPdfFrame();
        updatePageNav();
      }
    });

    els.tabStructured.addEventListener("click", () => activateTab("structured"));
    els.tabJson.addEventListener("click", () => activateTab("json"));

    const onTabKeydown = (event) => {
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        const next = event.currentTarget === els.tabStructured ? "json" : "structured";
        activateTab(next);
        (next === "structured" ? els.tabStructured : els.tabJson).focus();
      }
    };
    els.tabStructured.addEventListener("keydown", onTabKeydown);
    els.tabJson.addEventListener("keydown", onTabKeydown);

    els.copyJsonBtn.addEventListener("click", copyRawJson);
    els.downloadJsonBtn.addEventListener("click", downloadRawJson);

    window.addEventListener("beforeunload", revokePreviewUrl);
  }

  bindEvents();
  loadHealth();
})();
