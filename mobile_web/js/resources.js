// Phone Resources screen: circular GPU / VRAM / CPU / RAM gauges and the scheduler queue.
// Polls GET /api/v1/resources and GET /api/v1/queue (Scheduler Protocol v1) while this tab is
// mounted and the page is visible. Missing endpoints grey the gauges and show a message.
// Null probe fields render as "--" with an empty gauge. Nothing here throws into the rest of the app.
// Debug mock: ?mock=resources (optional load=high, queue=empty, gpu=null) or localStorage waerhouse.mock=resources.

import { el } from "./dom.js";

export const POLL_MS = 2000;
const GAUGE_R = 46;
const GAUGE_C = 2 * Math.PI * GAUGE_R;
const MOCK_STORE = "waerhouse.mock";

function finiteNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function clampPct(value) {
  const n = finiteNumber(value);
  if (n === null) return null;
  return Math.max(0, Math.min(100, n));
}

export function usedPct(used, total) {
  const u = finiteNumber(used);
  const t = finiteNumber(total);
  if (u === null || t === null || t <= 0) return null;
  return clampPct((u / t) * 100);
}

export function formatPct(value) {
  const n = clampPct(value);
  if (n === null) return "--";
  return `${Math.round(n)}%`;
}

export function formatBytes(bytes) {
  const n = finiteNumber(bytes);
  if (n === null || n < 0) return "--";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = n;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const digits = unit === 0 || value >= 10 ? 0 : 1;
  return `${value.toFixed(digits)} ${units[unit]}`;
}

export function formatPair(used, total) {
  const left = formatBytes(used);
  const right = formatBytes(total);
  if (left === "--" && right === "--") return "--";
  return `${left} / ${right}`;
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || seconds === "") return "--";
  const n = finiteNumber(seconds);
  if (n === null || n < 0) return "--";
  if (n < 60) return `${Math.round(n)}s`;
  if (n < 3600) {
    const m = Math.floor(n / 60);
    const s = Math.round(n % 60);
    return s ? `${m}m ${s}s` : `${m}m`;
  }
  const h = Math.floor(n / 3600);
  const m = Math.floor((n % 3600) / 60);
  return m ? `${h}h ${m}m` : `${h}h`;
}

// Interface Queue usage thresholds and colors (sevinOG/interface, MIT).
export const USAGE_AMBER_AT = 75;
export const USAGE_RED_AT = 90;
export const USAGE_GREEN = "#8fd4a8";
export const USAGE_AMBER = "#f5c97a";
export const USAGE_RED = "#ff5866";
export const USAGE_STALE = "#8b8c9a";

export function gaugeTone(pct) {
  const n = clampPct(pct);
  if (n === null) return "null";
  if (n >= USAGE_RED_AT) return "high";
  if (n >= USAGE_AMBER_AT) return "warn";
  return "ok";
}

export function usageColor(pct, stale = false) {
  if (stale) return USAGE_STALE;
  const n = clampPct(pct);
  if (n === null) return USAGE_STALE;
  if (n >= USAGE_RED_AT) return USAGE_RED;
  if (n >= USAGE_AMBER_AT) return USAGE_AMBER;
  return USAGE_GREEN;
}

export function queueUsagePercent(entries) {
  const rows = Array.isArray(entries) ? entries : [];
  if (!rows.length) return 0;
  const queued = rows.filter((row) => String(row && row.state || "") === "queued").length;
  const active = rows.length - queued;
  return Math.max(0, Math.min(100, active * 35 + queued * 20));
}

export function resourcesMockConfig(search, storage) {
  let query = "";
  try {
    query = search == null ? (typeof location !== "undefined" ? location.search : "") : String(search);
  } catch {
    query = "";
  }
  const params = new URLSearchParams(query.startsWith("?") ? query.slice(1) : query);
  let stored = "";
  try {
    const store = storage === undefined ? (typeof localStorage !== "undefined" ? localStorage : null) : storage;
    stored = store ? String(store.getItem(MOCK_STORE) || "") : "";
  } catch {
    stored = "";
  }
  const flag = String(params.get("mock") || stored || "").trim().toLowerCase();
  if (flag !== "resources" && !flag.startsWith("resources-") && !flag.startsWith("resources:")) return null;
  const loadHint = `${flag} ${params.get("load") || ""}`.toLowerCase();
  const queueHint = `${flag} ${params.get("queue") || ""}`.toLowerCase();
  const gpuHint = `${flag} ${params.get("gpu") || ""}`.toLowerCase();
  return {
    load: loadHint.includes("high") ? "high" : "moderate",
    queue: queueHint.includes("empty") ? "empty" : "busy",
    gpuUtilNull: gpuHint.includes("null"),
  };
}

export function mockResources(load = "moderate", now = Date.now(), { gpuUtilNull = false } = {}) {
  const high = load === "high";
  return {
    gpu: {
      util_pct: gpuUtilNull ? null : high ? 96.0 : 42.0,
      vram_used_bytes: high ? 23_622_320_128 : 10_310_595_379,
      vram_total_bytes: 25_769_803_776,
      name: "NVIDIA GeForce RTX 4090",
    },
    cpu: { util_pct: high ? 91.0 : 28.0 },
    ram: {
      used_bytes: high ? 58_254_163_968 : 19_327_352_832,
      total_bytes: 68_719_476_736,
    },
    ts: now / 1000,
  };
}

export function mockQueue(kind = "busy", now = Date.now()) {
  const ts = now / 1000;
  if (kind === "empty") return { entries: [], ts };
  const ago = (seconds) => ts - seconds;
  return {
    entries: [
      {
        job_id: "job_01j9k8m8a1b2",
        client_id: "waerhouse",
        model: "qwen2.5-27b",
        resource: "gpu",
        state: "running",
        position: 0,
        wait_s: 0.0,
        eta_s: 12.0,
        enqueued_at: ago(24),
      },
      {
        job_id: "job_01j9k8n9p3q1",
        client_id: "eche",
        model: "atomic_qwen4",
        resource: "gpu",
        state: "queued",
        position: 1,
        wait_s: 9.0,
        eta_s: 21.5,
        enqueued_at: ago(9),
      },
      {
        job_id: "job_01j9k8p0c3d4",
        client_id: "trade",
        model: "whisper-large",
        resource: "cpu",
        state: "granted",
        position: 0,
        wait_s: 6.0,
        eta_s: 12.0,
        enqueued_at: ago(6),
      },
    ],
    ts,
  };
}

function svgEl(name, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
}

function makeGauge(id, title) {
  const track = svgEl("circle", { class: "res-gauge-track", cx: 60, cy: 60, r: GAUGE_R });
  const arc = svgEl("circle", {
    class: "res-gauge-arc",
    cx: 60,
    cy: 60,
    r: GAUGE_R,
    "stroke-dasharray": String(GAUGE_C),
    "stroke-dashoffset": String(GAUGE_C),
  });
  const svg = svgEl("svg", { viewBox: "0 0 120 120", class: "res-gauge-svg", "aria-hidden": "true" });
  svg.append(track, arc);
  const pct = el("div", { class: "res-gauge-pct", text: "--" });
  const label = el("div", { class: "res-gauge-label", text: title });
  const detail = el("div", { class: "res-gauge-detail" });
  const bytes = el("div", { class: "res-gauge-bytes" });
  const barFill = el("div", { class: "res-usage-fill" });
  const bar = el("div", { class: "res-usage-bar", "aria-hidden": "true" }, [barFill]);
  const caption = el("div", { class: "res-usage-caption", text: `${title} --` });
  const node = el("div", { class: "res-gauge off", "data-gauge": id }, [
    el("div", { class: "res-gauge-dial" }, [svg, pct]),
    label,
    detail,
    bytes,
    bar,
    caption,
  ]);
  return {
    node,
    set({ pctValue, detailText, bytesText, unavailable }) {
      const tone = unavailable ? "off" : gaugeTone(pctValue);
      node.className = `res-gauge ${tone}`;
      const n = unavailable ? null : clampPct(pctValue);
      pct.textContent = n === null ? "--" : formatPct(n);
      const filled = n === null ? 0 : n;
      arc.setAttribute("stroke-dashoffset", String(GAUGE_C * (1 - filled / 100)));
      barFill.style.width = `${filled}%`;
      barFill.style.background = unavailable || n === null ? USAGE_STALE : usageColor(n);
      caption.textContent = `${title} ${pct.textContent}`;
      caption.style.color = unavailable || n === null ? USAGE_STALE : "";
      detail.textContent = detailText || "";
      bytes.textContent = bytesText || "";
      node.setAttribute("aria-label", `${title} ${pct.textContent}${detailText ? `, ${detailText}` : ""}${bytesText ? `, ${bytesText}` : ""}`);
    },
  };
}

function queueRow(entry) {
  const state = String(entry.state || "queued");
  const resource = String(entry.resource || "");
  const bits = [];
  if (resource) bits.push(resource.toUpperCase());
  if (entry.client_id) bits.push(String(entry.client_id));
  if (entry.position !== null && entry.position !== undefined && entry.position !== "") bits.push(`pos ${entry.position}`);
  bits.push(`wait ${formatDuration(entry.wait_s)}`);
  bits.push(`ETA ${formatDuration(entry.eta_s)}`);
  return el("div", { class: `res-job ${state}` }, [
    el("div", { class: "res-job-head" }, [
      el("span", { class: "res-job-model", text: String(entry.model || "unknown model") }),
      el("span", { class: `res-job-state ${state}`, text: state }),
    ]),
    el("div", { class: "res-job-meta", text: bits.join(" · ") }),
  ]);
}

export function mountResources(parent, { api }) {
  const screen = el("section", { class: "screen resources" });
  const note = el("p", { class: "note res-note", role: "status" });
  const gpuName = el("p", { class: "res-gpu-name", text: "GPU" });
  const gauges = {
    gpu: makeGauge("gpu", "GPU"),
    vram: makeGauge("vram", "VRAM"),
    cpu: makeGauge("cpu", "CPU"),
    ram: makeGauge("ram", "RAM"),
  };
  const gaugeGrid = el("div", { class: "res-gauges" }, [gauges.gpu.node, gauges.vram.node, gauges.cpu.node, gauges.ram.node]);
  const queueTitle = el("h3", { class: "res-queue-title", text: "Queue" });
  const queueNote = el("p", { class: "note res-queue-note", role: "status" });
  const queueFill = el("div", { class: "res-usage-fill" });
  const queueBar = el("div", { class: "res-usage-bar res-queue-usage-bar", "aria-hidden": "true" }, [queueFill]);
  const queueCaption = el("div", { class: "res-usage-caption", text: "Queue usage 0%" });
  const queueHint = el("div", { class: "res-usage-hint", text: "" });
  const queueUsage = el("div", { class: "res-queue-usage" }, [
    queueBar,
    el("div", { class: "res-usage-row" }, [queueCaption, queueHint]),
  ]);
  const queueList = el("div", { class: "res-queue", role: "list" });
  const layout = el("div", { class: "res-layout" }, [
    el("div", { class: "res-meters" }, [gpuName, gaugeGrid]),
    el("div", { class: "res-queue-pane" }, [queueTitle, queueUsage, queueNote, queueList]),
  ]);
  screen.append(
    el("header", { class: "header res-header" }, [
      el("div", { class: "header-text" }, [el("p", { class: "eyebrow", text: "Waerhouse" }), el("h1", { text: "Resources" })]),
    ]),
    note,
    layout,
  );
  parent.append(screen);

  let stopped = false;
  let timer = 0;
  let inflight = false;
  const mock = resourcesMockConfig();

  function greyGauges() {
    gpuName.textContent = "GPU";
    for (const gauge of Object.values(gauges)) gauge.set({ unavailable: true });
  }

  function paintResources(data) {
    const gpu = data && data.gpu && typeof data.gpu === "object" ? data.gpu : {};
    const cpu = data && data.cpu && typeof data.cpu === "object" ? data.cpu : {};
    const ram = data && data.ram && typeof data.ram === "object" ? data.ram : {};
    const name = gpu.name ? String(gpu.name) : "GPU";
    gpuName.textContent = name;
    gauges.gpu.set({ pctValue: gpu.util_pct });
    const vramPct = usedPct(gpu.vram_used_bytes, gpu.vram_total_bytes);
    gauges.vram.set({
      pctValue: vramPct,
      bytesText: formatPair(gpu.vram_used_bytes, gpu.vram_total_bytes),
    });
    gauges.cpu.set({ pctValue: cpu.util_pct });
    const ramPct = usedPct(ram.used_bytes, ram.total_bytes);
    gauges.ram.set({
      pctValue: ramPct,
      bytesText: formatPair(ram.used_bytes, ram.total_bytes),
    });
  }

  function paintQueueUsage(entries, { unavailable = false } = {}) {
    const rows = Array.isArray(entries) ? entries : [];
    const pct = unavailable ? 0 : queueUsagePercent(rows);
    const queued = rows.filter((row) => String(row && row.state || "") === "queued").length;
    const active = rows.length - queued;
    queueFill.style.width = `${unavailable ? 0 : pct}%`;
    queueFill.style.background = unavailable ? USAGE_STALE : usageColor(pct);
    queueCaption.textContent = unavailable ? "Queue usage --" : `Queue usage ${pct}%`;
    queueCaption.style.color = unavailable ? USAGE_STALE : "";
    queueHint.textContent = unavailable ? "" : rows.length ? `${active} running · ${queued} queued` : "idle";
  }

  function paintQueue(data) {
    const entries = data && Array.isArray(data.entries) ? data.entries : [];
    queueList.replaceChildren();
    paintQueueUsage(entries);
    if (!entries.length) {
      queueNote.textContent = "";
      queueList.append(el("div", { class: "res-queue-empty", text: "Nothing queued." }));
      return;
    }
    queueNote.textContent = "";
    for (const entry of entries) {
      if (entry && typeof entry === "object") queueList.append(queueRow(entry));
    }
  }

  function paintUnavailable(kind, message) {
    if (kind === "resources" || kind === "both") {
      greyGauges();
      note.textContent = message;
      note.className = "note res-note down";
      screen.classList.add("unavailable");
    }
    if (kind === "queue" || kind === "both") {
      queueList.replaceChildren();
      paintQueueUsage([], { unavailable: true });
      queueNote.textContent = message;
      queueNote.className = "note res-queue-note down";
    }
  }

  function errorMessage(error) {
    if (!error) return "Resource data is not available.";
    if (error.status === 404 || error.code === "not_found") return "This server does not report resources yet.";
    if (error.status === 0 || error.code === "network") return "Can't reach the server.";
    if (error.code === "broker-shutting-down") return error.detail || "The scheduler is restarting.";
    return error.detail || error.message || "Resource data is not available.";
  }

  async function load() {
    if (mock) {
      paintResources(mockResources(mock.load, Date.now(), { gpuUtilNull: mock.gpuUtilNull }));
      paintQueue(mockQueue(mock.queue));
      note.textContent = "Debug mock data.";
      note.className = "note res-note mock";
      queueNote.textContent = "";
      screen.classList.remove("unavailable");
      return;
    }
    const [resourcesResult, queueResult] = await Promise.allSettled([api.resources(), api.queue()]);
    if (stopped) return;
    const resourcesOk = resourcesResult.status === "fulfilled";
    const queueOk = queueResult.status === "fulfilled";
    if (resourcesOk) {
      paintResources(resourcesResult.value || {});
      note.textContent = "";
      note.className = "note res-note";
      screen.classList.remove("unavailable");
    }
    if (queueOk) paintQueue(queueResult.value || { entries: [] });
    if (!resourcesOk && !queueOk) {
      paintUnavailable("both", errorMessage(resourcesResult.reason || queueResult.reason));
      return;
    }
    if (!resourcesOk) paintUnavailable("resources", errorMessage(resourcesResult.reason));
    if (!queueOk) paintUnavailable("queue", errorMessage(queueResult.reason));
  }

  async function refresh() {
    if (stopped || inflight) return;
    if (typeof document !== "undefined" && document.hidden) return;
    inflight = true;
    try {
      await load();
    } catch {
      if (!stopped) paintUnavailable("both", "Resource data is not available.");
    } finally {
      inflight = false;
      schedule();
    }
  }

  function schedule() {
    clearTimeout(timer);
    if (stopped) return;
    timer = setTimeout(refresh, POLL_MS);
  }

  function onVisibility() {
    if (stopped) return;
    if (document.hidden) {
      clearTimeout(timer);
      return;
    }
    refresh();
  }

  document.addEventListener("visibilitychange", onVisibility);
  greyGauges();
  refresh();

  return {
    destroy() {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    },
  };
}
