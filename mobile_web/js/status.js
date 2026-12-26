// Persistent phone status strip: active model · VRAM · scheduler queue.
// Polls the same read-only endpoints as the Resources tab (GET /api/v1/resources, GET /api/v1/queue)
// while the app is paired and visible. Servers without those endpoints show "--".
// Honors the Resources debug mock (?mock=resources).

import { el } from "./dom.js";
import { formatBytes, mockQueue, mockResources, resourcesMockConfig } from "./resources.js";

const POLL_MS = 4000;

function gb(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return null;
  return n / 1024 ** 3;
}

export function mountStatusStrip({ api, isSignedIn }) {
  const model = el("span", { class: "status-model", text: "--" });
  const vram = el("span", { class: "status-vram", text: "VRAM --" });
  const queue = el("span", { class: "status-queue", text: "Queue: --" });
  const strip = el("div", { class: "status-strip", role: "status", "aria-live": "off" }, [
    el("span", { class: "status-left" }, [model, vram]),
    queue,
  ]);
  strip.hidden = true;
  let timer = 0;
  let stopped = false;

  function paint(res, q) {
    const gpu = res && res.gpu && typeof res.gpu === "object" ? res.gpu : null;
    const used = gpu ? gb(gpu.vram_used_bytes) : null;
    const total = gpu ? gb(gpu.vram_total_bytes) : null;
    vram.textContent = used !== null && total !== null ? `${used.toFixed(1)}/${total.toFixed(0)}G VRAM` : gpu ? `VRAM ${formatBytes(gpu.vram_used_bytes)}` : "VRAM --";
    const entries = q && Array.isArray(q.entries) ? q.entries : null;
    if (!entries) {
      model.textContent = "--";
      queue.textContent = "Queue: --";
      queue.className = "status-queue";
      return;
    }
    const running = entries.find((e) => e && (e.state === "running" || e.state === "granted"));
    const waiting = entries.filter((e) => e && e.state === "queued").length;
    model.textContent = running && running.model ? String(running.model) : entries.length ? String(entries[0].model || "--") : "idle";
    queue.textContent = waiting ? `Queue: ${waiting} waiting` : "Queue: idle";
    queue.className = `status-queue${waiting ? " waiting" : ""}`;
  }

  async function load() {
    if (stopped || !isSignedIn()) return;
    const mock = resourcesMockConfig();
    if (mock) {
      paint(mockResources(mock.load, Date.now(), { gpuUtilNull: mock.gpuUtilNull }), mockQueue(mock.queue));
      return;
    }
    const [r, q] = await Promise.allSettled([api.resources(), api.queue()]);
    if (stopped) return;
    paint(r.status === "fulfilled" ? r.value : null, q.status === "fulfilled" ? q.value : null);
  }

  function schedule() {
    clearTimeout(timer);
    if (stopped) return;
    timer = setTimeout(tick, POLL_MS);
  }

  async function tick() {
    if (document.hidden || strip.hidden) {
      schedule();
      return;
    }
    try {
      await load();
    } catch {
      /* keep the last reading */
    }
    schedule();
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !strip.hidden) tick();
  });

  return {
    node: strip,
    update(visible) {
      const wasHidden = strip.hidden;
      strip.hidden = !visible;
      if (visible && wasHidden) tick();
    },
    destroy() {
      stopped = true;
      clearTimeout(timer);
    },
  };
}
