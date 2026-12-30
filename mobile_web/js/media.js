// Mobile Media Studio screen (private build only, gated by state.features.media_editor).
// Tabs: Library (thumbnails, upload, preview/play, delete-with-confirm), Jobs (progress + cancel), EDL Review (approve/reject).

import { el } from "./dom.js";
import { state } from "./state.js";

function fmtDur(sec) {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function fmtSize(bytes) {
  const n = Number(bytes || 0);
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${n} B`;
}

async function fetchBlobUrl(path) {
  const base = (state.serverUrl || "").replace(/\/+$/, "");
  const headers = state.token ? { Authorization: `Bearer ${state.token}` } : {};
  const res = await fetch(`${base}${path}`, { headers });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export function mountMedia(parent, { api }) {
  const screen = el("section", { class: "screen media-screen" });
  const blobUrls = [];
  let alive = true;
  let activeTab = "library";
  let kindFilter = "all";
  let pollTimer = null;

  const trackBlob = (u) => { blobUrls.push(u); return u; };

  // Header
  const fileInput = el("input", { type: "file", accept: "video/*,audio/*,image/*", hidden: true });
  const uploadBtn = el("button", { class: "media-accent-btn", type: "button", text: "+ Upload" });
  uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    uploadBtn.disabled = true;
    uploadBtn.textContent = "Uploading…";
    try {
      await api.mediaLibUpload(file);
      await loadActive();
    } catch (err) {
      statusNote.textContent = err && err.message ? err.message : "Upload failed";
    } finally {
      uploadBtn.disabled = false;
      uploadBtn.textContent = "+ Upload";
      fileInput.value = "";
    }
  });

  const hdr = el("div", { class: "media-hdr" }, [
    el("div", {}, [
      el("h2", { class: "screen-title", text: "Media Studio" }),
      el("p", { class: "media-sub", text: "Local library, ffmpeg jobs & EDL review" }),
    ]),
    uploadBtn,
    fileInput,
  ]);

  const statusNote = el("div", { class: "media-note" });

  // Segmented sub-tabs
  const seg = el("div", { class: "media-seg" });
  const tabBtns = {};
  for (const [id, label] of [["library", "Library"], ["jobs", "Jobs"], ["edls", "EDL Review"]]) {
    const btn = el("button", { type: "button", class: id === activeTab ? "media-seg-btn active" : "media-seg-btn", text: label });
    btn.addEventListener("click", () => {
      activeTab = id;
      for (const [k, b] of Object.entries(tabBtns)) b.classList.toggle("active", k === activeTab);
      loadActive();
    });
    tabBtns[id] = btn;
    seg.append(btn);
  }

  const body = el("div", { class: "media-body" });
  const modalRoot = el("div", { class: "media-modal-backdrop", hidden: true });
  modalRoot.addEventListener("click", (e) => {
    if (e.target === modalRoot) closeModal();
  });

  function closeModal() {
    modalRoot.hidden = true;
    modalRoot.replaceChildren();
  }

  async function openPreview(item) {
    const box = el("div", { class: "media-modal" });
    const title = el("div", { class: "media-modal-title", text: item.name || "Media" });
    const stage = el("div", { class: "media-modal-stage", text: "Loading preview…" });
    const meta = el("div", {
      class: "media-meta",
      text: `${item.kind || "clip"} • ${fmtDur(item.duration)} • ${item.width || 0}×${item.height || 0} • ${fmtSize(item.size_bytes)}`,
    });
    const closeBtn = el("button", { type: "button", class: "media-subtle-btn", text: "Close" });
    closeBtn.addEventListener("click", closeModal);
    box.append(title, stage, meta, el("div", { class: "media-actions" }, [closeBtn]));
    modalRoot.replaceChildren(box);
    modalRoot.hidden = false;

    try {
      const url = trackBlob(await fetchBlobUrl(`/api/v1/media-lib/items/${encodeURIComponent(item.id)}/file`));
      if (!alive) return;
      if (item.kind === "image" || item.kind === "sheet") {
        stage.replaceChildren(el("img", { src: url, alt: item.name, class: "media-preview-el" }));
      } else if (item.kind === "audio") {
        stage.replaceChildren(el("audio", { src: url, controls: true, class: "media-preview-el" }));
      } else {
        stage.replaceChildren(el("video", { src: url, controls: true, playsinline: true, class: "media-preview-el" }));
      }
    } catch (err) {
      stage.textContent = err && err.message ? err.message : "Could not load preview";
    }
  }

  function renderLibrary(items) {
    const filters = el("div", { class: "media-filters" });
    for (const [k, lbl] of [["all", "All"], ["clip", "Clips"], ["render", "Renders"], ["sheet", "Sheets"]]) {
      const b = el("button", { type: "button", class: k === kindFilter ? "media-chip active" : "media-chip", text: lbl });
      b.addEventListener("click", () => { kindFilter = k; loadActive(); });
      filters.append(b);
    }

    const grid = el("div", { class: "media-grid" });
    if (!items.length) {
      grid.append(el("div", { class: "media-empty", text: "No media items yet. Upload a clip or ask an agent to edit room videos." }));
    } else {
      for (const item of items) {
        const thumbWrap = el("div", { class: "media-thumb" });
        const img = el("img", { alt: item.name || "thumb" });
        thumbWrap.append(img);
        fetchBlobUrl(`/api/v1/media-lib/items/${encodeURIComponent(item.id)}/thumb`)
          .then((u) => { if (alive) img.src = trackBlob(u); })
          .catch(() => {});

        const pills = el("div", { class: "media-pills" }, [
          el("span", { class: "media-pill", text: String(item.kind || "clip").toUpperCase() }),
        ]);
        if (item.duration) pills.append(el("span", { class: "media-pill", text: fmtDur(item.duration) }));
        if (item.qa_passed === true) pills.append(el("span", { class: "media-pill ok", text: "QA PASS" }));
        if (item.qa_passed === false) pills.append(el("span", { class: "media-pill warn", text: "QA WARN" }));

        const playBtn = el("button", { type: "button", class: "media-subtle-btn", text: "Preview" });
        playBtn.addEventListener("click", () => openPreview(item));
        const delBtn = el("button", { type: "button", class: "media-danger-btn", text: "Delete" });
        delBtn.addEventListener("click", async () => {
          if (!window.confirm(`Delete "${item.name}" from the local Media Library?`)) return;
          await api.mediaLibDelete(item.id);
          await loadActive();
        });

        const card = el("article", { class: "media-card" }, [
          thumbWrap,
          el("div", { class: "media-card-name", text: item.name || item.id }),
          pills,
          el("div", { class: "media-meta", text: `${item.width || 0}×${item.height || 0} • ${fmtSize(item.size_bytes)}` }),
          el("div", { class: "media-actions" }, [playBtn, delBtn]),
        ]);
        grid.append(card);
      }
    }
    body.replaceChildren(filters, grid);
  }

  function renderJobs(jobs) {
    const list = el("div", { class: "media-stack" });
    if (!jobs.length) {
      list.append(el("div", { class: "media-empty", text: "No background render jobs yet." }));
    } else {
      for (const job of jobs) {
        const pct = Math.round(Number(job.progress || 0) * 100);
        const st = String(job.status || "queued").toUpperCase().replace(/_/g, " ");
        const stCls = job.status === "completed" ? "media-pill ok" : (job.status === "failed" || job.status === "awaiting_approval" ? "media-pill warn" : "media-pill");
        const barFill = el("div", { class: "media-bar-fill" });
        barFill.style.width = `${pct}%`;
        const card = el("article", { class: "media-card" }, [
          el("div", { class: "media-row-between" }, [
            el("strong", { text: `${job.title || job.job_id} (${job.kind || "edit"})` }),
            el("span", { class: stCls, text: st }),
          ]),
          el("div", { class: "media-bar" }, [barFill]),
          el("div", { class: "media-meta", text: `${pct}% • ${job.message || job.stage || ""}` }),
        ]);
        if (job.status === "queued" || job.status === "running" || job.status === "awaiting_approval") {
          const cancelBtn = el("button", { type: "button", class: "media-danger-btn", text: "Cancel" });
          cancelBtn.addEventListener("click", async () => {
            await api.mediaLibCancelJob(job.job_id);
            await loadActive();
          });
          card.append(el("div", { class: "media-actions" }, [cancelBtn]));
        }
        list.append(card);
      }
    }
    body.replaceChildren(list);
  }

  function renderEdls(edls) {
    const list = el("div", { class: "media-stack" });
    if (!edls.length) {
      list.append(el("div", { class: "media-empty", text: "No EDLs waiting for review." }));
    } else {
      for (const edl of edls) {
        const st = String(edl.status || "draft").toUpperCase().replace(/_/g, " ");
        const card = el("article", { class: "media-card" }, [
          el("div", { class: "media-row-between" }, [
            el("strong", { text: `EDL: ${edl.title || edl.edl_id} (${edl.style || "generic"})` }),
            el("span", { class: edl.status === "rendered" || edl.status === "approved" ? "media-pill ok" : "media-pill warn", text: st }),
          ]),
        ]);
        if (edl.contact_sheet) {
          const sheetImg = el("img", { class: "media-edl-sheet", alt: "Contact sheet" });
          card.append(sheetImg);
          fetchBlobUrl(`/api/v1/media-lib/items/${encodeURIComponent(edl.contact_sheet)}/file`)
            .then((u) => { if (alive) sheetImg.src = trackBlob(u); })
            .catch(() => {});
        }
        const clipsBox = el("div", { class: "media-edl-clips" });
        const checks = [];
        for (const clip of (edl.clips || [])) {
          const cb = el("input", { type: "checkbox", checked: true });
          const dur = Math.max(0, Number(clip.end || 0) - Number(clip.start || 0)).toFixed(1);
          const lbl = el("label", { class: "media-edl-clip" }, [
            cb,
            el("span", { text: `${clip.clip} [${clip.role || "body"}] ${Number(clip.start).toFixed(1)}s–${Number(clip.end).toFixed(1)}s (${dur}s)` }),
          ]);
          clipsBox.append(lbl);
          checks.push([cb, clip]);
        }
        card.append(clipsBox);
        if (edl.status === "draft" || edl.status === "pending_approval") {
          const approveBtn = el("button", { type: "button", class: "media-accent-btn", text: "Approve & Render" });
          approveBtn.addEventListener("click", async () => {
            const kept = checks.filter(([c]) => c.checked).map(([, cl]) => cl);
            if (!kept.length) return;
            await api.mediaLibApproveEdl(edl.edl_id, { clips: kept });
            activeTab = "jobs";
            for (const [k, b] of Object.entries(tabBtns)) b.classList.toggle("active", k === activeTab);
            await loadActive();
          });
          const rejectBtn = el("button", { type: "button", class: "media-danger-btn", text: "Reject" });
          rejectBtn.addEventListener("click", async () => {
            await api.mediaLibRejectEdl(edl.edl_id);
            await loadActive();
          });
          card.append(el("div", { class: "media-actions" }, [rejectBtn, approveBtn]));
        }
        list.append(card);
      }
    }
    body.replaceChildren(list);
  }

  async function loadActive() {
    statusNote.textContent = "";
    try {
      if (activeTab === "library") {
        const res = await api.mediaLibItems(kindFilter);
        if (alive) renderLibrary((res && res.items) || []);
      } else if (activeTab === "jobs") {
        const res = await api.mediaLibJobs();
        if (alive) renderJobs((res && res.jobs) || []);
      } else {
        const res = await api.mediaLibEdls();
        if (alive) renderEdls((res && res.edls) || []);
      }
    } catch (err) {
      if (alive) statusNote.textContent = err && err.message ? err.message : "Could not load Media Studio";
    }
  }

  screen.append(hdr, statusNote, seg, body, modalRoot);
  parent.replaceChildren(screen);
  loadActive();
  pollTimer = setInterval(() => {
    if (alive && activeTab === "jobs") loadActive();
  }, 2500);

  return {
    render() {},
    destroy() {
      alive = false;
      if (pollTimer) clearInterval(pollTimer);
      for (const u of blobUrls) {
        try { URL.revokeObjectURL(u); } catch (_) {}
      }
    },
  };
}
