import { icon, el, formatTime, initials, cssEscape } from "./dom.js";
import { renderMarkdown } from "./markdown.js";
import { normalizeServer } from "./api.js";
import {
  state,
  authorName,
  previewText,
  displayUnread,
  bucket,
} from "./state.js";

const blobUrls = new Map();

export function dropBlobs() {
  for (const url of blobUrls.values()) URL.revokeObjectURL(url);
  blobUrls.clear();
}

export function toast(message) {
  const node = document.getElementById("toast");
  if (!node) return;
  node.textContent = message;
  node.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => node.classList.remove("show"), 2800);
}

function logo() {
  return el("div", {
    class: "logo",
    html: `<svg viewBox="0 0 48 48" width="48" height="48" aria-hidden="true">
      <rect width="48" height="48" rx="6" fill="#7c6df2"/>
      <path d="M12 16 L18 32 L24 22 L30 32 L36 16" fill="none" stroke="#F4F4F8" stroke-width="2.5" stroke-linejoin="miter" stroke-linecap="square"/>
      <path d="M16 36 H32" stroke="#F4F4F8" stroke-width="2.5" stroke-linecap="square"/>
    </svg>`,
  });
}

function statusLabel(status) {
  if (status === "thinking") return "Thinking";
  if (status === "idle") return "Idle";
  return "Offline";
}

function barIndex(id) {
  let hash = 0;
  const text = String(id || "");
  for (let i = 0; i < text.length; i += 1) hash = (hash * 31 + text.charCodeAt(i)) >>> 0;
  return String(hash % 4);
}

function isAuthedMedia(url) {
  try {
    const parsed = new URL(url, `${state.serverUrl}/`);
    return parsed.pathname.startsWith("/api/");
  } catch {
    return false;
  }
}

// Same bytes the desktop composer accepts (waerhouse/attachments.py). The picker
// also lists documents; those bytes are refused here and again by the server.
const FILE_ACCEPT = "image/*,video/*,.pdf,.txt,.md,.csv,.doc,.docx,.ppt,.pptx,.xls,.xlsx,.rtf,application/pdf,text/plain";
const MAX_ATTACHMENTS = 6;
const MAX_IMAGE_BYTES = 8000000;
const MAX_VIDEO_BYTES = 100000000;

function sniff(bytes) {
  const b = bytes;
  if (b.length >= 8 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47
    && b[4] === 0x0d && b[5] === 0x0a && b[6] === 0x1a && b[7] === 0x0a) return "image/png";
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "image/jpeg";
  if (b.length >= 6 && b[0] === 0x47 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x38
    && (b[4] === 0x37 || b[4] === 0x39) && b[5] === 0x61) return "image/gif";
  if (b.length >= 12 && b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46
    && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) return "image/webp";
  if (b.length >= 12 && b[4] === 0x66 && b[5] === 0x74 && b[6] === 0x79 && b[7] === 0x70) {
    const brand = String.fromCharCode(b[8], b[9], b[10], b[11]);
    return brand === "qt  " ? "video/quicktime" : "video/mp4";
  }
  if (b.length >= 4 && b[0] === 0x1a && b[1] === 0x45 && b[2] === 0xdf && b[3] === 0xa3) return "video/webm";
  return "";
}

async function describeFile(file) {
  if (file.size > MAX_VIDEO_BYTES) return { problem: `${file.name} is too large.` };
  let head;
  try {
    head = new Uint8Array(await file.slice(0, 16).arrayBuffer());
  } catch {
    return { problem: `${file.name} couldn't be read.` };
  }
  const mime = sniff(head);
  if (!mime) {
    return { problem: `${file.name}: only pictures (png, jpg, gif, webp) and clips (mp4, webm, mov) can be attached.` };
  }
  if (mime.startsWith("image/") && file.size > MAX_IMAGE_BYTES) return { problem: `${file.name} is too large.` };
  return { mime };
}

async function objectUrl(url, mediaBlob) {
  const cached = blobUrls.get(url);
  if (cached) return cached;
  const blob = await mediaBlob(url);
  const created = URL.createObjectURL(blob);
  blobUrls.set(url, created);
  return created;
}

function attachPull(scroller, onRefresh) {
  const pull = el("div", { class: "pull", "aria-hidden": "true" });
  const label = el("span", { text: "Pull to refresh" });
  pull.append(label);
  scroller.prepend(pull);
  let startY = 0;
  let pulling = false;
  let dy = 0;
  let busy = false;

  function paint() {
    pull.style.height = `${dy}px`;
    label.textContent = busy ? "Refreshing" : dy > 64 ? "Release to refresh" : "Pull to refresh";
  }

  scroller.addEventListener("touchstart", (event) => {
    if (busy || scroller.scrollTop > 0) {
      pulling = false;
      return;
    }
    startY = event.touches[0].clientY;
    pulling = true;
  }, { passive: true });

  scroller.addEventListener("touchmove", (event) => {
    if (!pulling) return;
    if (scroller.scrollTop > 0) {
      pulling = false;
      dy = 0;
      paint();
      return;
    }
    const next = Math.max(0, Math.min(96, (event.touches[0].clientY - startY) * 0.45));
    if (next > 0 && event.cancelable) event.preventDefault();
    dy = next;
    paint();
  }, { passive: false });

  async function endPull() {
    if (!pulling && dy === 0) return;
    pulling = false;
    if (dy > 64 && !busy) {
      busy = true;
      dy = 48;
      paint();
      try {
        await onRefresh();
      } finally {
        busy = false;
        dy = 0;
        paint();
      }
      return;
    }
    dy = 0;
    paint();
  }

  scroller.addEventListener("touchend", endPull);
  scroller.addEventListener("touchcancel", endPull);

  scroller.addEventListener("pointerdown", (event) => {
    if (event.pointerType !== "mouse" || busy || scroller.scrollTop > 0) return;
    startY = event.clientY;
    pulling = true;
  });
  scroller.addEventListener("pointermove", (event) => {
    if (!pulling || event.pointerType !== "mouse") return;
    dy = Math.max(0, Math.min(96, (event.clientY - startY) * 0.45));
    paint();
  });
  scroller.addEventListener("pointerup", (event) => {
    if (event.pointerType === "mouse") endPull();
  });
}

function listHeader(title, action, { backToMore = false } = {}) {
  const header = el("header", { class: "header" });
  if (backToMore) {
    const back = el("a", { class: "icon-btn", href: "#/more", "aria-label": "Back to More" });
    back.innerHTML = icon("back");
    header.append(back);
  }
  const text = el("div", { class: "header-text" });
  text.append(el("p", { class: "eyebrow", text: "Waerhouse" }));
  text.append(el("h1", { text: title }));
  header.append(text);
  if (action) header.append(action);
  return header;
}

function headerLink(label, hash) {
  const link = el("a", { class: "icon-btn", href: hash, "aria-label": label });
  link.innerHTML = icon("plus");
  return link;
}

export function confirmChoice({ title, message, confirmLabel, onConfirm }) {
  const layer = el("div", { class: "confirm-layer" });
  const dialog = el("div", { class: "confirm", role: "alertdialog" });
  dialog.setAttribute("aria-modal", "true");
  dialog.setAttribute("aria-labelledby", "confirm-title");
  dialog.setAttribute("aria-describedby", "confirm-body");
  const heading = el("h2", { id: "confirm-title", text: title });
  const body = el("p", { id: "confirm-body", text: message });
  const error = el("p", { class: "form-error" });
  const cancel = el("button", { type: "button", class: "btn", text: "Cancel" });
  const ok = el("button", { type: "button", class: "btn danger", text: confirmLabel || "Delete" });
  const actions = el("div", { class: "confirm-actions" }, [cancel, ok]);
  dialog.append(heading, body, error, actions);
  layer.append(dialog);

  function close() {
    layer.remove();
    document.removeEventListener("keydown", onKey);
  }

  function onKey(event) {
    if (event.key === "Escape") close();
  }

  cancel.addEventListener("click", close);
  layer.addEventListener("click", (event) => {
    if (event.target === layer) close();
  });
  ok.addEventListener("click", async () => {
    ok.disabled = true;
    cancel.disabled = true;
    error.textContent = "";
    try {
      await onConfirm();
      close();
    } catch (err) {
      ok.disabled = false;
      cancel.disabled = false;
      error.textContent = err.detail || err.message || "Could not delete";
    }
  });
  document.addEventListener("keydown", onKey);
  document.body.append(layer);
  cancel.focus();
  return { close };
}

export function mountPair(parent, hooks) {
  const screen = el("section", { class: "screen pair" });
  const form = el("form", { class: "pair-form" });
  const server = el("input", {
    id: "pair-server",
    type: "url",
    autocomplete: "url",
    spellcheck: "false",
    required: true,
    value: state.serverUrl || location.origin,
  });
  const code = el("input", {
    id: "pair-code",
    inputmode: "numeric",
    maxlength: "6",
    autocomplete: "one-time-code",
    pattern: "[0-9]*",
    "aria-label": "Six digit pairing code",
  });
  const linked = new URLSearchParams(location.search).get("code") || "";
  if (/^\d{6}$/.test(linked)) code.value = linked;
  const device = el("input", {
    id: "device-name",
    type: "text",
    maxlength: "80",
    autocomplete: "nickname",
    placeholder: "Galaxy S26",
  });
  const cells = [];
  const cellRow = el("div", { class: "cells", "aria-hidden": "true" });
  for (let i = 0; i < 6; i += 1) {
    const cell = el("div", { class: "cell" });
    cells.push(cell);
    cellRow.append(cell);
  }
  const codeWrap = el("div", { class: "code" }, [code, cellRow]);
  const reach = el("p", { class: "reach", text: "Checking…" });
  const error = el("p", { class: "form-error" });
  const button = el("button", { class: "btn primary", type: "submit", text: "Pair this phone" });

  function paintCells() {
    const digits = code.value;
    const focused = document.activeElement === code;
    cells.forEach((cell, index) => {
      cell.textContent = digits[index] || "";
      const active = focused && (digits.length < 6 ? index === digits.length : index === 5);
      cell.classList.toggle("on", active);
    });
  }

  code.addEventListener("input", () => {
    code.value = code.value.replace(/\D/g, "").slice(0, 6);
    paintCells();
  });
  code.addEventListener("focus", paintCells);
  code.addEventListener("blur", paintCells);

  let healthTimer = 0;
  async function checkHealth() {
    const raw = server.value.trim();
    if (!raw) {
      reach.textContent = "Enter a server URL";
      reach.className = "reach";
      return;
    }
    reach.textContent = "Checking…";
    reach.className = "reach";
    try {
      const origin = normalizeServer(raw);
      const response = await fetch(`${origin}/api/v1/health`, { cache: "no-store" });
      if (!response.ok) throw new Error("unreachable");
      reach.textContent = "Server reachable";
      reach.className = "reach ok";
    } catch {
      reach.textContent = "Can't reach this server";
      reach.className = "reach bad";
    }
  }

  server.addEventListener("input", () => {
    clearTimeout(healthTimer);
    healthTimer = setTimeout(checkHealth, 300);
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    error.textContent = "";
    let origin;
    try {
      origin = normalizeServer(server.value);
    } catch (err) {
      error.textContent = err.message || "Check the server URL";
      return;
    }
    if (!/^\d{6}$/.test(code.value)) {
      error.textContent = "Enter the 6-digit code from the desktop app";
      code.focus();
      return;
    }
    button.disabled = true;
    button.textContent = "Pairing…";
    try {
      await hooks.onPair(origin, code.value, device.value.trim() || "Phone");
    } catch (err) {
      error.textContent = err.detail || err.message || "Pairing failed";
      button.disabled = false;
      button.textContent = "Pair this phone";
    }
  });

  const serverField = el("label", { class: "field" }, [
    el("span", { text: "Server" }),
    server,
  ]);
  const codeField = el("label", { class: "field" }, [
    el("span", { text: "Pairing code" }),
    codeWrap,
  ]);
  const nameField = el("label", { class: "field" }, [
    el("span", { text: "Name this phone" }),
    device,
  ]);
  form.append(serverField, reach, codeField, nameField, error, button);
  screen.append(
    logo(),
    el("p", { class: "eyebrow", text: "Pairing" }),
    el("h1", { text: "Waerhouse" }),
    el("p", { class: "lede", text: "Pair this phone with the desktop. The 6-digit code is under Settings → Mobile." }),
  );
  if (state.pairNotice) screen.append(el("p", { class: "note", text: state.pairNotice }));
  screen.append(form);
  parent.append(screen);
  paintCells();
  checkHealth();
  return {
    update() {},
    destroy() { clearTimeout(healthTimer); },
  };
}

function chatRow(chat) {
  const unread = displayUnread(chat);
  const button = el("button", { type: "button", class: unread ? "chat-row unread" : "chat-row" });
  const title = el("span", { class: "row-title" });
  title.append(el("strong", { text: chat.title || "Chat" }));
  title.append(el("span", { class: "kind", text: chat.kind === "room" ? "ROOM" : "DM" }));
  const dots = el("span", { class: "dots" });
  for (const agentId of chat.agent_ids || []) {
    const agent = state.agents.find((item) => item.id === agentId);
    const status = agent ? agent.status : "offline";
    dots.append(el("span", {
      class: `dot ${status}`,
      title: `${agent ? agent.name : "Agent"} ${statusLabel(status).toLowerCase()}`,
    }));
  }
  title.append(dots);
  const preview = previewText(chat.last_message);
  button.append(
    title,
    el("span", { class: "row-time", text: formatTime(chat.updated_at || chat.last_message?.ts) }),
    el("span", { class: "preview", text: preview }),
  );
  if (unread > 0) {
    button.append(el("span", { class: "badge", text: unread > 99 ? "99+" : String(unread) }));
  }
  button.append(el("span", {
    class: "sr",
    text: `${unread ? `${unread} unread` : "no unread"}`,
  }));
  button.addEventListener("click", () => {
    location.hash = `#/chat/${encodeURIComponent(chat.id)}`;
  });
  return button;
}

function renderList(list, mode) {
  list.replaceChildren();
  if (!state.loadedLists) {
    list.append(el("p", { class: "empty", text: mode === "agents" ? "Loading agents…" : "Loading chats…" }));
    return;
  }
  if (state.listError) {
    list.append(el("p", { class: "empty", text: state.listError }));
    return;
  }
  if (mode === "agents") {
    if (!state.agents.length) {
      list.append(el("p", { class: "empty", text: "No agents yet." }));
      return;
    }
    for (const agent of state.agents) list.append(agentRow(agent));
    return;
  }
  if (!state.chats.length) {
    list.append(el("p", { class: "empty", text: "No chats yet." }));
    return;
  }
  for (const chat of state.chats) list.append(chatRow(chat));
}

function agentRow(agent) {
  const row = el("button", { type: "button", class: "agent-row" });
  row.append(avatarNode(agent));
  const body = el("div");
  body.append(el("div", { class: "agent-name", text: agent.name || "Agent" }));
  if (agent.model) body.append(el("div", { class: "agent-model", text: agent.model }));
  const status = agent.status || "offline";
  body.append(el("div", { class: "agent-status" }, [
    el("span", { class: `dot ${status}` }),
    el("span", { text: statusLabel(status) }),
  ]));
  row.append(body);
  row.addEventListener("click", () => {
    location.hash = `#/agents/${encodeURIComponent(agent.id)}`;
  });
  return row;
}

function avatarNode(agent) {
  const wrap = el("div", { class: "avatar", "aria-hidden": "true" });
  const url = agent.avatar_url;
  if (!url) {
    wrap.textContent = initials(agent.name);
    return wrap;
  }
  const img = el("img", { alt: "" });
  wrap.append(img);
  if (isAuthedMedia(url)) {
    objectUrl(url, (path) => fetchMedia(path)).then((src) => {
      if (img.isConnected) img.src = src;
    }).catch(() => {
      wrap.textContent = initials(agent.name);
    });
  } else if (/^https?:\/\//i.test(url)) {
    img.src = url;
  } else {
    wrap.textContent = initials(agent.name);
  }
  return wrap;
}

async function fetchMedia(url) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const absolute = new URL(url, `${state.serverUrl}/`).toString();
  const response = await fetch(absolute, { headers, cache: "no-store" });
  if (!response.ok) throw new Error("avatar");
  return response.blob();
}

function mountScrollList(parent, title, mode, hooks, action, opts = {}) {
  const screen = el("section", { class: "screen" });
  const scroller = el("div", { class: "scroller" });
  const list = el("div", { class: "list" });
  scroller.append(list);
  attachPull(scroller, hooks.onRefresh);
  screen.append(listHeader(title, action, opts), scroller);
  parent.append(screen);
  const update = () => {
    const top = scroller.scrollTop;
    renderList(list, mode);
    scroller.scrollTop = top;
  };
  update();
  return { update, destroy() {} };
}

export function mountChats(parent, hooks) {
  return mountScrollList(parent, "Chats", "chats", hooks, headerLink("New chat", "#/chats/new"));
}

export function mountAgents(parent, hooks) {
  return mountScrollList(parent, "Agents", "agents", hooks, headerLink("New agent", "#/agents/new"), { backToMore: true });
}

export function mountSettings(parent, hooks) {
  const screen = el("section", { class: "screen settings" });
  const name = el("div", { class: "set-value" });
  const deviceId = el("div", { class: "set-dim" });
  const version = el("div", { class: "set-value" });
  const connection = el("div", { class: "set-value" });
  const input = el("input", {
    id: "settings-server",
    type: "url",
    autocomplete: "url",
    spellcheck: "false",
    value: state.serverUrl,
  });
  const note = el("p", { class: "note" });
  const save = el("button", { type: "button", class: "btn primary", text: "Save server" });
  const unpair = el("button", { type: "button", class: "btn danger", text: "Unpair this phone" });
  let armed = false;
  let armTimer = 0;

  save.addEventListener("click", async () => {
    note.textContent = "";
    save.disabled = true;
    try {
      await hooks.onSaveServer(input.value);
      note.textContent = "Saved";
    } catch (error) {
      note.textContent = error.message || "Could not save";
    } finally {
      save.disabled = false;
    }
  });

  unpair.addEventListener("click", () => {
    if (!armed) {
      armed = true;
      unpair.textContent = "Tap again to unpair";
      armTimer = setTimeout(() => {
        armed = false;
        unpair.textContent = "Unpair this phone";
      }, 3000);
      return;
    }
    clearTimeout(armTimer);
    hooks.onUnpair();
  });

  function fill() {
    name.textContent = (state.me && state.me.device_name) || state.deviceName || "This phone";
    deviceId.textContent = (state.me && state.me.device_id) || state.deviceId || "";
    const connectionLabel = {
      connecting: "Connecting",
      reconnecting: "Reconnecting",
      offline: "Offline",
      open: "Connected",
    };
    version.textContent = state.serverVersion || "—";
    connection.textContent = connectionLabel[state.connection] || "Offline";
    if (document.activeElement !== input) input.value = state.serverUrl;
  }

  screen.append(
    listHeader("Settings", null, { backToMore: true }),
    el("div", { class: "set-block" }, [el("div", { class: "set-label", text: "This phone" }), name, deviceId]),
    el("div", { class: "set-block" }, [el("div", { class: "set-label", text: "Connection" }), connection]),
    el("div", { class: "set-block" }, [el("div", { class: "set-label", text: "Server version" }), version]),
    el("div", { class: "set-block" }, [
      el("label", { class: "field", for: "settings-server" }, [el("span", { text: "Server" }), input]),
      save,
      note,
    ]),
    el("div", { class: "actions" }, [unpair]),
  );
  parent.append(screen);
  fill();
  return {
    update: fill,
    destroy() { clearTimeout(armTimer); },
  };
}

const USED_TOOLS = /^used \d+ tools?$/;

function clockTime(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", second: "2-digit" }).format(date);
}

function prettyArgs(text) {
  const raw = String(text || "");
  if (!raw) return "";
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
}

function callStatus(call) {
  if (call.declined) return "declined";
  const status = String(call.status || "ok");
  return status || "ok";
}

const _VIDEO_EXT_RE = /.(mp4|webm|mov|mkv|avi|m4v)$/i;
const _AUDIO_EXT_RE = /.(mp3|wav|ogg|m4a|flac)$/i;
const _IMAGE_EXT_RE = /.(jpe?g|png|webp|gif)$/i;

function authedMediaUrl(url) {
  const raw = String(url || "");
  if (!raw) return "";
  const base = (state.serverUrl || "").replace(/\/+$/, "");
  const full = /^https?:\/\//i.test(raw) || raw.startsWith("blob:") || raw.startsWith("data:") ? raw : `${base}${raw}`;
  if (!state.token || full.startsWith("blob:") || full.startsWith("data:") || /[?&]token=/.test(full)) return full;
  const sep = full.includes("?") ? "&" : "?";
  return `${full}${sep}token=${encodeURIComponent(state.token)}`;
}

function mediaCategory(item) {
  const k = String((item && item.kind) || "").toLowerCase();
  const mime = String((item && item.mime) || "").toLowerCase();
  const name = String((item && item.name) || "");
  if (k === "video" || k === "clip" || k === "render" || mime.startsWith("video/") || _VIDEO_EXT_RE.test(name)) return "video";
  if (k === "audio" || mime.startsWith("audio/") || _AUDIO_EXT_RE.test(name)) return "audio";
  if (k === "image" || k === "sheet" || mime.startsWith("image/") || _IMAGE_EXT_RE.test(name)) return "image";
  return "file";
}

function fmtMediaSize(bytes) {
  const n = Number(bytes || 0);
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return n ? `${n} B` : "";
}

function openMediaViewer(item) {
  const overlay = el("div", { class: "mediaview", role: "dialog", "aria-modal": "true", "aria-label": item.name || "Media preview" });
  const closeBtn = el("button", { type: "button", class: "icon-btn mediaview-close", "aria-label": "Close preview", text: "×" });
  const titleEl = el("h2", { class: "mediaview-title", text: item.name || "Media" });
  const subParts = [];
  if (item.speaker_name) subParts.push(item.speaker_name);
  const sz = fmtMediaSize(item.size_bytes);
  if (sz) subParts.push(sz);
  const subEl = el("p", { class: "mediaview-sub", text: subParts.join(" · ") });
  const head = el("header", { class: "mediaview-head" }, [
    closeBtn,
    el("div", { class: "mediaview-heading" }, [titleEl, subEl]),
  ]);

  const stage = el("div", { class: "mediaview-stage" });
  const src = authedMediaUrl(item.url);
  const cat = mediaCategory(item);
  let node;
  if (cat === "video") {
    node = el("video", {
      class: "mediaview-el",
      src,
      controls: true,
      playsinline: true,
      preload: "metadata",
    });
    node.setAttribute("playsinline", "");
    if (item.thumb_url) node.setAttribute("poster", authedMediaUrl(item.thumb_url));
  } else if (cat === "audio") {
    node = el("audio", { class: "mediaview-el", src, controls: true, preload: "metadata" });
  } else {
    node = el("img", { class: "mediaview-el", src, alt: item.name || "Image" });
  }
  stage.append(node);
  overlay.append(head, stage);

  const dismiss = () => {
    for (const m of overlay.querySelectorAll("video, audio")) {
      try { m.pause(); m.removeAttribute("src"); m.load(); } catch {}
    }
    document.removeEventListener("keydown", onKey, true);
    overlay.remove();
  };
  const onKey = (ev) => {
    if (ev.key === "Escape") {
      ev.stopPropagation();
      dismiss();
    }
  };
  closeBtn.addEventListener("click", dismiss);
  overlay.addEventListener("click", (ev) => { if (ev.target === overlay || ev.target === stage) dismiss(); });
  document.addEventListener("keydown", onKey, true);
  document.body.append(overlay);
  closeBtn.focus();
}

function openSharedMediaSheet({ chatId, load }) {
  const sheet = el("div", { class: "sharedmedia", role: "dialog", "aria-modal": "true", "aria-label": "Shared media" });
  const close = el("button", { type: "button", class: "icon-btn sharedmedia-close", "aria-label": "Close shared media", text: "×" });
  const heading = el("h2", { class: "toolview-title", text: "Shared media" });
  const sub = el("p", { class: "toolview-sub", text: "Loading…" });
  const refresh = el("button", { type: "button", class: "text-btn toolview-refresh", text: "Refresh" });
  const head = el("header", { class: "toolview-head" }, [
    close,
    el("div", { class: "toolview-heading" }, [heading, sub]),
    refresh,
  ]);
  const body = el("div", { class: "sharedmedia-body" });
  sheet.append(head, body);

  const dismiss = () => {
    document.removeEventListener("keydown", onKey, true);
    sheet.remove();
  };
  const onKey = (ev) => {
    if (ev.key === "Escape") {
      ev.stopPropagation();
      dismiss();
    }
  };
  close.addEventListener("click", dismiss);
  document.addEventListener("keydown", onKey, true);
  document.body.append(sheet);

  async function paint() {
    refresh.disabled = true;
    try {
      const data = await load(chatId);
      const items = (data && data.items) || [];
      sub.textContent = items.length ? `${items.length} item${items.length === 1 ? "" : "s"}` : "No media shared in this chat yet";
      body.replaceChildren();
      if (!items.length) {
        body.append(el("p", { class: "empty", text: "Images, videos, and audio posted in this chat or rendered for it will appear here." }));
        return;
      }
      const grid = el("div", { class: "sharedmedia-grid" });
      for (const item of items) {
        const cat = mediaCategory(item);
        const card = el("button", { type: "button", class: "sharedmedia-card", "aria-label": `Open ${item.name || "media"}` });
        const thumb = el("div", { class: "sharedmedia-thumb" });
        if (item.thumb_url) {
          const img = el("img", { src: authedMediaUrl(item.thumb_url), alt: item.name || "", loading: "lazy" });
          thumb.append(img);
        } else if (cat === "video") {
          const vid = el("video", { src: `${authedMediaUrl(item.url)}#t=0.1`, muted: true, playsinline: true, preload: "metadata" });
          vid.muted = true;
          vid.setAttribute("playsinline", "");
          thumb.append(vid);
        } else if (cat === "audio") {
          thumb.append(el("span", { class: "sharedmedia-audio-badge", text: "AUDIO" }));
        } else {
          thumb.append(el("img", { src: authedMediaUrl(item.url), alt: item.name || "", loading: "lazy" }));
        }
        thumb.append(el("span", { class: "sharedmedia-kind", text: cat.toUpperCase() }));
        card.append(
          thumb,
          el("div", { class: "sharedmedia-name", text: item.name || item.id }),
          el("div", { class: "sharedmedia-meta", text: [item.speaker_name, fmtMediaSize(item.size_bytes)].filter(Boolean).join(" · ") }),
        );
        card.addEventListener("click", () => openMediaViewer(item));
        grid.append(card);
      }
      body.append(grid);
    } catch {
      sub.textContent = "Could not load shared media";
      body.replaceChildren(el("p", { class: "empty", text: "Could not load shared media." }));
    } finally {
      refresh.disabled = false;
    }
  }
  refresh.addEventListener("click", paint);
  paint();
  close.focus();
}

// Full-screen sheet listing every tool call of one run, in order.
function openToolViewer({ chatId, runId, title, load }) {
  const sheet = el("div", { class: "toolview", role: "dialog", "aria-modal": "true", "aria-label": "Tool calls" });
  const close = el("button", { type: "button", class: "icon-btn toolview-close", "aria-label": "Close tool calls" });
  close.textContent = "✕";
  const heading = el("h2", { class: "toolview-title", text: title || "Tool calls" });
  const sub = el("p", { class: "toolview-sub", text: "Loading…" });
  const refresh = el("button", { type: "button", class: "text-btn toolview-refresh", text: "Refresh" });
  const head = el("header", { class: "toolview-head" }, [
    close,
    el("div", { class: "toolview-heading" }, [heading, sub]),
    refresh,
  ]);
  const list = el("div", { class: "toolview-list" });
  sheet.append(head, list);
  let timer = null;
  let closed = false;
  const expanded = new Set();

  function shut() {
    closed = true;
    clearTimeout(timer);
    document.removeEventListener("keydown", onKey);
    sheet.remove();
  }
  function onKey(event) {
    if (event.key === "Escape") shut();
  }
  close.addEventListener("click", shut);
  document.addEventListener("keydown", onKey);

  function block(label, text, key, limit) {
    const wrap = el("div", { class: "toolview-block" });
    wrap.append(el("div", { class: "toolview-label", text: label }));
    const pre = el("pre", { class: "toolview-pre" });
    const full = String(text || "");
    const long = full.length > limit;
    const open = expanded.has(key);
    pre.textContent = long && !open ? `${full.slice(0, limit)}…` : full;
    wrap.append(pre);
    if (long) {
      const more = el("button", { type: "button", class: "text-btn toolview-more", text: open ? "Show less" : `Show all (${full.length} chars)` });
      more.addEventListener("click", () => {
        if (open) expanded.delete(key);
        else expanded.add(key);
        const top = list.scrollTop;
        render(last);
        list.scrollTop = top;
      });
      wrap.append(more);
    }
    return wrap;
  }

  let last = null;
  function render(data) {
    last = data;
    list.replaceChildren();
    const calls = (data && data.calls) || [];
    const errors = calls.filter((call) => callStatus(call) !== "ok").length;
    const who = data && data.agent_name ? `${data.agent_name} · ` : "";
    sub.textContent = `${who}${calls.length} tool call${calls.length === 1 ? "" : "s"}${errors ? ` · ${errors} failed` : ""}`;
    if (data && data.source === "audit") {
      list.append(el("p", { class: "note toolview-note", text: "This run happened before tool details were saved. Only the tool names, status and times are available." }));
    }
    if (!calls.length) {
      list.append(el("p", { class: "empty", text: "No tool calls recorded for this run yet." }));
      return;
    }
    calls.forEach((call, index) => {
      const status = callStatus(call);
      const card = el("article", { class: `toolview-call${status !== "ok" ? " bad" : ""}` });
      const top = el("div", { class: "toolview-call-head" }, [
        el("span", { class: "toolview-n", text: `#${call.n || index + 1}` }),
        el("span", { class: "toolview-name", text: call.name || "tool" }),
        el("span", { class: `toolview-status ${status === "ok" ? "ok" : "bad"}`, text: status }),
      ]);
      const when = [clockTime(call.ts), call.duration_ms ? `${call.duration_ms} ms` : ""].filter(Boolean).join(" · ");
      if (when) top.append(el("span", { class: "toolview-time", text: when }));
      card.append(top);
      const key = `${call.n || index}`;
      if (call.arguments) card.append(block("Arguments", prettyArgs(call.arguments), `${key}:a`, 400));
      if (call.result) card.append(block("Result", call.result, `${key}:r`, 300));
      else if (call.details_saved === false) card.append(el("div", { class: "toolview-missing", text: "Arguments and result were not saved." }));
      list.append(card);
    });
  }

  async function loadOnce(follow) {
    try {
      const data = await load(chatId, runId);
      if (closed) return;
      render(data);
    } catch (error) {
      if (closed) return;
      sub.textContent = "Could not load tool calls";
      list.replaceChildren(el("p", { class: "empty", text: String((error && error.message) || error) }));
    }
    if (follow && !closed) timer = setTimeout(() => loadOnce(true), 3000);
  }
  refresh.addEventListener("click", () => {
    clearTimeout(timer);
    loadOnce(Boolean(runId === "latest"));
  });
  document.body.append(sheet);
  close.focus();
  loadOnce(runId === "latest");
  return { close: shut };
}

export function mountChat(parent, hooks) {
  const id = hooks.chatId;
  const screen = el("section", { class: "screen chat-screen" });
  const back = el("button", { type: "button", class: "icon-btn", "aria-label": "Back" });
  back.innerHTML = icon("back");
  back.addEventListener("click", () => hooks.onBack());
  const kind = el("p", { class: "eyebrow" });
  const title = el("h1");
  const dots = el("span", { class: "dots" });
  const statusText = el("span");
  const heading = el("div", { class: "chat-heading" }, [
    kind,
    title,
    el("div", { class: "status-line" }, [dots, statusText]),
  ]);
  const room = el("button", { type: "button", class: "icon-btn", "aria-label": "Room" });
  room.innerHTML = icon("room");
  room.hidden = true;
  room.addEventListener("click", () => {
    location.hash = `#/chat/${encodeURIComponent(id)}/room`;
  });
  // Delete lives inside the ... menu (away from Members and Tools) and still asks to confirm.
  const more = el("button", { type: "button", class: "icon-btn chat-more", "aria-label": "Chat options", "aria-haspopup": "menu", "aria-expanded": "false" });
  more.textContent = "⋯";
  more.hidden = true;
  let menuLayer = null;
  const closeMenu = () => {
    if (!menuLayer) return;
    menuLayer.remove();
    menuLayer = null;
    more.setAttribute("aria-expanded", "false");
    document.removeEventListener("keydown", menuKey, true);
  };
  const menuKey = (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      closeMenu();
      more.focus();
    }
  };
  const askDelete = () => {
    const chat = state.chats.find((item) => item.id === id);
    const name = chat && chat.title ? chat.title : "chat";
    const room = chat && chat.kind === "room";
    confirmChoice({
      title: room ? "Delete room" : "Delete chat",
      message: `Delete ${room ? "room" : "chat"} ${name} and its messages?`,
      confirmLabel: room ? "Delete room" : "Delete chat",
      onConfirm: () => hooks.onDelete(),
    });
  };
  more.addEventListener("click", () => {
    if (menuLayer) {
      closeMenu();
      return;
    }
    const chat = state.chats.find((item) => item.id === id);
    const room = chat && chat.kind === "room";
    menuLayer = el("div", { class: "chat-menu-layer" });
    const menu = el("div", { class: "chat-menu", role: "menu", "aria-label": "Chat options" });
    const del = el("button", { type: "button", class: "chat-menu-item danger", role: "menuitem" });
    del.innerHTML = icon("trash");
    del.append(el("span", { text: room ? "Delete room" : "Delete chat" }));
    del.addEventListener("click", () => {
      closeMenu();
      askDelete();
    });
    menu.append(del);
    const rect = more.getBoundingClientRect();
    menu.style.top = `${Math.round(rect.bottom + 6)}px`;
    menu.style.right = `${Math.round(Math.max(8, window.innerWidth - rect.right))}px`;
    menuLayer.append(menu);
    menuLayer.addEventListener("click", (event) => {
      if (event.target === menuLayer) closeMenu();
    });
    document.body.append(menuLayer);
    document.addEventListener("keydown", menuKey, true);
    more.setAttribute("aria-expanded", "true");
    del.focus();
  });
  const remove = more;
  const stop = el("button", { type: "button", class: "stop", text: "Stop" });
  stop.setAttribute("aria-label", "Stop reply");
  stop.hidden = true;
  stop.addEventListener("click", () => hooks.onStop());
  const mediaBtn = el("button", { type: "button", class: "icon-btn chat-media-btn", "aria-label": "Shared media", title: "Shared media" });
  mediaBtn.innerHTML = icon("gallery");
  mediaBtn.addEventListener("click", () => {
    if (hooks.loadChatMedia) openSharedMediaSheet({ chatId: id, load: hooks.loadChatMedia });
  });
  const toolsBtn = el("button", { type: "button", class: "icon-btn chat-tools-btn", "aria-label": "Tool calls", title: "Tool calls" });
  toolsBtn.innerHTML = icon("tools");
  toolsBtn.addEventListener("click", () => {
    if (hooks.loadToolCalls) {
      openToolViewer({
        chatId: id,
        runId: "all",
        title: "Tool calls",
        load: hooks.loadToolCalls,
      });
    }
  });
  const header = el("header", { class: "chat-header" }, [back, heading, room, mediaBtn, toolsBtn, stop, more]);
  const live = el("div", { class: "sr", "aria-live": "polite" });
  const transcript = el("div", { class: "transcript" });
  const inner = el("div", { class: "transcript-inner" });
  const sentinel = el("div", { class: "sentinel" });
  const older = el("div", { class: "older" });
  transcript.append(inner);
  const textarea = el("textarea", {
    rows: "1",
    maxlength: "16000",
    placeholder: "Message",
    "aria-label": "Message",
  });
  const send = el("button", { type: "submit", class: "send", "aria-label": "Send" });
  send.innerHTML = icon("send");
  send.disabled = true;
  const attach = el("button", { type: "button", class: "icon-btn clip", "aria-label": "Attach files" });
  attach.innerHTML = icon("clip");
  const mentionBtn = el("button", { type: "button", class: "icon-btn mention-btn", "aria-label": "Mention agent", text: "@" });
  mentionBtn.hidden = true;
  const mentionPopup = el("div", { class: "mention-popup", role: "listbox", "aria-label": "Mention agent" });
  mentionPopup.hidden = true;
  const fileInput = el("input", {
    type: "file",
    class: "file-input",
    accept: FILE_ACCEPT,
    multiple: true,
    tabindex: "-1",
    "aria-hidden": "true",
  });
  const pendingFiles = el("div", { class: "pending-files" });
  pendingFiles.hidden = true;
  const composer = el("form", { class: "composer" }, [mentionPopup, pendingFiles, attach, mentionBtn, textarea, send, fileInput]);
  screen.append(header, live, transcript, composer);
  parent.append(screen);

  let pinned = true;
  let ready = false;
  const staged = [];

  function refreshSend() {
    send.disabled = !textarea.value.trim() && staged.length === 0;
  }

  async function stageFiles(picked) {
    const problems = [];
    for (const file of picked) {
      if (staged.length >= MAX_ATTACHMENTS) {
        problems.push(`At most ${MAX_ATTACHMENTS} attachments per message.`);
        break;
      }
      const described = await describeFile(file);
      if (described.problem) {
        problems.push(described.problem);
        continue;
      }
      const kind = described.mime.startsWith("image/") ? "image" : "file";
      staged.push({
        file,
        kind,
        name: file.name || (kind === "image" ? "Image" : "File"),
        mime: described.mime,
        preview: kind === "image" ? URL.createObjectURL(file) : "",
      });
    }
    return problems;
  }

  function renderStaged() {
    pendingFiles.replaceChildren();
    pendingFiles.hidden = staged.length === 0;
    staged.forEach((item, index) => {
      const chip = el("div", { class: "pending-chip" });
      if (item.kind === "image" && item.preview) {
        chip.append(el("img", { alt: "", src: item.preview }));
      }
      chip.append(el("span", { class: "name", text: item.name || "File" }));
      const remove = el("button", { type: "button", class: "icon-btn chip-x", "aria-label": `Remove ${item.name || "file"}` });
      remove.textContent = "\u00d7";
      remove.addEventListener("click", () => {
        const [gone] = staged.splice(index, 1);
        if (gone && gone.preview) URL.revokeObjectURL(gone.preview);
        renderStaged();
        refreshSend();
      });
      chip.append(remove);
      pendingFiles.append(chip);
    });
  }

  function isNearBottom() {
    return transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 120;
  }

  function stickIfPinned() {
    if (pinned) transcript.scrollTop = transcript.scrollHeight;
  }

  function grow() {
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(140, textarea.scrollHeight)}px`;
    refreshSend();
  }

  let mentionMatches = [];
  let mentionIndex = 0;

  function roomMentionCandidates() {
    const chat = state.chats.find((item) => item.id === id);
    if (!chat || chat.kind !== "room") return [];
    const seen = new Set();
    const out = [];
    for (const agentId of chat.agent_ids || []) {
      const agent = state.agents.find((item) => item.id === agentId);
      const name = agent && agent.name ? String(agent.name).trim() : "";
      if (!name || seen.has(name.toLowerCase())) continue;
      seen.add(name.toLowerCase());
      out.push({ name, status: agent.status || "idle", isAll: false });
    }
    if (out.length) out.push({ name: "all", status: "", isAll: true });
    return out;
  }

  function findMentionSpan() {
    const value = textarea.value;
    const pos = typeof textarea.selectionStart === "number" ? textarea.selectionStart : value.length;
    const chunk = value.slice(0, pos);
    const at = chunk.lastIndexOf("@");
    if (at < 0) return null;
    if (at > 0 && !/\s/.test(chunk[at - 1])) return null;
    const query = chunk.slice(at + 1);
    if (/[\r\n]/.test(query)) return null;
    return { at, pos, query };
  }

  function closeMentions() {
    mentionMatches = [];
    mentionIndex = 0;
    mentionPopup.hidden = true;
    mentionPopup.replaceChildren();
  }

  function acceptMention(candidate) {
    if (!candidate) return;
    const span = findMentionSpan();
    const value = textarea.value;
    const inserted = `@${candidate.name} `;
    let nextPos;
    if (span) {
      textarea.value = value.slice(0, span.at) + inserted + value.slice(span.pos);
      nextPos = span.at + inserted.length;
    } else {
      const pos = typeof textarea.selectionStart === "number" ? textarea.selectionStart : value.length;
      const prefix = pos > 0 && !/\s/.test(value[pos - 1]) ? " " : "";
      textarea.value = value.slice(0, pos) + prefix + inserted + value.slice(pos);
      nextPos = pos + prefix.length + inserted.length;
    }
    closeMentions();
    grow();
    textarea.focus();
    try {
      textarea.setSelectionRange(nextPos, nextPos);
    } catch (_err) {
      // ignore selection errors on unfocused inputs
    }
  }

  function renderMentions() {
    if (!mentionMatches.length) {
      closeMentions();
      return;
    }
    mentionPopup.replaceChildren();
    mentionMatches.forEach((cand, idx) => {
      const item = el("button", {
        type: "button",
        class: `mention-item${idx === mentionIndex ? " active" : ""}`,
        role: "option",
        "aria-selected": idx === mentionIndex ? "true" : "false",
      });
      if (cand.isAll) {
        item.append(el("span", { class: "mention-badge", text: "@" }));
        item.append(el("span", { class: "mention-name", text: "@all" }));
        item.append(el("span", { class: "mention-hint", text: "Everyone in room" }));
      } else {
        item.append(el("span", { class: `dot ${cand.status || "idle"}` }));
        item.append(el("span", { class: "mention-name", text: `@${cand.name}` }));
      }
      item.addEventListener("pointerdown", (event) => event.preventDefault());
      item.addEventListener("mousedown", (event) => event.preventDefault());
      item.addEventListener("click", () => acceptMention(cand));
      mentionPopup.append(item);
    });
    mentionPopup.hidden = false;
  }

  function updateMentions() {
    const candidates = roomMentionCandidates();
    if (!candidates.length) {
      closeMentions();
      return;
    }
    const span = findMentionSpan();
    if (!span) {
      closeMentions();
      return;
    }
    const low = span.query.toLowerCase();
    const starts = [];
    const contains = [];
    for (const cand of candidates) {
      const nameLow = cand.name.toLowerCase();
      if (!low || nameLow.startsWith(low)) starts.push(cand);
      else if (nameLow.includes(low)) contains.push(cand);
    }
    if (/\s/.test(low) && !starts.length) {
      closeMentions();
      return;
    }
    mentionMatches = [...starts, ...contains];
    if (!mentionMatches.length) {
      closeMentions();
      return;
    }
    if (mentionIndex >= mentionMatches.length) mentionIndex = 0;
    renderMentions();
  }

  mentionBtn.addEventListener("pointerdown", (event) => event.preventDefault());
  mentionBtn.addEventListener("mousedown", (event) => event.preventDefault());
  mentionBtn.addEventListener("click", () => {
    const span = findMentionSpan();
    if (!span) {
      const value = textarea.value;
      const pos = typeof textarea.selectionStart === "number" ? textarea.selectionStart : value.length;
      const prefix = pos > 0 && !/\s/.test(value[pos - 1]) ? " " : "";
      textarea.value = value.slice(0, pos) + prefix + "@" + value.slice(pos);
      const nextPos = pos + prefix.length + 1;
      grow();
      textarea.focus();
      try {
        textarea.setSelectionRange(nextPos, nextPos);
      } catch (_err) {
        // ignore
      }
    } else {
      textarea.focus();
    }
    updateMentions();
  });

  textarea.addEventListener("input", () => {
    grow();
    updateMentions();
  });
  textarea.addEventListener("click", updateMentions);
  textarea.addEventListener("keyup", (event) => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === "Home" || event.key === "End") {
      updateMentions();
    }
  });
  textarea.addEventListener("keydown", (event) => {
    if (mentionPopup.hidden || !mentionMatches.length) return;
    if (event.key === "Escape") {
      event.preventDefault();
      closeMentions();
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      mentionIndex = (mentionIndex - 1 + mentionMatches.length) % mentionMatches.length;
      renderMentions();
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      mentionIndex = (mentionIndex + 1) % mentionMatches.length;
      renderMentions();
      return;
    }
    if (event.key === "Enter" || event.key === "Tab") {
      event.preventDefault();
      acceptMention(mentionMatches[mentionIndex] || mentionMatches[0]);
    }
  });
  textarea.addEventListener("focus", () => {
    requestAnimationFrame(() => stickIfPinned());
  });
  textarea.addEventListener("blur", () => {
    setTimeout(() => {
      if (document.activeElement !== textarea) closeMentions();
    }, 120);
  });
  attach.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const picked = [...(fileInput.files || [])];
    fileInput.value = "";
    if (!picked.length) return;
    stageFiles(picked).then((problems) => {
      if (problems.length) toast(problems[0]);
      renderStaged();
      refreshSend();
    });
  });
  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    closeMentions();
    const text = textarea.value.trim();
    if (!text && !staged.length) return;
    const files = staged.map((item) => item.file);
    const attachments = staged.map((item) => ({
      kind: item.kind,
      name: item.name,
      url: item.preview || "",
    }));
    staged.length = 0;
    pendingFiles.replaceChildren();
    pendingFiles.hidden = true;
    textarea.value = "";
    grow();
    pinned = true;
    hooks.onSend({ text, files, attachments });
  });

  function messageNode(message) {
    const who = message.author && message.author.kind ? message.author.kind : "agent";
    const row = el("article", {
      class: `msg ${who}${message.status === "streaming" ? " streaming" : ""}${message.pending ? " pending" : ""}${message.failed ? " failed" : ""}`,
      "data-mid": message.id,
    });
    if (who === "agent") row.append(el("div", { class: "who", text: authorName(message.author) }));
    const bubble = el("div", { class: "bubble", "data-bar": who === "agent" ? barIndex(message.author && message.author.id) : "user" });
    const body = el("div", { class: "bubble-body" });
    if (who === "system") body.textContent = message.text || "";
    const toolRun = who === "system" && (message.tools && message.tools.run_id
      ? message.tools.run_id
      : "");
    if (toolRun && hooks.loadToolCalls) {
      // "used N tools": tap to open every tool call of that run.
      bubble.classList.add("tools-row");
      bubble.setAttribute("role", "button");
      bubble.setAttribute("tabindex", "0");
      bubble.setAttribute("aria-label", `${message.text || "Tools"}. Open tool calls`);
      body.textContent = "";
      body.append(el("span", { text: message.text || "" }), el("span", { class: "tools-row-hint", text: "View" }));
      const openIt = () => openToolViewer({
        chatId: id,
        runId: toolRun,
        title: `${message.text || "Tool calls"}`,
        load: hooks.loadToolCalls,
      });
      bubble.addEventListener("click", openIt);
      bubble.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openIt();
        }
      });
    }
    else {
      body.innerHTML = renderMarkdown(message.text || "");
      if (message.status === "streaming") body.append(el("span", { class: "caret", "aria-hidden": "true" }));
    }
    if (message.text || message.status === "streaming" || who === "system") bubble.append(body);
    if (message.attachments && message.attachments.length && who !== "system") {
      const atts = el("div", { class: "atts" });
      for (const att of message.attachments) atts.append(attachmentNode(att));
      bubble.append(atts);
    }
    if (message.status === "error" && message.errorDetail) {
      bubble.append(el("div", { class: "msg-error", text: String(message.errorDetail) }));
    }
    row.append(bubble);
    const meta = el("div", { class: "meta-line" });
    if (message.pending) meta.textContent = "Sending";
    else if (message.failed) {
      meta.append(el("span", { text: message.errorDetail || "Not sent" }));
      const retry = el("button", { type: "button", class: "text-btn", text: "Retry" });
      retry.addEventListener("click", () => hooks.onRetry(message));
      meta.append(retry);
    } else meta.textContent = formatTime(message.ts);
    row.append(meta);
    return row;
  }

  function attachmentNode(att) {
    if (!att) return el("span");
    const cat = mediaCategory(att);
    if (cat === "image" && att.url) {
      const img = el("img", { class: "attach-img", alt: att.name || "Image" });
      img.style.cursor = "pointer";
      img.addEventListener("load", stickIfPinned);
      img.addEventListener("click", () => openMediaViewer(att));
      if (isAuthedMedia(att.url)) {
        img.src = authedMediaUrl(att.url);
      } else {
        img.src = att.url;
      }
      return img;
    }
    if (cat === "video" && att.url) {
      const wrap = el("div", { class: "attach-video-wrap" });
      const vid = el("video", {
        class: "attach-video",
        src: authedMediaUrl(att.url),
        controls: true,
        playsinline: true,
        preload: "metadata",
      });
      vid.setAttribute("playsinline", "");
      vid.addEventListener("loadedmetadata", stickIfPinned);
      const bar = el("div", { class: "attach-video-bar" }, [
        el("span", { class: "attach-video-name", text: att.name || "Video" }),
        el("button", { type: "button", class: "text-btn attach-video-open", text: "Expand", onClick: () => openMediaViewer(att) }),
      ]);
      wrap.append(vid, bar);
      return wrap;
    }
    if (cat === "audio" && att.url) {
      const aud = el("audio", {
        class: "attach-audio",
        src: authedMediaUrl(att.url),
        controls: true,
        preload: "metadata",
      });
      return aud;
    }
    const button = el("button", { type: "button", class: "file-chip", text: att.name || "File" });
    if (att.url) button.addEventListener("click", () => hooks.onFile(att));
    else button.disabled = true;
    return button;
  }

  function updateHeader() {
    const chat = state.chats.find((item) => item.id === id);
    title.textContent = chat && chat.title ? chat.title : "Chat";
    kind.textContent = chat && chat.kind === "room" ? "Room" : "Direct";
    room.hidden = !chat || chat.kind !== "room";
    mentionBtn.hidden = !chat || chat.kind !== "room" || !(chat.agent_ids && chat.agent_ids.length);
    textarea.placeholder = chat && chat.kind === "room" ? "Message (@ mentions an agent)" : "Message";
    remove.hidden = !chat || chat.deletable === false;
    dots.replaceChildren();
    let summary = "offline";
    for (const agentId of (chat && chat.agent_ids) || []) {
      const agent = state.agents.find((item) => item.id === agentId);
      const status = agent ? agent.status : "offline";
      dots.append(el("span", { class: `dot ${status}` }));
      if (status === "thinking") summary = "thinking";
      else if (status === "idle" && summary !== "thinking") summary = "idle";
    }
    toolsBtn.hidden = !hooks.loadToolCalls;
    toolsBtn.classList.toggle("active", summary === "thinking");
    mediaBtn.hidden = !hooks.loadChatMedia;
    statusText.textContent = statusLabel(summary);
    const streaming = bucket(id).items.some((item) => item.status === "streaming");
    stop.hidden = !streaming;
    if (!streaming) live.textContent = "";
  }

  function rebuild({ stick = false, anchor = false, pin = false } = {}) {
    if (pin) pinned = true;
    const prevHeight = transcript.scrollHeight;
    const prevTop = transcript.scrollTop;
    const near = isNearBottom();
    inner.replaceChildren(sentinel, older);
    const box = bucket(id);
    if (!box.loaded) inner.append(el("p", { class: "empty", text: "Loading messages…" }));
    else if (!box.items.length) inner.append(el("p", { class: "empty", text: "No messages yet." }));
    else {
      for (const message of box.items) inner.append(messageNode(message));
    }
    if (anchor) {
      transcript.scrollTop = prevTop + (transcript.scrollHeight - prevHeight);
      pinned = false;
    } else if (stick || pin || near) {
      pinned = true;
      transcript.scrollTop = transcript.scrollHeight;
    } else {
      transcript.scrollTop = prevTop;
    }
    updateHeader();
  }

  function onDelta(messageId) {
    const message = bucket(id).items.find((item) => item.id === messageId);
    if (!message) return;
    const row = inner.querySelector(`[data-mid="${cssEscape(messageId)}"]`);
    if (!row) {
      inner.append(messageNode(message));
    } else {
      row.classList.add("streaming");
      const body = row.querySelector(".bubble-body");
      body.innerHTML = renderMarkdown(message.text || "");
      body.append(el("span", { class: "caret", "aria-hidden": "true" }));
    }
    const name = message.author && message.author.name ? message.author.name : "Agent";
    if (live.textContent !== `${name} is replying`) live.textContent = `${name} is replying`;
    stickIfPinned();
    updateHeader();
  }

  transcript.addEventListener("scroll", () => {
    pinned = isNearBottom();
  }, { passive: true });

  const observer = new IntersectionObserver((entries) => {
    if (!ready) return;
    if (entries.some((entry) => entry.isIntersecting)) hooks.onLoadOlder();
  }, { root: transcript, rootMargin: "80px" });
  observer.observe(sentinel);

  rebuild({ stick: true, pin: true });
  requestAnimationFrame(() => {
    stickIfPinned();
    requestAnimationFrame(() => {
      stickIfPinned();
      ready = true;
    });
  });

  return {
    update: updateHeader,
    updateHeader,
    rebuild,
    onDelta,
    isNearBottom,
    nearTop: () => transcript.scrollTop < 48,
    stickIfPinned,
    setOlderLoading(loading) {
      older.textContent = loading ? "Loading earlier…" : "";
    },
    destroy() {
      closeMenu();
      closeMentions();
      observer.disconnect();
      for (const item of staged) {
        if (item.preview) URL.revokeObjectURL(item.preview);
      }
      staged.length = 0;
    },
  };
}
