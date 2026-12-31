import { createApi, normalizeServer } from "./api.js";
import { keyboardFrame } from "./keyboard.js";
import { el, icon, uuid } from "./dom.js";
import { mountAgentEditor, mountNewChat, mountRoom } from "./manage.js";
import { dropBlobs, mountAgents, mountChat, mountChats, mountPair, mountSettings, toast } from "./screens.js";
import { connectStream } from "./stream.js";
import { mountEche } from "./eche.js";
import { mountResources } from "./resources.js";
import { mountStatusStrip } from "./status.js";
import {
  state,
  loadSession,
  saveSession,
  clearToken,
  bucket,
  setChats,
  upsertChat,
  setAgentStatus,
  rememberLast,
  applyPreviewToThread,
  threadNeedsPreview,
  upsertMessage,
  addPending,
  ackPending,
  failPending,
  retryPending,
  appendDelta,
  markMessageError,
  mergePage,
  chatById,
  markSeen,
  removeAgent,
  removeChat,
  upsertAgent,
} from "./state.js";

loadSession();

const app = document.getElementById("app");
const banner = el("div", { class: "banner", role: "status" });
banner.setAttribute("aria-live", "polite");
const updateBanner = el("div", { class: "update-banner", id: "update-banner", role: "status" });
updateBanner.hidden = true;
const updateBannerText = el("span", { class: "update-banner-text" });
const updateBannerGo = el("button", { type: "button", class: "update-banner-go", text: "Update" });
const updateBannerRollback = el("button", { type: "button", class: "update-banner-rollback", text: "Roll back" });
const updateBannerDismiss = el("button", { type: "button", class: "update-banner-dismiss", text: "Dismiss" });
updateBanner.append(updateBannerText, updateBannerRollback, updateBannerGo, updateBannerDismiss);
const viewRoot = el("div", { class: "view" });
const statusStrip = mountStatusStrip({ api: { resources: () => api.resources(), queue: () => api.queue() }, isSignedIn: () => Boolean(state.token) });
const tabs = buildTabs();
const toastNode = el("div", { id: "toast", role: "status" });
const migrationBanner = el("div", { class: "update-banner", id: "migration-banner", role: "status" });
migrationBanner.hidden = true;
const migrationText = el("span", { class: "update-banner-text" });
const migrationGo = el("button", { type: "button", class: "update-banner-go", text: "Install" });
const migrationDismiss = el("button", { type: "button", class: "update-banner-dismiss", text: "Dismiss" });
migrationBanner.append(migrationText, migrationGo, migrationDismiss);
let migrationState = null;

async function refreshMigrationBanner() {
  if (!state.token) { migrationBanner.hidden = true; return; }
  try {
    const data = await api.standaloneMigration();
    migrationState = data;
    const show = Boolean(data && data.show && Array.isArray(data.apps) && data.apps.length);
    migrationBanner.hidden = !show;
    if (show) {
      migrationText.textContent = data.message || "Standalone apps now install separately — Install";
      migrationGo.textContent = data.action_label || "Install";
      migrationGo.disabled = false;
    }
  } catch {
    migrationBanner.hidden = true;
  }
}

migrationGo.addEventListener("click", async () => {
  const apps = (migrationState && migrationState.apps) || [];
  if (!apps.length) return;
  migrationGo.disabled = true;
  migrationGo.textContent = "Installing…";
  try {
    for (const a of apps) {
      await api.standaloneInstallStart(a.id);
    }
    migrationText.textContent = "Installing standalone app(s)… refresh in a moment.";
  } catch (err) {
    migrationText.textContent = (err && err.message) || "Install failed";
    migrationGo.disabled = false;
    migrationGo.textContent = "Install";
  }
});

migrationDismiss.addEventListener("click", async () => {
  const ids = ((migrationState && migrationState.apps) || []).map((a) => a.id);
  migrationBanner.hidden = true;
  try { await api.standaloneMigrationDismiss(ids); } catch {}
});

app.append(banner, updateBanner, migrationBanner, statusStrip.node, viewRoot, tabs, toastNode);

let view = null;
let viewKey = "";
let streamHandle = null;
let streamGen = 0;
let bannerTimer = 0;

const api = createApi({
  getServer: () => state.serverUrl,
  getToken: () => state.token,
  onUnauthorized() {
    signOut();
  },
});

function buildTabs() {
  const nav = el("nav", { class: "tabs", "aria-label": "Primary" });
  // Bottom bar: Chats | Resources | Eche | [installed extensions...] | More.
  for (const [href, name, label] of [
    ["#/chats", "chats", "Chats"],
    ["#/resources", "resources", "Resources"],
    ["#/eche", "eche", "Eche"],
    ["#/more", "more", "More"],
  ]) {
    const link = el("a", { href });
    if (name === "more") {
      link.dataset.role = "more";
      link.append(el("span", { class: "tab-more-glyph", "aria-hidden": "true", text: "\u22ef" }));
    } else {
      link.innerHTML = icon(name);
    }
    link.append(el("span", { text: label }));
    nav.append(link);
  }
  return nav;
}

// Extension tab icons match the built-in 24px icons whatever the extension supplies:
// SVG path markup, a full <svg>, an image (URL, /path or data:), or an emoji/text glyph.
function extensionIcon(ext) {
  const raw = String((ext && (ext.icon_svg || ext.icon || ext.icon_url)) || "").trim();
  const box = el("span", { class: "tab-icon", "aria-hidden": "true" });
  const open = '<svg class="ic" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">';
  try {
    if (/^(https?:\/\/|data:image\/|\/)/i.test(raw) || /\.(png|jpe?g|gif|webp|svg)(\?.*)?$/i.test(raw)) {
      const img = document.createElement("img");
      img.src = raw;
      img.alt = "";
      box.append(img);
    } else if (/^<svg[\s>]/i.test(raw)) {
      box.innerHTML = raw;
      const svg = box.querySelector("svg");
      if (svg) {
        svg.setAttribute("width", "24");
        svg.setAttribute("height", "24");
        if (!svg.getAttribute("viewBox")) svg.setAttribute("viewBox", "0 0 24 24");
      }
    } else if (raw.startsWith("<")) {
      box.innerHTML = open + raw + "</svg>";
    } else if (raw) {
      box.classList.add("tab-icon-glyph");
      box.textContent = raw;
    } else {
      box.innerHTML = open + '<rect x="4" y="4" width="16" height="16" rx="3"/></svg>';
    }
  } catch {
    box.textContent = "";
  }
  return box;
}

function syncExtensionTabs(exts) {
  try {
    state.extensions = Array.isArray(exts) ? exts.filter((e) => e && e.id && e.has_mobile !== false) : [];
    for (const old of tabs.querySelectorAll("a[data-extension]")) old.remove();
    const moreLink = tabs.querySelector('a[data-role="more"]');
    for (const ext of state.extensions) {
      const link = el("a", { href: `#/ext/${encodeURIComponent(ext.id)}` });
      link.dataset.extension = ext.id;
      link.append(extensionIcon(ext));
      link.append(el("span", { text: ext.label || ext.id }));
      if (moreLink) tabs.insertBefore(link, moreLink);
      else tabs.append(link);
    }
  } catch (error) {
    console.warn("Could not update extension tabs", error);
  }
}

function ensureExtensionCss(ext) {
  if (!ext || !ext.css_url) return;
  const sel = `link[data-ext-css="${ext.id}"]`;
  if (document.head.querySelector(sel)) return;
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = ext.css_url;
  link.dataset.extCss = ext.id;
  document.head.appendChild(link);
}

function mountExtensionOffline(parent, ext, onRetry) {
  const screen = el("section", { class: "screen ext-offline" });
  const card = el("div", { class: "ext-offline-card" }, [
    el("div", { class: "ext-offline-title", text: `${ext.label || ext.id} is offline` }),
    el("div", { class: "ext-offline-msg", text: `Could not reach the standalone ${ext.label || ext.id} service. Start it and tap Retry.` }),
  ]);
  const btn = el("button", { type: "button", class: "btn primary ext-offline-btn", text: "Retry" });
  btn.addEventListener("click", () => onRetry());
  card.append(btn);
  screen.append(card);
  parent.append(screen);
  return { destroy() { screen.remove(); } };
}

function parseRoute() {
  if (!state.token) return { name: "pair", key: "pair" };
  const parts = (location.hash || "#/chats").replace(/^#/, "").split("/").filter(Boolean);
  const head = parts[0] || "chats";
  if (head === "chat" && parts[1] && parts[2] === "room" && !parts[3]) {
    const id = decodeURIComponent(parts[1]);
    return { name: "room", id, key: `room:${id}` };
  }
  if (head === "chat" && parts[1]) {
    const id = decodeURIComponent(parts.slice(1).join("/"));
    return { name: "chat", id, key: `chat:${id}` };
  }
  if (head === "chats" && parts[1] === "new") return { name: "new-chat", key: "new-chat" };
  if (head === "agents" && parts[1] === "new") return { name: "agent-edit", id: "", key: "agent-edit:new" };
  if (head === "agents" && parts[1]) {
    const id = decodeURIComponent(parts[1]);
    return { name: "agent-edit", id, key: `agent-edit:${id}` };
  }
  if (head === "agents") return { name: "agents", key: "agents" };
  if (head === "settings") return { name: "settings", key: "settings" };
  if (head === "ext" && parts[1]) {
    const id = decodeURIComponent(parts[1]);
    return { name: "ext", id, key: `ext:${id}` };
  }
  if (head === "eche") return { name: "eche", key: "eche" };
  if (head === "resources") return { name: "resources", key: "resources" };
  if (head === "more") return { name: "more", key: "more" };
  return { name: "chats", key: "chats" };
}

function paintConnectionBanner() {
  const labels = {
    connecting: "Connecting…",
    reconnecting: "Reconnecting…",
    offline: "Offline. Will retry.",
    open: "Connected",
  };
  const visible = Boolean(state.token) && (state.connection !== "open" || state.bannerFlash);
  if (!visible) {
    banner.className = "banner";
    banner.textContent = "";
    return;
  }
  banner.className = `banner show ${state.connection}`;
  banner.textContent = labels[state.connection] || "";
}

let updatePoll = 0;
let updateState = null;

const UPDATE_DISMISS_KEY = "waerhouse.updateBanner.dismissed";

function updateBannerKey(data) {
  const job = (data && data.job) || {};
  if ((job.phase || "idle") === "failed") return "failed:" + String(job.error || job.line || "failed");
  return "update:" + String((data && (data.latest_commit || data.latest)) || "");
}

function readUpdateDismissed() {
  try { return localStorage.getItem(UPDATE_DISMISS_KEY) || ""; } catch { return ""; }
}

function writeUpdateDismissed(key) {
  try { localStorage.setItem(UPDATE_DISMISS_KEY, key); } catch {}
}

function paintUpdateBanner(data) {
  updateState = data && typeof data === "object" ? data : null;
  const job = (updateState && updateState.job) || {};
  const phase = job.phase || "idle";
  // A failed job only counts when it is a real failure. "Already up to date" is not one.
  const failedText = String(job.error || job.line || "").toLowerCase();
  const failed = phase === "failed" && !failedText.includes("already up to date") && updateState.failed !== false;
  const running = phase === "running";
  const available = Boolean(updateState && updateState.available && updateState.show);
  const dismissedHere = Boolean(updateState) && readUpdateDismissed() === updateBannerKey(updateState);
  // No newer version: no banner. Update only shows when something newer exists.
  const show = Boolean(state.token) && Boolean(updateState) && (running || ((available || failed) && !dismissedHere));
  updateBanner.hidden = !show;
  updateBanner.classList.toggle("updating", running);
  if (!show) {
    updateBannerText.textContent = "";
    return;
  }
  updateBannerText.textContent = updateState.message || (updateState.latest ? "Update available: " + updateState.latest : "");
  updateBannerGo.hidden = !updateState.available && !running;
  updateBannerGo.disabled = running || Boolean(updateState.busy) || !updateState.available;
  updateBannerGo.textContent = running ? "Updating…" : "Update";
  updateBannerRollback.hidden = !updateState.can_rollback || running;
  updateBannerDismiss.hidden = running;
}

async function refreshUpdateBanner() {
  if (!state.token) {
    paintUpdateBanner(null);
    return;
  }
  try {
    paintUpdateBanner(await api.appUpdate());
  } catch {
    paintUpdateBanner(null);
  }
}

function startUpdatePoll() {
  clearInterval(updatePoll);
  refreshUpdateBanner();
  updatePoll = setInterval(refreshUpdateBanner, 60000);
}

updateBannerGo.addEventListener("click", async () => {
  if (updateState && updateState.busy) {
    paintUpdateBanner({ ...updateState, show: true, message: "A job is running. Wait until it finishes, then update." });
    return;
  }
  try {
    await api.startAppUpdate();
    paintUpdateBanner({ ...(updateState || {}), show: true, available: true, job: { phase: "running", line: "Updating Waerhouse…" }, message: "Updating Waerhouse…" });
    refreshUpdateBanner();
  } catch (err) {
    const detail = (err && err.detail) || "The update failed.";
    if (/already up to date/i.test(detail)) {
      // Nothing to install: do not pin a banner that says so.
      refreshUpdateBanner();
      return;
    }
    paintUpdateBanner({ ...(updateState || {}), show: true, failed: true, message: detail, job: { phase: "failed", error: detail } });
  }
});
updateBannerRollback.addEventListener("click", async () => {
  try {
    await api.rollbackAppUpdate();
    refreshUpdateBanner();
  } catch (err) {
    paintUpdateBanner({ ...(updateState || {}), show: true, message: (err && err.detail) || "Rollback failed." });
  }
});
updateBannerDismiss.addEventListener("click", async () => {
  if (updateState) writeUpdateDismissed(updateBannerKey(updateState));
  updateBanner.hidden = true;
  try {
    await api.dismissAppUpdate();
  } catch {}
  refreshUpdateBanner();
});

function setConnection(status) {
  state.connection = status;
  state.bannerFlash = status === "open";
  paintConnectionBanner();
  clearTimeout(bannerTimer);
  if (status === "open") {
    bannerTimer = setTimeout(() => {
      state.bannerFlash = false;
      paintConnectionBanner();
    }, 1200);
  }
}

function updateTabs(route) {
  const hidden = route.name === "pair" || route.name === "chat" || route.name === "new-chat" || route.name === "agent-edit" || route.name === "room";
  tabs.hidden = hidden;
  const underMore = route.name === "agents" || route.name === "settings" || route.name === "more";
  const current = underMore ? "#/more" : route.name === "ext" ? `#/ext/${encodeURIComponent(route.id)}` : route.name === "eche" ? "#/eche" : route.name === "resources" ? "#/resources" : "#/chats";
  statusStrip.update(Boolean(state.token) && !hidden);
  for (const link of tabs.querySelectorAll("a")) {
    if (!hidden && link.getAttribute("href") === current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

function stopStream() {
  streamGen += 1;
  if (streamHandle) {
    streamHandle.stop();
    streamHandle = null;
  }
}

function startStream() {
  stopStream();
  if (!state.token) return;
  const generation = streamGen;
  streamHandle = connectStream({
    url: () => state.serverUrl,
    token: () => state.token,
    onStatus(status) {
      if (generation !== streamGen) return;
      setConnection(status);
    },
    onEvent(event) {
      if (generation !== streamGen) return;
      handleEvent(event);
    },
    onUnauthorized() {
      if (generation !== streamGen) return;
      signOut();
    },
  });
}

function signOut(notice = "This phone was signed out. Pair again.") {
  if (state.signedOut) return;
  state.signedOut = true;
  clearToken();
  dropBlobs();
  state.buckets.clear();
  state.chats = [];
  state.agents = [];
  state.loadedLists = false;
  state.me = null;
  state.activeChatId = null;
  state.seen.clear();
  state.connection = "offline";
  state.bannerFlash = false;
  state.pairNotice = notice;
  state.serverVersion = "";
  stopStream();
  paintConnectionBanner();
  clearInterval(updatePoll);
  paintUpdateBanner(null);
  if ((location.hash || "#/pair") !== "#/pair") location.hash = "#/pair";
  else render();
}

function refreshChrome() {
  if (state.pausingPaint) return;
  if (viewKey === "chats" || viewKey === "agents" || viewKey === "settings" || viewKey.startsWith("room:")) view?.update?.();
  else view?.updateHeader?.();
}

function paintChat(chatId, { pin = false } = {}) {
  if (!chatId || state.pausingPaint) return;
  if (viewKey === `chat:${chatId}` && view?.rebuild) {
    view.rebuild({ stick: pin || view.isNearBottom(), pin });
    return;
  }
  if (viewKey === "chats" || viewKey === "agents") view?.update?.();
}

function handleEvent(event) {
  if (!event || typeof event.type !== "string") return;
  if (event.type === "hello") {
    state.serverVersion = event.server_version || "";
    resync();
    return;
  }
  if (event.type === "message.created" && event.message) {
    upsertMessage(event.message);
    rememberLast(event.message);
    paintChat(event.message.chat_id);
    return;
  }
  if (event.type === "message.delta") {
    appendDelta(event);
    if (state.pausingPaint) return;
    if (viewKey === `chat:${event.chat_id}` && view?.onDelta) view.onDelta(event.message_id);
    return;
  }
  if (event.type === "message.done" && event.message) {
    upsertMessage(event.message);
    rememberLast(event.message);
    paintChat(event.message.chat_id);
    return;
  }
  if (event.type === "message.error") {
    markMessageError(event);
    paintChat(event.chat_id);
    return;
  }
  if (event.type === "agent.status") {
    setAgentStatus(event.agent_id, event.status);
    refreshChrome();
    return;
  }
  if (event.type === "chat.updated" && event.chat) {
    upsertChat(event.chat);
    // The list preview is this frame. The message frame can still be behind it
    // (an earlier fanout already read the stored reply). Paint that reply now.
    if (applyPreviewToThread(event.chat.id)) paintChat(event.chat.id);
    refreshChrome();
    return;
  }
  if (event.type === "chat.created" && event.chat) {
    upsertChat(event.chat);
    refreshChrome();
    return;
  }
  if (event.type === "chat.deleted") {
    const chatId = event.chat_id;
    removeChat(chatId);
    if (state.activeChatId === chatId) {
      toast("This chat was deleted");
      if (location.hash !== "#/chats") location.hash = "#/chats";
      else render();
      return;
    }
    refreshChrome();
    return;
  }
  if (event.type === "agent.updated" && event.agent) {
    upsertAgent(event.agent);
    refreshChrome();
    if (viewKey === `agent-edit:${event.agent.id}`) view?.noteRemote?.();
    return;
  }
  if (event.type === "agent.deleted") {
    removeAgent(event.agent_id);
    if (viewKey === `agent-edit:${event.agent_id}`) {
      toast("This agent was deleted");
      if (location.hash !== "#/agents") location.hash = "#/agents";
      else render();
      return;
    }
    refreshChrome();
  }
}

async function refreshLists() {
  const [me, chats, agents] = await Promise.all([api.me(), api.chats(), api.agents()]);
  state.me = me;
  if (me) {
    state.deviceName = me.device_name || state.deviceName;
    state.deviceId = me.device_id || state.deviceId;
    if (me.features && typeof me.features === "object") {
      state.features = { ...me.features };
    }
    if (Array.isArray(me.extensions)) {
      syncExtensionTabs(me.extensions);
    }
    saveSession();
  }
  refreshMigrationBanner();
  setChats(chats || []);
  state.agents = Array.isArray(agents) ? agents : [];
  if (state.activeChatId) {
    const chat = chatById(state.activeChatId);
    if (chat) markSeen(chat);
  }
}

async function refreshAndPaint() {
  try {
    await refreshLists();
  } catch (error) {
    if (error.status === 401) return;
    state.listError = error.detail || error.message || "Couldn't load";
    state.loadedLists = true;
  }
  refreshChrome();
}

async function resyncChat(chatId) {
  const known = new Set(
    bucket(chatId).items.filter((item) => !String(item.id).startsWith("local:")).map((item) => item.id),
  );
  let before = null;
  for (let page = 0; page < 5; page += 1) {
    const response = await api.messages(chatId, before ? { before, limit: 50 } : { limit: 50 });
    const messages = response?.messages || [];
    mergePage(chatId, messages, { hasMore: !!response?.has_more, mode: before ? "older" : "latest" });
    const overlap = !known.size || messages.some((item) => known.has(item.id));
    if (overlap || !response?.has_more || !messages.length) break;
    before = messages[0].id;
    if (!before) break;
  }
}

async function resync() {
  try {
    await refreshLists();
    if (state.activeChatId) await resyncChat(state.activeChatId);
  } catch (error) {
    if (error.status === 401) return;
    state.listError = error.detail || error.message || "Couldn't load";
    state.loadedLists = true;
  }
  if (state.pausingPaint) return;
  if (viewKey.startsWith("chat:") && view?.rebuild) view.rebuild({ stick: view.isNearBottom() });
  else view?.update?.();
}

async function ensureChat(chatId) {
  const box = bucket(chatId);
  // A loaded thread is not refetched, so a preview that arrived while it was
  // closed would stay missing until the socket said hello. Pull that page.
  if (box.loading) return;
  if (box.loaded && !threadNeedsPreview(chatId)) return;
  box.loading = true;
  try {
    const response = await api.messages(chatId, { limit: 50 });
    mergePage(chatId, response?.messages || [], { hasMore: !!response?.has_more, mode: "latest" });
  } catch (error) {
    if (error.status === 401) return;
    box.loaded = true;
    toast(error.detail || "Could not load messages");
  } finally {
    box.loading = false;
  }
  if (viewKey === `chat:${chatId}` && view?.rebuild) view.rebuild({ stick: true, pin: true });
}

async function onSend(payload) {
  const chatId = state.activeChatId;
  if (!chatId) return;
  const text = typeof payload === "string" ? payload : (payload && payload.text) || "";
  const files = typeof payload === "string" ? [] : (payload && payload.files) || [];
  const attachments = typeof payload === "string" ? [] : (payload && payload.attachments) || [];
  if (!text && !files.length) return;
  const clientId = uuid();
  addPending(chatId, text, clientId, attachments, files);
  paintChat(chatId, { pin: true });
  try {
    const response = await api.send(chatId, text, clientId, files);
    ackPending(chatId, clientId, response.message_id);
    paintChat(chatId, { pin: true });
  } catch (error) {
    if (error.status === 401) return;
    failPending(clientId, error.detail || error.message);
    paintChat(chatId, { pin: true });
  }
}

async function retry(message) {
  retryPending(message);
  paintChat(message.chat_id, { pin: true });
  try {
    const response = await api.send(message.chat_id, message.text, message.clientId, message.files || []);
    ackPending(message.chat_id, message.clientId, response.message_id);
    paintChat(message.chat_id, { pin: true });
  } catch (error) {
    if (error.status === 401) return;
    failPending(message.clientId, error.detail || error.message);
    paintChat(message.chat_id, { pin: true });
  }
}

async function stopChat(chatId) {
  try {
    await api.stop(chatId);
  } catch (error) {
    if (error.status === 401) return;
    toast(error.detail || (error.status === 501 ? "This server cannot stop a reply" : "Stop failed"));
  }
}

async function loadOlder(chatId) {
  const box = bucket(chatId);
  if (!box.hasMore || box.loading) return;
  const oldest = box.items.find((item) => !item.pending && !String(item.id).startsWith("local:"));
  if (!oldest) return;
  box.loading = true;
  state.pausingPaint = true;
  view?.setOlderLoading?.(true);
  let added = 0;
  try {
    const beforeCount = box.items.length;
    const response = await api.messages(chatId, { before: oldest.id, limit: 50 });
    const messages = response?.messages || [];
    if (!messages.length) box.hasMore = false;
    mergePage(chatId, messages, { hasMore: !!response?.has_more, mode: "older" });
    added = box.items.length - beforeCount;
    if (!added) box.hasMore = false;
    if (viewKey === `chat:${chatId}`) view?.rebuild?.({ anchor: true });
  } catch (error) {
    if (error.status !== 401) toast(error.detail || "Could not load earlier messages");
  } finally {
    box.loading = false;
    state.pausingPaint = false;
    view?.setOlderLoading?.(false);
  }
  if (added && bucket(chatId).hasMore && view?.nearTop?.()) loadOlder(chatId);
}

async function downloadFile(att) {
  try {
    const blob = await api.mediaBlob(att.url);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = att.name || "file";
    link.rel = "noopener";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  } catch (error) {
    if (error.status !== 401) toast(error.detail || "Could not download");
  }
}

async function paired(origin, code, name) {
  state.serverUrl = origin;
  state.signedOut = false;
  saveSession();
  const response = await api.pair(code, name);
  state.token = response.token;
  state.deviceId = response.device_id;
  state.deviceName = name;
  state.pairNotice = "";
  saveSession();
  startStream();
  startUpdatePoll();
  await refreshAndPaint();
  if (location.hash !== "#/chats") location.hash = "#/chats";
  else render();
}

async function saveServer(raw) {
  const origin = normalizeServer(raw);
  state.serverUrl = origin;
  saveSession();
  if (!state.token) return;
  startStream();
  await refreshAndPaint();
}

function unpair() {
  state.signedOut = false;
  signOut("Unpaired on this phone. Revoke the device from the desktop if you want that token dead.");
}

function render() {
  const route = parseRoute();
  if (route.name === "chat" || route.name === "room") {
    state.activeChatId = route.id;
    const chat = chatById(route.id);
    if (chat) markSeen(chat);
    document.title = chat && chat.title ? chat.title : "Waerhouse";
  } else {
    state.activeChatId = null;
    document.title = "Waerhouse";
  }
  paintConnectionBanner();
  updateTabs(route);
  if (view && route.key === viewKey) {
    view.update?.();
    return;
  }
  if (view) view.destroy?.();
  view = null;
  viewKey = route.key;
  viewRoot.replaceChildren();
  if (route.name === "pair") {
    view = mountPair(viewRoot, { onPair: paired });
  } else if (route.name === "new-chat") {
    view = mountNewChat(viewRoot, {
      onBack() {
        if (location.hash !== "#/chats") location.hash = "#/chats";
      },
      async onCreate(body) {
        const created = await api.createChat(body);
        if (created && created.chat) upsertChat(created.chat);
        const id = created && created.chat && created.chat.id;
        if (!id) throw new Error("The chat was not created");
        location.hash = `#/chat/${encodeURIComponent(id)}`;
      },
    });
  } else if (route.name === "agent-edit") {
    view = mountAgentEditor(viewRoot, {
      agentId: route.id,
      onBack() {
        if (location.hash !== "#/agents") location.hash = "#/agents";
      },
      onLoadModels(providerId, agentId) {
        return api.providerModels(providerId, agentId);
      },
      async onLoad() {
        const meta = await api.agentEditor();
        const agent = route.id ? await api.agent(route.id) : null;
        if (agent) upsertAgent(agent);
        return { meta, agent };
      },
      async onSave(body) {
        const saved = route.id ? await api.updateAgent(route.id, body) : await api.createAgent(body);
        if (saved) upsertAgent(saved);
        if (!route.id && saved && saved.id) {
          location.hash = `#/agents/${encodeURIComponent(saved.id)}`;
        }
        return saved;
      },
    });
  } else if (route.name === "agents") {
    view = mountAgents(viewRoot, { onRefresh: refreshAndPaint });
  } else if (route.name === "settings") {
    view = mountSettings(viewRoot, { onSaveServer: saveServer, onUnpair: unpair });
  } else if (route.name === "ext") {
    const ext = (state.extensions || []).find((e) => e.id === route.id);
    if (!ext || !ext.module_url) {
      view = mountExtensionOffline(viewRoot, { id: route.id, label: route.id }, () => render(true));
    } else {
      const holder = {
        active: true,
        inner: null,
        render() { if (this.inner && this.inner.render) this.inner.render(); },
        destroy() { this.active = false; if (this.inner && this.inner.destroy) this.inner.destroy(); },
      };
      view = holder;
      // A broken extension module must never blank the rest of the phone shell.
      try {
        ensureExtensionCss(ext);
      } catch {}
      Promise.resolve()
        .then(() => import(ext.module_url))
        .then((mod) => {
          if (!holder.active) return;
          const mountFn = mod.mount || mod.default;
          if (typeof mountFn === "function") {
            holder.inner = mountFn(viewRoot, { api, ext, request: (m, p, b) => api.request(m, p, b) });
          } else {
            holder.inner = mountExtensionOffline(viewRoot, ext, () => render(true));
          }
        })
        .catch(() => {
          if (!holder.active) return;
          try {
            holder.inner = mountExtensionOffline(viewRoot, ext, () => render(true));
          } catch {}
        });
    }
  } else if (route.name === "eche") {
    view = mountEche(viewRoot, { api });
  } else if (route.name === "resources") {
    view = mountResources(viewRoot, { api });
  } else if (route.name === "more") {
    view = mountMore(viewRoot);
  } else if (route.name === "room") {
    view = mountRoom(viewRoot, {
      chatId: route.id,
      onBack() {
        const next = `#/chat/${encodeURIComponent(route.id)}`;
        if (location.hash !== next) location.hash = next;
      },
      onLoadSettings() {
        return api.roomSettings(route.id);
      },
      async onSaveSettings(body) {
        const saved = await api.saveRoomSettings(route.id, body);
        refreshAndPaint();
        return saved;
      },
      async onRename(title) {
        const result = await api.renameChat(route.id, title);
        if (result && result.chat) upsertChat(result.chat);
        refreshChrome();
        return result && result.chat;
      },
      async onAdd(agentId) {
        const result = await api.addMember(route.id, agentId);
        if (result && result.chat) upsertChat(result.chat);
        refreshChrome();
        return result && result.chat;
      },
      async onRemove(agentId) {
        const result = await api.removeMember(route.id, agentId);
        if (result && result.chat) upsertChat(result.chat);
        refreshChrome();
        return result && result.chat;
      },
    });
  } else if (route.name === "chat") {
    view = mountChat(viewRoot, {
      chatId: route.id,
      onSend,
      onStop: () => stopChat(route.id),
      onLoadOlder: () => loadOlder(route.id),
      onRetry: retry,
      onBack() {
        if (location.hash !== "#/chats") location.hash = "#/chats";
      },
      async onDelete() {
        await api.deleteChat(route.id);
        removeChat(route.id);
        if (location.hash !== "#/chats") location.hash = "#/chats";
        else render();
      },
      onFile: downloadFile,
      mediaBlob: (url) => api.mediaBlob(url),
      loadToolRuns: (chatId) => api.toolRuns(chatId),
      loadToolCalls: (chatId, runId) => api.toolCalls(chatId, runId),
      loadChatMedia: (chatId) => api.chatMedia(chatId),
    });
    ensureChat(route.id);
  } else {
    view = mountChats(viewRoot, { onRefresh: refreshAndPaint });
  }
}

function bindKeyboard() {
  const apply = () => {
    const viewport = window.visualViewport;
    const frame = keyboardFrame(
      window.innerHeight,
      viewport ? viewport.height : window.innerHeight,
      viewport ? viewport.offsetTop : 0,
    );
    const root = document.documentElement;
    if (frame.appHeight > 0) root.style.setProperty("--app-height", `${frame.appHeight}px`);
    root.style.setProperty("--vv-top", `${frame.offset}px`);
    root.style.setProperty("--kb", `${frame.kb}px`);
    view?.stickIfPinned?.();
    const active = document.activeElement;
    if (active && active.closest && active.closest(".composer") && active.scrollIntoView) {
      active.scrollIntoView({ block: "nearest" });
    }
  };
  apply();
  window.addEventListener("resize", apply);
  document.addEventListener("focusin", (event) => {
    const target = event.target;
    if (target && target.closest && target.closest(".composer")) requestAnimationFrame(apply);
  });
  const viewport = window.visualViewport;
  if (!viewport) return;
  viewport.addEventListener("resize", apply);
  viewport.addEventListener("scroll", apply);
}

function boot() {
  bindKeyboard();
  window.addEventListener("hashchange", render);
  window.addEventListener("offline", () => {
    if (state.token) setConnection("offline");
  });
  window.addEventListener("online", () => {
    if (state.token) startStream();
  });
  if (!location.hash) location.replace(state.token ? "#/chats" : "#/pair");
  render();
  if (state.token) {
    startStream();
    refreshAndPaint();
    startUpdatePoll();
  }
  if ("serviceWorker" in navigator && window.isSecureContext) {
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
  }
}

boot();

// "More" holds the tabs that no longer fit the 5-slot bottom bar: Agents and Settings.
function mountMore(parent) {
  const screen = el("section", { class: "screen more" });
  const header = el("header", { class: "header" }, [
    el("div", { class: "header-text" }, [el("p", { class: "eyebrow", text: "Waerhouse" }), el("h1", { text: "More" })]),
  ]);
  const list = el("div", { class: "more-list" });
  for (const [href, name, label, detail] of [
    ["#/agents", "agents", "Agents", "Your agents, their models and status"],
    ["#/settings", "settings", "Settings", "This phone, server and pairing"],
  ]) {
    const link = el("a", { class: "more-row", href });
    const ic = el("span", { class: "more-icon", "aria-hidden": "true" });
    ic.innerHTML = icon(name);
    link.append(ic, el("span", { class: "more-copy" }, [el("strong", { text: label }), el("span", { text: detail })]), el("span", { class: "more-chevron", "aria-hidden": "true", text: "\u203a" }));
    list.append(link);
  }
  if (window.WaerhouseShell && typeof window.WaerhouseShell.openSettings === "function") {
    const phone = el("button", { type: "button", class: "more-row" });
    const ic = el("span", { class: "more-icon", "aria-hidden": "true" });
    ic.innerHTML = icon("settings");
    phone.append(ic, el("span", { class: "more-copy" }, [el("strong", { text: "Phone settings" }), el("span", { text: "Chat head, phone control, and the local model" })]), el("span", { class: "more-chevron", "aria-hidden": "true", text: "\u203a" }));
    phone.addEventListener("click", () => window.WaerhouseShell.openSettings());
    list.append(phone);
  }
  screen.append(header, list);
  parent.append(screen);
  return { destroy() {} };
}
