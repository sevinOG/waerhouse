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
  if (head === "media" && state.features.media_editor) return { name: "media", key: "media" };
    link.append(el("span", { text: label }));
    nav.append(link);
  }
  return nav;
}

function syncExtensionTabs(exts) {
  state.extensions = Array.isArray(exts) ? exts.filter((e) => e && e.id && e.has_mobile !== false) : [];
  for (const old of tabs.querySelectorAll("a[data-extension]")) old.remove();
  const moreLink = tabs.querySelector('a[data-role="more"]');
  for (const ext of state.extensions) {
    const link = el("a", { href: `#/ext/${encodeURIComponent(ext.id)}` });
    link.dataset.extension = ext.id;
    const svg = `<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ext.icon_svg || ""}</svg>`;
    link.innerHTML = svg;
    link.append(el("span", { text: ext.label || ext.id }));
    if (moreLink) tabs.insertBefore(link, moreLink);
    else tabs.append(link);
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
  const current = underMore ? "#/more" : route.name === "ext" ? `#/ext/${encodeURIComponent(route.id)}` : route.name === "media" ? "#/media" : route.name === "eche" ? "#/eche" : route.name === "resources" ? "#/resources" : "#/chats";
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

function paintUpdateBanner(data) {
  updateState = data && typeof data === "object" ? data : null;
  const job = (updateState && updateState.job) || {};
  const phase = job.phase || "idle";
  const show = Boolean(state.token) && updateState && (updateState.show || phase === "running" || phase === "failed");
  updateBanner.hidden = !show;
  updateBanner.classList.toggle("updating", phase === "running");
  if (!show) {
    updateBannerText.textContent = "";
    return;
  }
  updateBannerText.textContent = updateState.message || (updateState.latest ? `Update available: ${updateState.latest}` : "");
  const running = phase === "running";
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
    paintUpdateBanner({ ...(updateState || {}), show: true, message: (err && err.detail) || "The update failed." });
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
  try {
    paintUpdateBanner(await api.dismissAppUpdate());
  } catch {
    updateBanner.hidden = true;
  }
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
    if (me.features && typeof me.features === "object") {
      state.features = { ...me.features, media_editor: Boolean(me.features.media_editor) };
      for (const link of tabs.querySelectorAll('a[data-feature="media_editor"]')) {
        link.hidden = !state.features.media_editor;
      }
    }
    if (Array.isArray(me.extensions)) {
      syncExtensionTabs(me.extensions);
  refreshMigrationBanner();
    }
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