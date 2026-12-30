const STORAGE = {
  token: "waerhouse.token",
  deviceId: "waerhouse.deviceId",
  deviceName: "waerhouse.deviceName",
  server: "waerhouse.serverUrl",
};

export const state = {
  serverUrl: "",
  token: "",
  deviceId: "",
  deviceName: "",
  me: null,
  features: { media_editor: false },
  extensions: [],
  agents: [],
  chats: [],
  buckets: new Map(),
  activeChatId: null,
  connection: "offline",
  bannerFlash: false,
  serverVersion: "",
  seen: new Map(),
  loadedLists: false,
  listError: "",
  pairNotice: "",
  signedOut: false,
  pausingPaint: false,
};

export function loadSession() {
  state.serverUrl = localStorage.getItem(STORAGE.server) || location.origin;
  state.token = localStorage.getItem(STORAGE.token) || "";
  state.deviceId = localStorage.getItem(STORAGE.deviceId) || "";
  state.deviceName = localStorage.getItem(STORAGE.deviceName) || "";
}

export function saveSession() {
  localStorage.setItem(STORAGE.server, state.serverUrl);
  if (state.token) localStorage.setItem(STORAGE.token, state.token);
  else localStorage.removeItem(STORAGE.token);
  if (state.deviceId) localStorage.setItem(STORAGE.deviceId, state.deviceId);
  else localStorage.removeItem(STORAGE.deviceId);
  if (state.deviceName) localStorage.setItem(STORAGE.deviceName, state.deviceName);
  else localStorage.removeItem(STORAGE.deviceName);
}

export function clearToken() {
  state.token = "";
  state.deviceId = "";
  state.me = null;
  localStorage.removeItem(STORAGE.token);
  localStorage.removeItem(STORAGE.deviceId);
}

export function authorName(author) {
  if (!author) return "";
  if (typeof author === "string") return author;
  if (author.kind === "user") return "You";
  return author.name || "Agent";
}

export function previewText(message) {
  if (!message) return "No messages yet";
  const who = authorName(message.author);
  let text = String(message.text || "")
    // Chat list previews are one plain line: drop markdown markers.
    .replace(/```[a-z0-9_-]*\n?/gi, " ")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/(^|\s)\*([^*\n]+)\*(?=\s|$|[.,!?;:])/g, "$1$2")
    .replace(/(^|\s)#{1,6}\s+/g, "$1")
    .replace(/\s+/g, " ").trim();
  if (!text && message.attachments && message.attachments.length) {
    const att = message.attachments[0];
    text = att.kind === "image" ? "Image" : att.name || "File";
  }
  if (!text) return who || "No messages yet";
  return who ? `${who}: ${text}` : text;
}

export function displayUnread(chat) {
  if (!chat) return 0;
  if (chat.id === state.activeChatId) return 0;
  const seen = state.seen.get(chat.id);
  if (!seen) return chat.unread || 0;
  const lastId = chat.last_message && chat.last_message.id;
  if (lastId && seen.lastId === lastId) return 0;
  const delta = (chat.unread || 0) - (seen.acked || 0);
  if (delta > 0) return delta;
  if (lastId && seen.lastId && lastId !== seen.lastId) return 1;
  return 0;
}

export function markSeen(chat) {
  if (!chat) return;
  state.seen.set(chat.id, {
    lastId: chat.last_message ? chat.last_message.id : null,
    acked: chat.unread || 0,
  });
}

export function sortChats() {
  state.chats.sort((a, b) => (Date.parse(b.updated_at || "") || 0) - (Date.parse(a.updated_at || "") || 0));
}

export function bucket(chatId) {
  let found = state.buckets.get(chatId);
  if (!found) {
    found = { items: [], hasMore: false, loaded: false, loading: false };
    state.buckets.set(chatId, found);
  }
  return found;
}

let nextSeq = 1;

function timeValue(ts) {
  const parsed = Date.parse(ts || "");
  return Number.isFinite(parsed) ? parsed : 0;
}

function byTime(a, b) {
  const delta = timeValue(a.ts) - timeValue(b.ts);
  if (delta) return delta;
  return (a.seq || 0) - (b.seq || 0);
}

function stamp(message, seq) {
  const tagged = seq ? message : { ...message };
  if (!tagged.seq) tagged.seq = seq || nextSeq++;
  return tagged;
}

function nowStamp() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function chatById(chatId) {
  return state.chats.find((chat) => chat.id === chatId) || null;
}

export function setChats(chats) {
  state.chats = Array.isArray(chats) ? chats.slice() : [];
  sortChats();
  state.loadedLists = true;
  state.listError = "";
}

export function removeChat(chatId) {
  state.chats = state.chats.filter((chat) => chat.id !== chatId);
  state.buckets.delete(chatId);
  state.seen.delete(chatId);
}

export function upsertAgent(agent) {
  if (!agent || !agent.id) return;
  const index = state.agents.findIndex((item) => item.id === agent.id);
  if (index >= 0) state.agents[index] = { ...state.agents[index], ...agent };
  else state.agents.push(agent);
}

export function removeAgent(agentId) {
  state.agents = state.agents.filter((agent) => agent.id !== agentId);
}

export function upsertChat(chat) {
  if (!chat || !chat.id) return;
  const index = state.chats.findIndex((item) => item.id === chat.id);
  if (index >= 0) state.chats[index] = chat;
  else state.chats.push(chat);
  sortChats();
  if (state.activeChatId === chat.id) markSeen(chat);
}

export function setAgentStatus(agentId, status) {
  const agent = state.agents.find((item) => item.id === agentId);
  if (agent) agent.status = status;
}

export function rememberLast(message) {
  if (!message || message.status === "streaming") return;
  const chat = chatById(message.chat_id);
  if (!chat) return;
  chat.last_message = {
    id: message.id,
    chat_id: message.chat_id,
    author: message.author,
    text: message.text,
    ts: message.ts,
  };
  if (message.ts) chat.updated_at = message.ts;
  sortChats();
  if (state.activeChatId === chat.id) markSeen(chat);
}

export function messageFromPreview(chat) {
  const last = chat && chat.last_message;
  if (!chat || !chat.id || !last || !last.id) return null;
  const text = String(last.text || "");
  if (!text) return null;
  return {
    id: last.id,
    chat_id: chat.id,
    author: last.author || { kind: "agent", id: "", name: "Agent" },
    text,
    ts: last.ts || chat.updated_at || "",
    status: "done",
    attachments: [],
  };
}

/** The stored reply the list already shows, when the open thread does not have it yet. */
export function threadNeedsPreview(chatId) {
  const message = messageFromPreview(chatById(chatId));
  if (!message) return null;
  const found = bucket(chatId).items.find((item) => item.id === message.id);
  if (!found) return message;
  if (found.status === "streaming") return message;
  if (message.text.length > String(found.text || "").length) return message;
  return null;
}

export function applyPreviewToThread(chatId) {
  const message = threadNeedsPreview(chatId);
  if (!message) return false;
  upsertMessage(message);
  return true;
}

export function upsertMessage(message) {
  if (!message || !message.chat_id || !message.id) return "skip";
  const items = bucket(message.chat_id).items;
  const index = items.findIndex((item) => item.id === message.id);
  if (index >= 0) {
    const prev = items[index];
    if (
      prev.status === "streaming" &&
      message.status === "streaming" &&
      String(prev.text || "").length > String(message.text || "").length
    ) {
      items[index] = { ...message, text: prev.text, pending: false, failed: false, seq: prev.seq };
    } else {
      items[index] = { ...prev, ...message, pending: false, failed: false, clientId: prev.clientId, seq: prev.seq };
    }
    items.sort(byTime);
    return "update";
  }
  if (message.author && message.author.kind === "user") {
    const pending = items.findIndex((item) => item.pending && item.text === message.text);
    if (pending >= 0) {
      const prev = items[pending];
      items[pending] = { ...message, pending: false, failed: false, clientId: prev.clientId, seq: prev.seq };
      items.sort(byTime);
      return "reconcile";
    }
  }
  items.push(stamp({ ...message, pending: false }));
  items.sort(byTime);
  return "insert";
}

function attachmentLabel(attachments) {
  const att = (attachments || [])[0];
  if (!att) return "";
  return att.kind === "image" ? "Image" : (att.name || "File");
}

export function addPending(chatId, text, clientId, attachments = [], files = []) {
  const items = bucket(chatId).items;
  const message = {
    id: `local:${clientId}`,
    clientId,
    chat_id: chatId,
    author: { kind: "user", id: "me", name: "You" },
    text,
    ts: nowStamp(),
    status: "done",
    attachments: attachments || [],
    files: files || [],
    pending: true,
    failed: false,
  };
  items.push(stamp(message));
  items.sort(byTime);
  const chat = chatById(chatId);
  if (chat) {
    const previousId = chat.last_message ? chat.last_message.id : message.id;
    chat.last_message = {
      id: previousId,
      author: message.author,
      text: text || attachmentLabel(message.attachments),
      ts: message.ts,
    };
    chat.updated_at = message.ts;
    sortChats();
  }
  return message;
}

export function ackPending(chatId, clientId, messageId) {
  const items = bucket(chatId).items;
  const pending = items.findIndex((item) => item.clientId === clientId);
  if (pending < 0) return;
  const other = items.findIndex((item) => item.id === messageId);
  if (other >= 0 && other !== pending) {
    items.splice(pending, 1);
    return;
  }
  items[pending].id = messageId;
  items[pending].pending = false;
  items[pending].failed = false;
  delete items[pending].files;
}

export function failPending(clientId, detail) {
  for (const box of state.buckets.values()) {
    const message = box.items.find((item) => item.clientId === clientId);
    if (!message) continue;
    message.pending = false;
    message.failed = true;
    message.errorDetail = detail || "Not sent";
    return message;
  }
  return null;
}

export function retryPending(message) {
  message.pending = true;
  message.failed = false;
  message.errorDetail = "";
}

export function appendDelta(event) {
  const items = bucket(event.chat_id).items;
  let message = items.find((item) => item.id === event.message_id);
  if (!message) {
    message = {
      id: event.message_id,
      chat_id: event.chat_id,
      author: { kind: "agent", id: "", name: "Agent" },
      text: "",
      ts: nowStamp(),
      status: "streaming",
      attachments: [],
    };
    items.push(stamp(message));
    items.sort(byTime);
  }
  message.text = `${message.text || ""}${event.delta || ""}`;
  if (message.status !== "error") message.status = "streaming";
  return message;
}

export function markMessageError(event) {
  const items = bucket(event.chat_id).items;
  let message = items.find((item) => item.id === event.message_id);
  if (!message) {
    message = {
      id: event.message_id,
      chat_id: event.chat_id,
      author: { kind: "agent", id: "", name: "Agent" },
      text: "",
      ts: nowStamp(),
      status: "error",
      attachments: [],
    };
    items.push(stamp(message));
  }
  message.status = "error";
  message.errorDetail = typeof event.error === "string" ? event.error : "The reply failed";
  return message;
}

export function mergePage(chatId, messages, { hasMore, mode }) {
  const box = bucket(chatId);
  const map = new Map(box.items.map((item) => [item.id, item]));
  for (const incoming of messages || []) {
    const prev = map.get(incoming.id);
    if (!prev) {
      map.set(incoming.id, stamp({ ...incoming }));
      continue;
    }
    if (
      prev.status === "streaming" &&
      incoming.status === "streaming" &&
      String(prev.text || "").length > String(incoming.text || "").length
    ) {
      map.set(incoming.id, { ...incoming, text: prev.text, clientId: prev.clientId, seq: prev.seq });
    } else {
      map.set(incoming.id, { ...prev, ...incoming, pending: false, failed: false, clientId: prev.clientId, seq: prev.seq });
    }
  }
  box.items = [...map.values()].sort(byTime);
  if (mode === "older" || !box.loaded) box.hasMore = !!hasMore;
  box.loaded = true;
}
