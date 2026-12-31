export function el(tag, attrs = {}, kids = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (typeof value === "boolean") node[key] = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const kid of kids) {
    if (kid != null) node.append(kid);
  }
  return node;
}

const ICONS = {
  back: '<path d="M15 5 8 12l7 7"/>',
  send: '<path d="M5 12h14"/><path d="M13 6l6 6-6 6"/>',
  chats: '<path d="M5 6h14v9H8l-3 3z"/>',
  agents: '<circle cx="12" cy="9" r="3"/><path d="M6.5 18.5c1.1-2.3 3-3.5 5.5-3.5s4.4 1.2 5.5 3.5"/>',
  settings: '<path d="M4 8h16"/><path d="M4 12h16"/><path d="M4 16h16"/><path d="M8 8h.01"/><path d="M15 12h.01"/><path d="M11 16h.01"/>',
  eche: '<circle cx="12" cy="12" r="7"/><path d="M9.5 11h.01"/><path d="M14.5 11h.01"/><path d="M9.5 14.5c1.5 1 3.5 1 5 0"/>',
  media: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9l5 3-5 3z"/>',
  resources: '<circle cx="12" cy="12" r="7"/><path d="M12 12V7"/><path d="M12 12l4 2"/>',
  plus: '<path d="M12 5v14"/><path d="M5 12h14"/>',
  trash: '<path d="M5 7h14"/><path d="M9 7V5h6v2"/><path d="M7 7l1 13h8l1-13"/>',
  room: '<circle cx="8" cy="9" r="2.25"/><circle cx="16" cy="9" r="2.25"/><path d="M3.5 18.5c.8-2.2 2.6-3.3 4.5-3.3s3.7 1.1 4.5 3.3"/><path d="M13 16.4c.6-.7 1.8-1.2 3-1.2 1.9 0 3.7 1.1 4.5 3.3"/>',
  clip: '<path d="M15.5 7.5 9 14a3 3 0 0 1-4.2-4.2l7.2-7.2a2 2 0 0 1 2.8 2.8L8 12.5"/>',
  tools: '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L4 17l3 3 5.3-5.3a4 4 0 0 0 5.4-5.4l-2.3 2.3-2.1-2.1 2.4-2.2z"/>',
  gallery: '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.5"/><path d="M21 15l-5-4-4 3.5-2.5-2L3 18"/>',
};

export function icon(name) {
  const body = ICONS[name] || "";
  return `<svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="square" stroke-linejoin="miter">${body}</svg>`;
}

export function formatTime(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const now = new Date();
  if (date.toDateString() === now.toDateString()) {
    return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(date);
  }
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
}

export function initials(name) {
  const parts = String(name || "?").trim().split(/\s+/).slice(0, 2);
  const text = parts.map((part) => part[0] || "").join("").toUpperCase();
  return text || "?";
}

export function uuid() {
  if (crypto.randomUUID) return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  return [...bytes].map((b, i) => {
    const hex = b.toString(16).padStart(2, "0");
    if (i === 4 || i === 6 || i === 8 || i === 10) return `-${hex}`;
    return hex;
  }).join("");
}

export function cssEscape(value) {
  if (window.CSS && CSS.escape) return CSS.escape(String(value));
  return String(value).replace(/[^a-zA-Z0-9_-]/g, "\\$&");
}
