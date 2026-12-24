/** Sanitized markdown. Input is escaped before any tag is added, so raw HTML cannot run. */

const ESCAPE = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ESCAPE[ch]);
}

function safeUrl(raw) {
  const url = String(raw ?? "").trim();
  if (!/^https?:\/\//i.test(url)) return null;
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return parsed.href;
  } catch {
    return null;
  }
}

function formatToken(token) {
  if (token.startsWith("`") && token.endsWith("`") && token.length >= 2) {
    return `<code>${escapeHtml(token.slice(1, -1))}</code>`;
  }
  if (token.startsWith("![")) {
    const match = /^!\[([^\]]*)\]\(([^)\s]+)\)$/.exec(token);
    const url = match && safeUrl(match[2]);
    if (!url) return escapeHtml(token);
    return `<img class="md-img" alt="${escapeHtml(match[1])}" src="${escapeHtml(url)}" referrerpolicy="no-referrer">`;
  }
  if (token.startsWith("[")) {
    const match = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(token);
    const url = match && safeUrl(match[2]);
    if (!url) return escapeHtml(token);
    return `<a href="${escapeHtml(url)}" rel="noopener noreferrer" target="_blank">${inline(match[1], false)}</a>`;
  }
  if (token.startsWith("**")) return `<strong>${inline(token.slice(2, -2), false)}</strong>`;
  if (token.startsWith("*")) return `<em>${inline(token.slice(1, -1), false)}</em>`;
  if (/^https?:\/\//i.test(token)) {
    const trimmed = token.replace(/[.,);:\]]+$/, "");
    const url = safeUrl(trimmed);
    if (!url) return escapeHtml(token);
    const tail = token.slice(trimmed.length);
    return `<a href="${escapeHtml(url)}" rel="noopener noreferrer" target="_blank">${escapeHtml(url)}</a>${escapeHtml(tail)}`;
  }
  return escapeHtml(token);
}

function closeOpenMarkers(raw) {
  let text = String(raw);
  if ((text.split("**").length - 1) % 2 === 1) text += "**";
  if ((text.replace(/\*\*/g, "").split("*").length - 1) % 2 === 1) text += "*";
  if ((text.split("`").length - 1) % 2 === 1) text += "`";
  return text;
}

function inline(raw, close = true) {
  const source = close ? closeOpenMarkers(raw) : raw;
  const re = /(`[^`]+`|!\[[^\]]*\]\([^)\s]+\)|\[[^\]]+\]\([^)\s]+\)|\*\*[^*]+\*\*|\*[^*]+\*|https?:\/\/[^\s<]+)/g;
  let html = "";
  let last = 0;
  for (let match = re.exec(source); match; match = re.exec(source)) {
    html += escapeHtml(source.slice(last, match.index));
    html += formatToken(match[0]);
    last = match.index + match[0].length;
  }
  return html + escapeHtml(source.slice(last));
}

function splitCells(line) {
  let text = line.trim();
  if (text.startsWith("|")) text = text.slice(1);
  if (text.endsWith("|")) text = text.slice(0, -1);
  return text.split("|").map((cell) => cell.trim());
}

function isTableLine(line) {
  const text = line.trim();
  return text.startsWith("|") && text.endsWith("|") && splitCells(text).length >= 2;
}

function isBlockStart(line) {
  return (
    line.startsWith("```") ||
    isTableLine(line) ||
    /^#{1,6}\s+/.test(line) ||
    /^>\s?/.test(line) ||
    /^[-*]\s+/.test(line) ||
    /^\d+\.\s+/.test(line) ||
    /^(-{3,}|\*{3,})$/.test(line.trim())
  );
}

export function renderMarkdown(src) {
  const lines = String(src ?? "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  let html = "";
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      const buf = [];
      i += 1;
      while (i < lines.length && !lines[i].startsWith("```")) {
        buf.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      html += `<pre><code>${escapeHtml(buf.join("\n"))}</code></pre>`;
      continue;
    }
    if (!line.trim()) {
      i += 1;
      continue;
    }
    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading) {
      html += `<h${heading[1].length}>${inline(heading[2])}</h${heading[1].length}>`;
      i += 1;
      continue;
    }
    if (/^>\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) {
        buf.push(lines[i].replace(/^>\s?/, ""));
        i += 1;
      }
      html += `<blockquote>${renderMarkdown(buf.join("\n"))}</blockquote>`;
      continue;
    }
    if (/^[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^[-*]\s+/, ""));
        i += 1;
      }
      html += `<ul>${items.map((item) => `<li>${inline(item)}</li>`).join("")}</ul>`;
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\d+\.\s+/, ""));
        i += 1;
      }
      html += `<ol>${items.map((item) => `<li>${inline(item)}</li>`).join("")}</ol>`;
      continue;
    }
    if (/^(-{3,}|\*{3,})$/.test(line.trim())) {
      html += "<hr>";
      i += 1;
      continue;
    }
    if (isTableLine(line)) {
      const rows = [];
      while (i < lines.length && isTableLine(lines[i])) {
        rows.push(splitCells(lines[i]));
        i += 1;
      }
      let body = rows;
      let head = "";
      if (rows.length >= 2 && rows[1].every((cell) => /^:?-{3,}:?$/.test(cell))) {
        head = `<thead><tr>${rows[0].map((cell) => `<th>${inline(cell)}</th>`).join("")}</tr></thead>`;
        body = rows.slice(2);
      }
      const bodyHtml = body.map((cells) => `<tr>${cells.map((cell) => `<td>${inline(cell)}</td>`).join("")}</tr>`).join("");
      html += `<div class="table-scroll"><table>${head}<tbody>${bodyHtml}</tbody></table></div>`;
      continue;
    }
    const buf = [line];
    i += 1;
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) {
      buf.push(lines[i]);
      i += 1;
    }
    html += `<p>${buf.map((part) => inline(part)).join("<br>")}</p>`;
  }
  return html;
}
