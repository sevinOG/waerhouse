// Phone Eche screen: a status light and Run / Stop, each with a confirm tap.
// No settings, updates, or messages.

import { el } from "./dom.js";
import { menuSelect } from "./manage.js";

const POLL_MS = 4000;
const CONFIRM_MS = 4000;

const WORDS = {
  running: "Running",
  starting: "Starting",
  stopping: "Stopping",
  stopped: "Stopped",
  error: "Error",
  not_installed: "Not installed",
};

export function mountEche(parent, { api }) {
  const screen = el("section", { class: "screen eche" });
  const dot = el("span", { class: "eche-dot stopped" });
  const word = el("div", { class: "eche-word", text: "Checking…" });
  const detail = el("div", { class: "eche-detail" });
  const version = el("div", { class: "eche-detail" });
  const card = el("div", { class: "eche-card" }, [el("div", { class: "eche-line" }, [dot, word]), detail, version]);
  const runBtn = el("button", { type: "button", class: "btn primary eche-run", text: "Run" });
  const stopBtn = el("button", { type: "button", class: "btn danger eche-stop", text: "Stop" });
  const note = el("p", { class: "note eche-note", role: "status" });
  const hint = el("p", { class: "note", text: "Tap a button, then tap again to confirm. Settings and updates stay on the desktop." });
  screen.append(el("h2", { class: "screen-title", text: "Eche" }), card, el("div", { class: "eche-actions" }, [runBtn, stopBtn]), note, hint);

  // Live feed: the same read-only events as the desktop Eche tab feed. Text only, nothing can be sent from here.
  const FEED_MS = 2000;
  const MAX_ROWS = 500;
  const chips = [
    ["chat", "Chat", true],
    ["tool", "Tools", true],
    ["log", "Log", false],
    ["errors", "Errors", false],
  ];
  const on = new Set(chips.filter((c) => c[2]).map((c) => c[0]));
  const chipRow = el("div", { class: "eche-feed-chips", role: "group", "aria-label": "Feed filters" });
  for (const [id, label] of chips) {
    const b = el("button", { type: "button", class: "eche-feed-chip", text: label, "aria-pressed": on.has(id) ? "true" : "false" });
    b.addEventListener("click", () => {
      if (on.has(id)) on.delete(id);
      else on.add(id);
      b.setAttribute("aria-pressed", on.has(id) ? "true" : "false");
      // Entries of a kind that was off were not fetched, so reload the buffer with the new filter.
      cursor = "";
      rows = [];
      feedGen += 1;
      paintFeed();
      clearTimeout(feedTimer);
      pollFeed();
    });
    chipRow.append(b);
  }
  const feedNote = el("span", { class: "eche-feed-note", role: "status" });
  const feed = el("div", { class: "eche-feed", role: "log", "aria-live": "polite" });
  // Versions: current Eche version, previous-version rollback, and the list of versions to switch to.
  const VER_CONFIRM_MS = 6000;
  const verTitle = el("h3", { class: "eche-feed-title", text: "Versions" });
  const verRefresh = el("button", { type: "button", class: "eche-feed-chip eche-ver-refresh", text: "Refresh" });
  const verCurrent = el("div", { class: "eche-ver-current" });
  const verPrev = el("button", { type: "button", class: "btn eche-ver-prev", text: "Back to previous version" });
  const verNote = el("p", { class: "note eche-ver-note", role: "status" });
  // Dropdown picker: choose a version, then one Switch button (tap twice to confirm).
  // Same button-and-sheet picker as the room and agent forms: a native <select> can fail to open in the APK WebView.
  const verSelect = menuSelect("eche-ver-select");
  verSelect.classList.add("eche-ver-select");
  const verPickBtn = verSelect.querySelector("button");
  verPickBtn.setAttribute("aria-labelledby", "eche-ver-select-label eche-ver-select-value");
  const verPickLabel = el("div", { class: "eche-ver-label", id: "eche-ver-select-label", text: "Choose a version" });
  const verChosen = el("div", { class: "eche-ver-chosen" });
  const verSwitch = el("button", { type: "button", class: "btn primary eche-ver-switch", text: "Switch" });
  verSwitch.disabled = true;
  const verList = el("div", { class: "eche-ver-list" }, [verPickLabel, verSelect, verChosen, verSwitch]);
  const verHint = el("p", { class: "note", text: "Pick a version, tap Switch, then tap again to confirm. Eche is stopped for the switch and stays stopped; press Run to start it. The old version is kept." });
  const verBox = el("div", { class: "eche-versions" }, [
    el("div", { class: "eche-feed-head" }, [verTitle, verRefresh]),
    el("div", { class: "eche-card" }, [verCurrent, verPrev]),
    verNote, verList, verHint,
  ]);
  screen.append(verBox);


  screen.append(el("div", { class: "eche-feed-head" }, [el("h3", { class: "eche-feed-title", text: "Live feed" }), feedNote]), chipRow, feed);
  parent.append(screen);

  let stopped = false;
  let timer = 0;
  let last = null;
  let armed = "";
  let armTimer = 0;
  let busy = false;

  function disarm() {
    armed = "";
    clearTimeout(armTimer);
    runBtn.textContent = "Run";
    stopBtn.textContent = "Stop";
  }

  function paint(s) {
    last = s;
    const state = (s && s.state) || "stopped";
    dot.className = `eche-dot ${state}`;
    word.textContent = WORDS[state] || state;
    detail.textContent = (s && s.detail) || "";
    version.textContent = s && s.commit ? `Version ${s.commit}` : "";
    runBtn.disabled = busy || !(s && s.can_run);
    stopBtn.disabled = busy || !(s && s.can_stop);
    if ((armed === "run" && runBtn.disabled) || (armed === "stop" && stopBtn.disabled)) disarm();
  }

  async function refresh() {
    if (stopped) return;
    try {
      paint(await api.echeStatus());
    } catch (error) {
      dot.className = "eche-dot error";
      word.textContent = "Can't read Eche status";
      detail.textContent = (error && error.message) || "";
    }
    if (!stopped) timer = setTimeout(refresh, POLL_MS);
  }

  async function press(action) {
    note.textContent = "";
    if (armed !== action) {
      disarm();
      armed = action;
      (action === "run" ? runBtn : stopBtn).textContent = action === "run" ? "Tap again to run" : "Tap again to stop";
      armTimer = setTimeout(disarm, CONFIRM_MS);
      return;
    }
    disarm();
    busy = true;
    runBtn.disabled = true;
    stopBtn.disabled = true;
    try {
      const s = action === "run" ? await api.echeRun() : await api.echeStop();
      paint(s);
    } catch (error) {
      note.textContent = (error && error.message) || "That did not work.";
    } finally {
      busy = false;
      try {
        paint(await api.echeStatus());
      } catch {
        if (last) paint(last);
      }
    }
  }

  runBtn.addEventListener("click", () => press("run"));
  stopBtn.addEventListener("click", () => press("stop"));
  let rows = [];
  let cursor = "";
  let feedTimer = 0;
  let feedBusy = false;
  let feedGen = 0;

  function when(ts) {
    const d = ts ? new Date(ts) : null;
    if (!d || Number.isNaN(d.getTime())) return "";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function rowNode(r) {
    const chip = String(r.chip || "");
    let cls = `eche-feed-row ${chip}`;
    const head = [];
    const t = when(r.ts);
    if (chip === "chat" && r.kind === "chat") {
      const out = r.direction === "out";
      cls += out ? " out" : r.direction === "in" ? " in" : "";
      head.push(el("span", { class: "eche-feed-dir", text: out ? "↗ Outgoing" : r.direction === "in" ? "↘ Incoming" : "Chat" }));
      head.push(el("span", { class: "eche-feed-who", text: String(r.author || "") }));
      const where = [r.server, r.channel ? `#${r.channel}` : ""].filter(Boolean).join(" ");
      if (where) head.push(el("span", { class: "eche-feed-where", text: where }));
    } else if (chip === "tool") {
      head.push(el("span", { class: "eche-feed-dir", text: `🔧 Tool: ${r.tool || "tool"}` }));
      if (r.user) head.push(el("span", { class: "eche-feed-who", text: String(r.user) }));
    } else {
      head.push(el("span", { class: "eche-feed-dir", text: chip === "errors" ? "Error" : chip === "reasoning" ? "Reasoning" : "Log" }));
    }
    if (t) head.push(el("span", { class: "eche-feed-time", text: t }));
    const node = el("div", { class: cls }, [el("div", { class: "eche-feed-meta" }, head)]);
    if (chip === "tool") {
      if (r.args) node.append(el("div", { class: "eche-feed-text", text: `args: ${r.args}` }));
      if (r.result) node.append(el("div", { class: "eche-feed-text", text: `result: ${r.result}` }));
      if (!r.args && !r.result) node.append(el("div", { class: "eche-feed-text", text: String(r.line || "") }));
    } else {
      node.append(el("div", { class: "eche-feed-text", text: String(r.text || r.line || "") }));
    }
    return node;
  }

  function paintFeed() {
    const atEnd = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 32;
    const top = feed.scrollTop;
    const shown = rows.filter((r) => on.has(r.chip) || (r.chip === "reasoning" && on.has("log")));
    if (!shown.length) {
      feed.replaceChildren(el("div", { class: "eche-feed-empty", text: rows.length ? "Nothing matches the filters." : "No feed entries yet." }));
    } else {
      feed.replaceChildren(...shown.map(rowNode));
    }
    feed.scrollTop = atEnd ? feed.scrollHeight : top;
  }

  async function pollFeed() {
    if (stopped) return;
    if (!document.hidden && !feedBusy) {
      feedBusy = true;
      const gen = feedGen;
      try {
        const kinds = [...on];
        if (on.has("log")) kinds.push("reasoning");
        const resp = await api.echeFeed(cursor, kinds.length ? kinds.join(",") : "none");
        if (gen !== feedGen) return;
        if (resp && resp.reset) rows = [];
        const add = Array.isArray(resp && resp.entries) ? resp.entries : [];
        rows = rows.concat(add);
        if (rows.length > MAX_ROWS) rows = rows.slice(-MAX_ROWS);
        if (resp && resp.cursor) cursor = String(resp.cursor);
        feedNote.textContent = resp && resp.running === false ? "Eche is not running" : "";
        paintFeed();
      } catch (error) {
        feedNote.textContent = (error && error.message) || "Can't read the feed";
      } finally {
        feedBusy = false;
      }
    }
    if (!stopped) feedTimer = setTimeout(pollFeed, FEED_MS);
  }

  let verData = null;
  let verArmed = "";
  let verArmTimer = 0;
  let verPoll = 0;
  let verBusy = false;
  let verPick = "";
  let verPickTouched = false;
  let verSig = "";

  function day(iso) {
    const d = iso ? new Date(iso) : null;
    if (!d || Number.isNaN(d.getTime())) return "";
    return d.toLocaleDateString([], { year: "numeric", month: "short", day: "numeric" });
  }

  function label(v) {
    if (!v) return "Unknown";
    const bits = [v.version ? "Eche " + v.version : "Eche"];
    if (v.short) bits.push(String(v.short).slice(0, 7));
    const d = day(v.date);
    if (d) bits.push(d);
    return bits.join(" · ");
  }

  function paintVersions() {
    const d = verData;
    if (!d) return;
    const job = d.job || {};
    verBusy = job.phase === "running";
    const cur = d.current;
    verCurrent.replaceChildren(
      el("div", { class: "eche-ver-label", text: "Current version" }),
      el("div", { class: "eche-word eche-ver-name", text: cur ? label(cur) : "Eche is not installed" }),
      el("div", { class: "eche-detail", text: cur && cur.subject ? cur.subject : "" }),
    );
    const prev = d.previous;
    verPrev.hidden = !prev;
    verPrev.disabled = verBusy || !prev || !!prev.blocked;
    if (verArmed !== "prev") {
      verPrev.textContent = prev ? "Back to previous: " + label(prev) : "Back to previous version";
      verPrev.classList.remove("armed");
    }
    if (verBusy) verNote.textContent = job.line || "Switching…";
    else if (job.phase === "failed") verNote.textContent = job.error || "The switch failed.";
    else if (job.phase === "done") verNote.textContent = job.line || "Switched.";
    else if (d.error) verNote.textContent = d.error;
    else if (!verNote.dataset.keep) verNote.textContent = "";
    const rows = Array.isArray(d.versions) ? d.versions : [];
    const latest = String(d.latest || "");
    const keyOf = (v) => String(v.commit || v.short || "");
    const isLatest = (v) => !!latest && (String(v.commit || "") === latest || (!!v.short && latest.startsWith(String(v.short))));
    if (!rows.length) {
      verSelect.replaceChildren();
      verSelect.disabled = true;
      verChosen.replaceChildren(el("div", { class: "eche-feed-empty", text: "No versions listed." }));
      verSwitch.disabled = true;
      verSwitch.hidden = true;
      return;
    }
    verSwitch.hidden = false;
    // Keep the user's pick across repaints (polls, job progress); otherwise preselect the current version.
    const keys = rows.map(keyOf);
    if (!verPickTouched || !verPick || !keys.includes(verPick)) {
      const cur = rows.find((v) => v.current);
      verPick = cur ? keyOf(cur) : keys[0];
      verPickTouched = false;
    }
    const sig = JSON.stringify([latest, rows.map((v) => [keyOf(v), v.short, v.date, v.subject, v.tags, v.current, v.previous, v.installed, v.blocked, v.source])]);
    if (sig !== verSig) {
      verSig = sig;
      verSelect.replaceChildren();
      for (const opt of rows.map((v) => {
        const tags = [];
        if (v.current) tags.push("current");
        if (isLatest(v) && !v.current) tags.push("latest");
        if (v.previous) tags.push("previous");
        if (v.installed && !v.current) tags.push("on this PC");
        for (const t of v.tags || []) tags.push(String(t));
        if (v.blocked) tags.push("blocked");
        const bits = [String(v.short || "").slice(0, 7), day(v.date), v.subject || (v.source === "installed" ? "Installed version" : "")].filter(Boolean);
        let text = bits.join(" · ");
        if (tags.length) text += " (" + tags.join(", ") + ")";
        const opt = el("option", { value: keyOf(v), text });
        if (v.blocked && !v.current) opt.disabled = true;
        return opt;
      })) {
        verSelect.append(opt);
      }
    }
    verSelect.value = verPick;
    verSelect.disabled = verBusy;
    const sel = rows.find((v) => keyOf(v) === verPick) || null;
    const kids = [];
    if (sel) {
      const badges = [];
      if (sel.current) badges.push(el("span", { class: "eche-ver-badge current", text: "Current" }));
      if (isLatest(sel)) badges.push(el("span", { class: "eche-ver-badge", text: "Latest" }));
      if (sel.previous) badges.push(el("span", { class: "eche-ver-badge", text: "Previous" }));
      if (sel.installed && !sel.current) badges.push(el("span", { class: "eche-ver-badge", text: "On this PC" }));
      for (const t of sel.tags || []) badges.push(el("span", { class: "eche-ver-badge", text: "tag " + t }));
      if (sel.blocked) badges.push(el("span", { class: "eche-ver-badge blocked", text: "Blocked" }));
      const meta = [String(sel.short || "").slice(0, 7), day(sel.date)].filter(Boolean).join(" · ");
      kids.push(el("div", { class: "eche-ver-meta" }, [el("span", { text: meta })].concat(badges)));
      const subject = sel.subject || (sel.source === "installed" ? "Installed version" : "");
      if (subject) kids.push(el("div", { class: "eche-ver-subject", text: subject }));
      if (sel.blocked) kids.push(el("div", { class: "eche-ver-blocked", text: "Can't switch: " + sel.blocked }));
      else if (sel.current) kids.push(el("div", { class: "eche-detail", text: "This is the version Eche is on now." }));
    }
    verChosen.replaceChildren(...kids);
    const canSwitch = !!sel && !sel.current && !sel.blocked && !verBusy;
    verSwitch.disabled = !canSwitch;
    if (verArmed !== "pick") {
      verSwitch.textContent = "Switch";
      verSwitch.classList.remove("armed");
    } else if (!canSwitch) {
      verArmed = "";
      clearTimeout(verArmTimer);
      verSwitch.textContent = "Switch";
      verSwitch.classList.remove("armed");
    } else {
      verSwitch.textContent = "Tap again to switch";
      verSwitch.classList.add("armed");
    }
  }

  async function loadVersions(refresh) {
    try {
      const data = await api.echeVersions(refresh);
      verData = data;
      paintVersions();
      if (verData.job && verData.job.phase === "running") scheduleVerPoll();
    } catch (error) {
      verNote.textContent = (error && error.message) || "Can't read Eche versions";
    }
  }

  function scheduleVerPoll() {
    clearTimeout(verPoll);
    if (stopped) return;
    verPoll = setTimeout(async () => {
      try {
        const job = await api.echeVersionStatus();
        if (verData) verData.job = job;
        if (job && job.phase === "running") {
          paintVersions();
          scheduleVerPoll();
          return;
        }
        verArmed = "";
        // After a finished switch, show the (new) current version in the dropdown again.
        if (job && job.phase === "done") verPickTouched = false;
        await loadVersions(false);
      } catch {
        scheduleVerPoll();
      }
    }, 1500);
  }

  async function pressSwitch(key, commit, btn) {
    if (verArmed !== key) {
      verArmed = key;
      clearTimeout(verArmTimer);
      paintVersions();
      verArmed = key;
      btn.textContent = key === "prev" ? "Tap again to go back" : "Tap again to switch";
      btn.classList.add("armed");
      verArmTimer = setTimeout(() => {
        verArmed = "";
        paintVersions();
      }, VER_CONFIRM_MS);
      return;
    }
    verArmed = "";
    clearTimeout(verArmTimer);
    verNote.textContent = "Starting the switch…";
    try {
      const job = key === "prev" ? await api.echeVersionPrevious() : await api.echeVersionSwitch(commit);
      if (verData) verData.job = job;
      paintVersions();
      scheduleVerPoll();
    } catch (error) {
      const msg = (error && error.message) || "That did not work.";
      paintVersions();
      verNote.textContent = msg;
    }
  }

  verPrev.addEventListener("click", () => {
    const prev = verData && verData.previous;
    if (!prev) return;
    pressSwitch("prev", prev.commit || prev.short, verPrev);
  });
  verRefresh.addEventListener("click", () => loadVersions(true));
  verSelect.addEventListener("change", () => {
    verPick = verSelect.value;
    verPickTouched = true;
    verArmed = "";
    clearTimeout(verArmTimer);
    paintVersions();
  });
  verSwitch.addEventListener("click", () => {
    const rows = verData && Array.isArray(verData.versions) ? verData.versions : [];
    const sel = rows.find((v) => String(v.commit || v.short || "") === verPick);
    if (!sel || sel.current || sel.blocked || verBusy) return;
    pressSwitch("pick", sel.commit || sel.short, verSwitch);
  });

  refresh();
  pollFeed();
  loadVersions(false);
  return {
    destroy() {
      stopped = true;
      clearTimeout(timer);
      clearTimeout(armTimer);
      clearTimeout(feedTimer);
      clearTimeout(verPoll);
      clearTimeout(verArmTimer);
      verSelect.closeMenu();
    },
  };
}
