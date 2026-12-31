// Phone Eche screen: a status light and Run / Stop, each with a confirm tap.
// No settings, updates, or messages.

import { el } from "./dom.js";
import { menuSelect } from "./manage.js";
import { createModelSelect } from "./model_select.js";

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
  const runBtn = el("button", { type: "button", class: "btn primary eche-run", text: "Run Eche" });
  const stopBtn = el("button", { type: "button", class: "btn eche-stop", text: "Stop Eche" });
  const resetBtn = el("button", { type: "button", class: "btn danger eche-reset", text: "Reset memory…" });
  const danger = el("div", { class: "eche-danger" }, [
    el("div", { class: "eche-danger-title", text: "Danger zone" }),
    el("p", { class: "note", text: "Clears what Eche remembers from its chats. This cannot be undone." }),
    resetBtn,
  ]);
  const note = el("p", { class: "note eche-note", role: "status" });
  const hint = el("p", { class: "note", text: "Tap a button, then tap again to confirm. Settings and updates stay on the desktop." });
  const pill = el("span", { class: "eche-pill stopped", text: "Checking…" });
  const headText = el("div", { class: "header-text" }, [el("p", { class: "eyebrow", text: "Waerhouse" }), el("h1", { text: "Eche" })]);
  const head = el("header", { class: "header eche-header" }, [headText, pill]);
  screen.append(head, card, el("div", { class: "eche-actions" }, [runBtn, stopBtn]), note, hint);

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
  const feedBox = el("div", { class: "eche-feed-box" }, [
    el("div", { class: "eche-feed-head" }, [el("h3", { class: "eche-feed-title", text: "Live feed" }), feedNote]),
    chipRow,
    feed,
  ]);
  // Eche model picker (reads/writes via desktop SettingsClient path)
  const modelBadge = el("span", { class: "eche-model-badge", text: "llama.cpp" });
  const modelCurrent = el("div", { class: "eche-model-current", text: "Loading…" });
  const modelPicker = createModelSelect({
    id: "eche-model-select",
    emptyLabel: "No model selected",
    emptyListNote: "No local GGUF models found.",
  });
  const modelSaveBtn = el("button", { type: "button", class: "btn primary eche-model-save", text: "Save model", disabled: true });
  const modelRefreshBtn = el("button", { type: "button", class: "btn eche-model-refresh", text: "Refresh" });
  const modelNotice = el("p", { class: "eche-note eche-model-notice", text: "Changes apply on the next Eche start." });
  const reasoningInput = el("input", {
    type: "checkbox",
    class: "eche-switch-input",
    id: "eche-reasoning-toggle",
    role: "switch",
    "aria-label": "Eche reasoning (thinking)",
  });
  const reasoningState = el("span", { class: "eche-reasoning-state", text: "Off" });
  const reasoningNotice = el("p", { class: "eche-note eche-reasoning-notice", text: "Applies on the next Eche reply — no restart needed." });
  const reasoningBox = el("div", { class: "eche-reasoning-box" }, [
    el("label", { class: "eche-reasoning-row", for: "eche-reasoning-toggle" }, [
      el("span", { class: "eche-reasoning-meta" }, [
        el("span", { class: "eche-reasoning-title", text: "Reasoning (thinking)" }),
        reasoningState,
      ]),
      el("span", { class: "eche-switch" }, [
        reasoningInput,
        el("span", { class: "eche-switch-track", "aria-hidden": "true" }),
      ]),
    ]),
    reasoningNotice,
  ]);
  const modelCard = el("div", { class: "eche-card eche-model-card" }, [
    el("div", { class: "eche-model-head" }, [
      el("span", { class: "eche-ver-label", id: "eche-model-select-label", text: "Model" }),
      modelBadge,
    ]),
    modelCurrent,
    modelPicker.node,
    modelPicker.note,
    el("div", { class: "eche-model-actions" }, [modelSaveBtn, modelRefreshBtn]),
    modelNotice,
    reasoningBox,
  ]);
  screen.append(modelCard);

  // Voice chat settings per server: the same per-server VoiceSettings that ?voice set / addressing / bargein change.
  const vGuild = menuSelect("eche-voice-guild");
  vGuild.classList.add("eche-ver-select", "eche-voice-select");
  const vVoice = menuSelect("eche-voice-pick");
  vVoice.classList.add("eche-ver-select", "eche-voice-select");
  const vAddr = menuSelect("eche-voice-addressing");
  vAddr.classList.add("eche-ver-select", "eche-voice-select");
  const vBarge = menuSelect("eche-voice-bargein");
  vBarge.classList.add("eche-ver-select", "eche-voice-select");
  const vField = (id, label, sel) =>
    el("div", { class: "eche-voice-field" }, [el("span", { class: "eche-ver-label", id: `${id}-label`, text: label }), sel]);
  const vBadge = el("span", { class: "eche-model-badge eche-voice-badge", text: "Off" });
  const vStatus = el("div", { class: "eche-model-current eche-voice-status", text: "Loading…" });
  const vApply = el("button", { type: "button", class: "btn primary eche-voice-apply", text: "Apply", disabled: true });
  const vLeave = el("button", { type: "button", class: "btn eche-voice-leave", text: "Leave VC", disabled: true });
  const vRefresh = el("button", { type: "button", class: "btn eche-voice-refresh", text: "Refresh" });
  const vNote = el("p", { class: "eche-note eche-voice-note", role: "status" });
  const voiceCard = el("div", { class: "eche-card eche-model-card eche-voice-card" }, [
    el("div", { class: "eche-model-head" }, [el("span", { class: "eche-ver-label", text: "Voice chat" }), vBadge]),
    el("p", { class: "eche-note eche-model-notice", text: "Voice settings for each server, the same ones ?voice changes in Discord." }),
    vField("eche-voice-guild", "Server", vGuild),
    vStatus,
    vField("eche-voice-pick", "Voice", vVoice),
    vField("eche-voice-addressing", "Replies to", vAddr),
    vField("eche-voice-bargein", "Barge-in", vBarge),
    el("div", { class: "eche-model-actions" }, [vApply, vLeave, vRefresh]),
    vNote,
  ]);
  screen.append(voiceCard);

  const V_ADDR = [
    ["name", "Only when someone says Eche's name"],
    ["auto", "Sounds like they're talking to Eche"],
    ["always", "Reply to everyone in the channel"],
  ];
  const V_BARGE = [
    ["addressed_clear", "Only a clear line meant for Eche"],
    ["never", "Never interrupt Eche"],
    ["always", "Any speech interrupts Eche"],
  ];
  let voiceData = { guilds: [], voices: [] };
  let voiceGuild = "";
  let voiceBusy = false;
  const fillSelect = (sel, rows, value) => {
    sel.replaceChildren();
    for (const [val, label] of rows) sel.append(el("option", { value: val, text: label }));
    if (value != null) sel.value = value;
  };
  fillSelect(vAddr, V_ADDR, "name");
  fillSelect(vBarge, V_BARGE, "addressed_clear");
  const voiceRow = () => (voiceData.guilds || []).find((g) => String(g.id) === voiceGuild) || null;
  const paintVoiceGuild = () => {
    const row = voiceRow();
    const guilds = voiceData.guilds || [];
    const ready = !!row && !voiceBusy;
    for (const s of [vGuild, vVoice, vAddr, vBarge]) s.disabled = !ready;
    vGuild.disabled = voiceBusy || !guilds.length;
    vApply.disabled = !ready;
    vLeave.disabled = !ready || !row.on;
    if (!row) {
      vBadge.textContent = "Off";
      vBadge.classList.remove("on");
      return;
    }
    vVoice.value = String(row.voice_id || "");
    vAddr.value = String(row.addressing || "name");
    vBarge.value = String(row.barge_in || "addressed_clear");
    vBadge.textContent = row.on ? "On" : "Off";
    vBadge.classList.toggle("on", !!row.on);
    vStatus.textContent = row.on
      ? `On, in ${row.channel || "a voice channel"}`
      : "Off. Use ?voice on in Discord while you're in a voice channel.";
  };
  const showVoice = (data) => {
    data = data || {};
    if (!data.ok && !(data.guilds || []).length) {
      voiceData = { guilds: [], voices: [] };
      voiceGuild = "";
      fillSelect(vGuild, [], "");
      vStatus.textContent = data.error || "Voice settings aren't available.";
      paintVoiceGuild();
      return;
    }
    voiceData = data;
    const guilds = data.guilds || [];
    if (!guilds.some((g) => String(g.id) === voiceGuild)) {
      const on = guilds.find((g) => g.on);
      voiceGuild = guilds.length ? String((on || guilds[0]).id) : "";
    }
    fillSelect(vGuild, guilds.map((g) => [String(g.id), String(g.name || g.id) + (g.on ? " (voice on)" : "")]), voiceGuild);
    fillSelect(vVoice, (data.voices || []).map((v) => [String(v.id), String(v.name || v.id)]), "");
    if (!guilds.length) vStatus.textContent = "Eche isn't in any server.";
    paintVoiceGuild();
  };
  const loadVoice = async (quiet) => {
    if (voiceBusy || typeof api.echeVoice !== "function") return;
    if (!quiet) vNote.textContent = "";
    try {
      showVoice(await api.echeVoice());
    } catch (error) {
      if (!quiet) vNote.textContent = (error && (error.detail || error.message)) || "Could not load voice settings.";
    }
  };
  const voiceAction = async (fn, busyText) => {
    if (voiceBusy) return;
    voiceBusy = true;
    paintVoiceGuild();
    vNote.textContent = busyText;
    try {
      const res = await fn();
      voiceBusy = false;
      showVoice(res);
      vNote.textContent = res && res.ok ? String(res.note || "Saved.") : String((res && res.error) || "Voice settings could not be saved.");
    } catch (error) {
      voiceBusy = false;
      paintVoiceGuild();
      vNote.textContent = (error && (error.detail || error.message)) || "Voice settings could not be saved.";
    }
  };
  vGuild.addEventListener("change", () => {
    voiceGuild = vGuild.value;
    vNote.textContent = "";
    paintVoiceGuild();
  });
  vApply.addEventListener("click", () => {
    if (!voiceGuild) return;
    const body = { guild_id: voiceGuild, voice_id: vVoice.value, addressing: vAddr.value, barge_in: vBarge.value };
    voiceAction(() => api.echeVoiceSet(body), "Saving…");
  });
  vLeave.addEventListener("click", () => {
    if (!voiceGuild) return;
    const gid = voiceGuild;
    voiceAction(() => api.echeVoiceLeave(gid), "Leaving…");
  });
  vRefresh.addEventListener("click", () => loadVoice(false));
  loadVoice(false);

  let echeReasoningState = { slot: "llamacpp", enabled: false, installed: true };
  let reasoningSaving = false;

  function paintReasoning() {
    reasoningInput.checked = !!echeReasoningState.enabled;
    reasoningInput.disabled = reasoningSaving || !echeReasoningState.installed;
    reasoningState.textContent = echeReasoningState.enabled ? "On" : "Off";
    reasoningState.classList.toggle("on", !!echeReasoningState.enabled);
  }

  async function loadEcheReasoning() {
    reasoningInput.disabled = true;
    try {
      const res = await api.echeReasoning();
      echeReasoningState = {
        slot: (res && res.slot) || echeModelState.slot || "llamacpp",
        enabled: !!(res && res.enabled),
        installed: !(res && res.installed === false),
      };
      if (res && res.error) reasoningNotice.textContent = res.error;
      else if (res && res.notice) reasoningNotice.textContent = res.notice;
    } catch (error) {
      reasoningNotice.textContent = (error && (error.detail || error.message)) || "Could not load reasoning setting.";
    } finally {
      paintReasoning();
    }
  }

  reasoningInput.addEventListener("change", async () => {
    if (reasoningSaving) return;
    const prev = !!echeReasoningState.enabled;
    const next = !!reasoningInput.checked;
    reasoningSaving = true;
    echeReasoningState.enabled = next;
    paintReasoning();
    reasoningNotice.textContent = next ? "Turning reasoning on…" : "Turning reasoning off…";
    try {
      const res = await api.echeSetReasoning(next, echeReasoningState.slot);
      echeReasoningState.enabled = !!(res && res.enabled);
      reasoningNotice.textContent = echeReasoningState.enabled
        ? "Reasoning on — applies on the next Eche reply."
        : "Reasoning off — applies on the next Eche reply.";
    } catch (error) {
      echeReasoningState.enabled = prev;
      reasoningNotice.textContent = (error && (error.detail || error.message)) || "Could not save reasoning setting.";
    } finally {
      reasoningSaving = false;
      paintReasoning();
    }
  });

  let echeModelState = { slot: "llamacpp", current: "", installed: true };
  let modelSaving = false;

  function syncModelSaveBtn() {
    const picked = String(modelPicker.value || "").trim();
    modelSaveBtn.disabled = modelSaving || !echeModelState.installed || !picked || picked === echeModelState.current;
  }

  async function loadEcheModels(refresh = false) {
    modelRefreshBtn.disabled = true;
    try {
      const data = await modelPicker.load(
        async () => {
          const res = await api.echeModels({ refresh });
          echeModelState = {
            slot: (res && res.slot) || "llamacpp",
            current: String((res && res.current) || "").trim(),
            installed: !(res && res.installed === false),
          };
          modelBadge.textContent = (res && res.slot_label) || echeModelState.slot;
          modelCurrent.textContent = echeModelState.current ? `Current: ${echeModelState.current}` : "Current: none saved";
          if (res && res.restart_notice) modelNotice.textContent = res.restart_notice;
          return res;
        },
        echeModelState.current,
        { fallbackNote: "Could not load Eche models." },
      );
      if (data && data.current) {
        modelPicker.value = data.current;
      }
    } finally {
      modelRefreshBtn.disabled = false;
      syncModelSaveBtn();
    }
  }

  modelPicker.node.addEventListener("change", syncModelSaveBtn);
  modelRefreshBtn.addEventListener("click", () => loadEcheModels(true));
  modelSaveBtn.addEventListener("click", async () => {
    const picked = String(modelPicker.value || "").trim();
    if (!picked || modelSaving) return;
    modelSaving = true;
    syncModelSaveBtn();
    modelNotice.textContent = "Saving model…";
    try {
      const res = await api.echeSetModel(picked, echeModelState.slot);
      echeModelState.current = (res && res.current) || picked;
      modelCurrent.textContent = `Current: ${echeModelState.current}`;
      const isRunning = !!(res && res.running);
      modelNotice.textContent = isRunning
        ? "Saved — restart Eche to apply."
        : `Saved — ${(res && res.notice) || "applies on the next Eche start"}.`;
    } catch (error) {
      modelNotice.textContent = (error && (error.detail || error.message)) || "Could not save Eche model.";
    } finally {
      modelSaving = false;
      syncModelSaveBtn();
    }
  });

  screen.append(feedBox);
  const verSummaryText = el("span", { class: "eche-ver-summary-text", text: "Version & rollback" });
  const verDetails = el("details", { class: "eche-versions-fold" }, [
    el("summary", { class: "eche-ver-summary" }, [verSummaryText]),
    verBox,
  ]);
  screen.append(verDetails, danger);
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
    runBtn.textContent = "Run Eche";
    stopBtn.textContent = "Stop Eche";
  }

  function paint(s) {
    last = s;
    const state = (s && s.state) || "stopped";
    dot.className = `eche-dot ${state}`;
    word.textContent = WORDS[state] || state;
    pill.className = `eche-pill ${state}`;
    pill.textContent = WORDS[state] || state;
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
      pill.className = "eche-pill error";
      pill.textContent = "Unknown";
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
    verSummaryText.textContent = cur ? "Version & rollback · " + label(cur) : "Version & rollback";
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

  resetBtn.addEventListener("click", () => openResetMemory(resetBtn, note));

  refresh();
  loadEcheModels(false);
  loadEcheReasoning();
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
      modelPicker.closeMenu();
      for (const s of [vGuild, vVoice, vAddr, vBarge]) s.closeMenu();
    },
  };
}

// Reset memory is destructive, so it asks the user to type RESET, like the desktop Eche tab.
// The phone server has no reset-memory route yet (only status / run / stop / feed / versions),
// so a confirmed reset reports that instead of pretending it worked.
function openResetMemory(anchor, note) {
  const layer = el("div", { class: "confirm-layer eche-reset-layer" });
  const dialog = el("div", { class: "confirm eche-reset-dialog", role: "alertdialog" });
  dialog.setAttribute("aria-modal", "true");
  const input = el("input", { type: "text", class: "eche-reset-input", autocomplete: "off", autocapitalize: "characters", placeholder: "RESET", "aria-label": "Type RESET to confirm" });
  const cancel = el("button", { type: "button", class: "btn", text: "Cancel" });
  const ok = el("button", { type: "button", class: "btn danger", text: "Reset memory" });
  ok.disabled = true;
  const shut = () => {
    layer.remove();
    document.removeEventListener("keydown", onKey);
    anchor.focus();
  };
  const onKey = (event) => {
    if (event.key === "Escape") shut();
  };
  input.addEventListener("input", () => {
    ok.disabled = input.value.trim() !== "RESET";
  });
  cancel.addEventListener("click", shut);
  ok.addEventListener("click", () => {
    if (input.value.trim() !== "RESET") return;
    shut();
    note.textContent = "Reset memory isn't available from the phone yet. Use Reset memory on the desktop Eche tab.";
  });
  layer.addEventListener("click", (event) => {
    if (event.target === layer) shut();
  });
  dialog.append(
    el("h2", { text: "Reset Eche's memory?" }),
    el("p", { text: "This clears what Eche remembers from its chats and cannot be undone. Type RESET to confirm." }),
    input,
    el("div", { class: "confirm-actions" }, [cancel, ok]),
  );
  layer.append(dialog);
  document.body.append(layer);
  document.addEventListener("keydown", onKey);
  input.focus();
}
