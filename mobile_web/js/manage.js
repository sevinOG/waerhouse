import { el, icon } from "./dom.js";
import { confirmChoice } from "./screens.js";
import { state } from "./state.js";
import { createModelSelect } from "./model_select.js";

const MEDIA_TOOLS = new Set(["tool_media", "tool_audio"]);

function backButton(onBack) {
  const back = el("button", { type: "button", class: "icon-btn", "aria-label": "Back" });
  back.innerHTML = icon("back");
  back.addEventListener("click", onBack);
  return back;
}

function screenHeader(title, onBack) {
  const text = el("div", { class: "header-text" });
  text.append(el("p", { class: "eyebrow", text: "Waerhouse" }));
  text.append(el("h1", { text: title }));
  return el("header", { class: "header" }, [backButton(onBack), text]);
}

const openSheets = new Set();

function closeSheets(except) {
  for (const sheet of [...openSheets]) {
    if (sheet !== except) sheet.close();
  }
}

// Native <select> menus are wrapped in a <label> and live in a scrolling form.
// On Android Chrome and the Samsung WebView that tap is delivered to the label,
// so the popup opens and closes in the same gesture (or never opens). A dark
// color-scheme can also paint the native options unreadably. This sheet is
// buttons, so the same tap works in the APK WebView and in a mobile browser.
// Exported so the Eche versions picker can reuse the same sheet instead of a native <select>.
export function menuSelect(id) {
  const root = el("div", { class: "menu-select", id });
  const shown = el("span", { class: "menu-select-value", id: `${id}-value` });
  const button = el("button", {
    type: "button",
    class: "menu-select-btn",
    "aria-haspopup": "listbox",
    "aria-expanded": "false",
  });
  button.append(shown);
  root.append(button);

  const options = [];
  let value = "";
  let sheet = null;

  function paint() {
    const found = options.find((item) => item.value === value);
    shown.textContent = found ? found.label : "";
  }

  function closeSheet() {
    if (sheet) sheet.close();
  }

  function openSheet() {
    closeSheets();
    const layer = el("div", { class: "confirm-layer menu-layer" });
    const dialog = el("div", { class: "confirm menu-sheet", role: "dialog" });
    const titleId = `${id}-sheet-title`;
    const label = document.getElementById(`${id}-label`);
    const heading = el("h2", { id: titleId, text: label ? label.textContent : "Choose" });
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-labelledby", titleId);
    const list = el("div", { class: "menu-options", role: "listbox" });
    list.setAttribute("aria-labelledby", titleId);
    let focusTarget = null;
    for (const item of options) {
      const choice = el("button", { type: "button", class: "menu-option", role: "option", text: item.label });
      if (item.disabled) {
        choice.disabled = true;
        choice.setAttribute("aria-disabled", "true");
      }
      const selected = item.value === value;
      choice.setAttribute("aria-selected", selected ? "true" : "false");
      if (selected) choice.classList.add("on");
      choice.addEventListener("click", () => {
        const previous = value;
        value = item.value;
        paint();
        closeSheet();
        if (previous !== value) root.dispatchEvent(new Event("change", { bubbles: true }));
        button.focus();
      });
      list.append(choice);
      if (selected) focusTarget = choice;
    }
    const cancel = el("button", { type: "button", class: "btn", text: "Cancel" });
    dialog.append(heading, list, cancel);
    layer.append(dialog);

    function close() {
      openSheets.delete(handle);
      layer.remove();
      document.removeEventListener("keydown", onKey);
      button.setAttribute("aria-expanded", "false");
      if (sheet === handle) sheet = null;
    }

    function onKey(event) {
      if (event.key === "Escape") {
        close();
        button.focus();
      }
    }

    const handle = { close, layer };
    cancel.addEventListener("click", () => {
      close();
      button.focus();
    });
    layer.addEventListener("click", (event) => {
      if (event.target === layer) {
        close();
        button.focus();
      }
    });
    openSheets.add(handle);
    sheet = handle;
    document.addEventListener("keydown", onKey);
    document.body.append(layer);
    button.setAttribute("aria-expanded", "true");
    (focusTarget || cancel).focus();
  }

  button.addEventListener("click", () => {
    if (button.getAttribute("aria-expanded") === "true") closeSheet();
    else openSheet();
  });

  root.closeMenu = closeSheet;
  Object.defineProperty(root, "disabled", {
    get() { return button.disabled; },
    set(next) {
      button.disabled = !!next;
      if (next) closeSheet();
    },
  });
  Object.defineProperty(root, "value", {
    get() { return value; },
    set(next) {
      value = next == null ? "" : String(next);
      paint();
    },
  });
  Object.defineProperty(root, "options", {
    get() { return options.map((item) => ({ value: item.value, text: item.label })); },
  });
  root.replaceChildren = () => {
    options.length = 0;
    value = "";
    paint();
  };
  root.append = (node) => {
    if (!node || String(node.tagName || "").toUpperCase() !== "OPTION") return;
    const optValue = node.getAttribute("value") ?? "";
    options.push({ value: optValue, label: node.textContent || optValue, disabled: !!node.disabled || node.hasAttribute("disabled") });
    if (options.length === 1) value = optValue;
    paint();
  };
  return root;
}

function field(label, control) {
  if (control.classList && control.classList.contains("menu-select")) {
    const wrap = el("div", { class: "field" });
    const text = el("span", { id: control.id ? `${control.id}-label` : undefined, text: label });
    const button = control.querySelector("button");
    const valueNode = control.querySelector(".menu-select-value");
    if (button && text.id) {
      button.setAttribute("aria-labelledby", valueNode && valueNode.id ? `${text.id} ${valueNode.id}` : text.id);
    }
    wrap.append(text, control);
    return wrap;
  }
  const wrap = el("label", { class: "field" });
  wrap.append(el("span", { text: label }), control);
  return wrap;
}

export function mountNewChat(parent, hooks) {
  const screen = el("section", { class: "screen picker" });
  const scroller = el("div", { class: "scroller editor-scroll" });
  const error = el("p", { class: "form-error" });
  let mode = "dm";
  let picked = "";

  const chatPanel = el("div", { class: "panel" });
  const roomPanel = el("div", { class: "panel" });
  roomPanel.hidden = true;

  const agents = state.agents.slice();
  if (!agents.length) {
    chatPanel.append(el("p", { class: "empty", text: "Add an agent first." }));
  } else {
    const group = el("div", { class: "choices", role: "radiogroup", "aria-label": "Agent" });
    agents.forEach((agent, index) => {
      const input = el("input", { type: "radio", name: "new-agent", value: agent.id });
      if (index === 0) {
        input.checked = true;
        picked = agent.id;
      }
      input.addEventListener("change", () => {
        if (input.checked) picked = agent.id;
      });
      const choice = el("label", { class: "choice" }, [
        input,
        el("span", { class: "choice-copy" }, [
          el("strong", { text: agent.name || "Agent" }),
          el("span", { text: agent.model || "No model" }),
        ]),
      ]);
      group.append(choice);
    });
    chatPanel.append(el("p", { class: "lede", text: "A direct chat with one agent." }), group);
  }

  const roomName = el("input", {
    id: "room-name",
    type: "text",
    maxlength: "80",
    autocomplete: "off",
    placeholder: "Night shift",
    required: true,
  });
  const reply = menuSelect("room-reply");
  for (const [value, label] of [
    ["first", "First agent replies"],
    ["all", "All agents reply"],
    ["none", "Nobody replies"],
    ["collab", "Collaboration"],
  ]) {
    const option = el("option", { value, text: label });
    reply.append(option);
  }
  const members = el("div", { class: "choices" });
  for (const agent of agents) {
    const input = el("input", { type: "checkbox", value: agent.id });
    members.append(el("label", { class: "choice" }, [
      input,
      el("span", { text: agent.name || "Agent" }),
    ]));
  }
  roomPanel.append(
    el("p", { class: "lede", text: "A room. Pick who is in it and who replies when nobody is @mentioned." }),
    field("Room name", roomName),
    field("Who replies", reply),
    el("p", { class: "set-label", text: "Members" }),
    members,
  );

  function show(next) {
    mode = next;
    chatPanel.hidden = next !== "dm";
    roomPanel.hidden = next !== "room";
    for (const button of seg.querySelectorAll("button")) {
      const on = button.dataset.mode === next;
      button.setAttribute("aria-selected", on ? "true" : "false");
    }
    error.textContent = "";
  }

  const seg = el("div", { class: "seg", role: "tablist", "aria-label": "Chat or room" });
  for (const [value, label] of [["dm", "Chat"], ["room", "Room"]]) {
    const button = el("button", { type: "button", role: "tab", text: label });
    button.dataset.mode = value;
    button.setAttribute("aria-selected", value === "dm" ? "true" : "false");
    button.addEventListener("click", () => show(value));
    seg.append(button);
  }

  const submit = el("button", { type: "button", class: "btn primary", text: "Open chat" });
  submit.addEventListener("click", async () => {
    error.textContent = "";
    let body;
    if (mode === "dm") {
      if (!picked) {
        error.textContent = "Pick an agent.";
        return;
      }
      body = { kind: "dm", agent_ids: [picked] };
    } else {
      const title = roomName.value.trim();
      if (!title) {
        error.textContent = "A room needs a name.";
        roomName.focus();
        return;
      }
      const agentIds = [...members.querySelectorAll("input:checked")].map((input) => input.value);
      body = { kind: "room", title, agent_ids: agentIds, default_reply: reply.value };
    }
    submit.disabled = true;
    submit.textContent = "Opening…";
    try {
      await hooks.onCreate(body);
    } catch (err) {
      error.textContent = err.detail || err.message || "Could not create it";
      submit.disabled = false;
      submit.textContent = mode === "dm" ? "Open chat" : "Open room";
    }
  });

  const replyWatch = () => {
    submit.textContent = mode === "dm" ? "Open chat" : "Open room";
  };
  seg.addEventListener("click", replyWatch);

  scroller.append(seg, chatPanel, roomPanel, error, submit);
  screen.append(screenHeader("New chat", hooks.onBack), scroller);
  parent.append(screen);
  return {
    update() {},
    destroy() { reply.closeMenu(); },
  };
}

function checkboxRow(id, label, checked) {
  const input = el("input", { type: "checkbox", id });
  input.checked = !!checked;
  const row = el("label", { class: "choice" }, [input, el("span", { text: label })]);
  return { row, input };
}

export function mountAgentEditor(parent, hooks) {
  const screen = el("section", { class: "screen editor" });
  const scroller = el("div", { class: "scroller editor-scroll" });
  const error = el("p", { class: "form-error" });
  const saved = el("p", { class: "note" });
  const form = el("form", { class: "editor-form" });
  let dirty = false;
  let loaded = null;
  let meta = null;
  let alive = true;

  const name = el("input", { id: "agent-name", type: "text", maxlength: "80", autocomplete: "name", required: true });
  const personality = el("textarea", { id: "agent-personality", rows: "6", maxlength: "20000" });
  const provider = menuSelect("agent-provider");
  const model = createModelSelect({ id: "agent-model", emptyLabel: "Choose a model", emptyListNote: "No models found for this provider." });
  const modelRefresh = el("button", { type: "button", class: "btn model-refresh-btn", text: "Refresh" });
  const modelFieldWrap = el("div", { class: "model-select-wrap" }, [
    el("div", { class: "model-select-row" }, [model.node, modelRefresh]),
    model.note,
  ]);
  let lastModelProvider = "";
  function loadAgentModels(providerId, selected) {
    lastModelProvider = providerId || "";
    if (!providerId) {
      model.setModels([], selected || "", "Choose a provider to load models.");
      return;
    }
    if (typeof hooks.onLoadModels !== "function") {
      model.setModels([], selected || "", "");
      return;
    }
    modelRefresh.disabled = true;
    model.load(
      () => hooks.onLoadModels(providerId, hooks.agentId || (loaded && loaded.id) || ""),
      selected || "",
      { fallbackNote: "Could not load models for this provider." },
    ).finally(() => {
      modelRefresh.disabled = false;
    });
  }
  modelRefresh.addEventListener("click", () => {
    loadAgentModels(provider.value, model.value);
  });
  provider.addEventListener("change", () => {
    if (provider.value !== lastModelProvider) {
      loadAgentModels(provider.value, "");
    }
  });
  const bridge = menuSelect("agent-bridge");
  const bridgeField = field("Grok Bot", bridge);
  const temperature = el("input", { id: "agent-temperature", type: "number", min: "0", max: "2", step: "0.1" });
  const maxTokens = el("input", { id: "agent-max-tokens", type: "number", min: "16", max: "8192", step: "1" });
  const reply = menuSelect("agent-reply");
  const enabled = el("input", { type: "checkbox", id: "agent-enabled" });
  const unique = el("input", { type: "checkbox", id: "agent-unique" });
  const uniqueRow = el("label", { class: "choice" }, [
    unique,
    el("span", { text: "Keep this agent's own key. Uncheck to use the provider key. The key itself stays on the desktop." }),
  ]);
  const presets = el("div", { class: "chips" });
  const colors = el("div", { class: "chips", role: "radiogroup", "aria-label": "Colour" });
  const tools = el("div", { class: "choices" });
  const backends = el("div", { class: "choices" });
  const backendBlock = el("div", {}, [
    el("p", { class: "set-label", text: "Media backends (first is tried first)" }),
    backends,
  ]);
  let color = "";
  const toolInputs = new Map();
  const backendInputs = [];

  function mark() {
    dirty = true;
    saved.textContent = "";
  }

  function selectedProvider() {
    const id = provider.value;
    return (meta && meta.providers || []).find((item) => item.id === id) || null;
  }

  function syncBridge() {
    const kind = (selectedProvider() || {}).kind;
    bridgeField.hidden = kind !== "bridge";
  }

  function syncMedia() {
    const mediaOn = meta && meta.media_allowed && toolInputs.get("tool_media") && toolInputs.get("tool_media").checked;
    backendBlock.hidden = !mediaOn;
    for (const key of MEDIA_TOOLS) {
      const input = toolInputs.get(key);
      if (!input) continue;
      input.closest(".choice").hidden = !(meta && meta.media_allowed);
      if (meta && !meta.media_allowed) input.checked = false;
    }
  }

  form.addEventListener("input", mark);
  function syncSwarm() {
    const worker = toolInputs.get("swarm_worker");
    if (!worker || !worker.checked) return;
    const swarm = toolInputs.get("tool_swarm");
    const shell = toolInputs.get("swarm_shell");
    if (swarm) swarm.checked = false;
    if (shell) shell.checked = false;
  }

  form.addEventListener("change", () => {
    mark();
    syncSwarm();
    syncBridge();
    syncMedia();
  });

  const submit = el("button", { type: "submit", class: "btn primary", text: hooks.agentId ? "Save agent" : "Add agent" });

  function payload() {
    const flags = {};
    for (const [key, input] of toolInputs) flags[key] = !!input.checked;
    if (flags.swarm_worker) {
      flags.tool_swarm = false;
      flags.swarm_shell = false;
    }
    const body = {
      name: name.value.trim(),
      personality: personality.value,
      provider_id: provider.value,
      model: model.value.trim(),
      avatar_color: color,
      temperature: Number(temperature.value),
      max_tokens: Number(maxTokens.value),
      reply_mode: reply.value,
      enabled: !!enabled.checked,
      toolsets_v: 1,
      ...flags,
    };
    if ((selectedProvider() || {}).kind === "bridge") body.bridge_bot = bridge.value;
    else body.bridge_bot = "";
    if (meta && meta.media_allowed && flags.tool_media) {
      body.media_backends = backendInputs.map((item) => ({ id: item.id, enabled: item.input.checked }));
      body.media_backends_v = 2;
    }
    if (loaded && loaded.unique_key) body.unique_key = !!unique.checked;
    return body;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    error.textContent = "";
    if (!name.value.trim()) {
      error.textContent = "An agent needs a name.";
      name.focus();
      return;
    }
    submit.disabled = true;
    try {
      const savedAgent = await hooks.onSave(payload());
      dirty = false;
      loaded = { ...(loaded || {}), ...savedAgent };
      uniqueRow.hidden = !loaded.unique_key;
      saved.textContent = "Saved";
    } catch (err) {
      error.textContent = err.detail || err.message || "Could not save";
    } finally {
      submit.disabled = false;
    }
  });

  function fill(agent) {
    loaded = agent;
    name.value = agent.name || "";
    personality.value = agent.personality || "";
    model.value = agent.model || "";
    temperature.value = String(agent.temperature ?? 0.7);
    maxTokens.value = String(agent.max_tokens ?? 1024);
    enabled.checked = agent.enabled !== false;
    unique.checked = !!agent.unique_key;
    uniqueRow.hidden = !agent.unique_key;
    color = agent.avatar_color || (meta.colors && meta.colors[0]) || "#7c6df2";
    paintColors();
    const providerId = agent.provider_id || "";
    if ([...provider.options].some((option) => option.value === providerId)) provider.value = providerId;
    const replyId = agent.reply_mode || "auto";
    if ([...reply.options].some((option) => option.value === replyId)) reply.value = replyId;
    for (const [key, input] of toolInputs) input.checked = !!agent[key];
    if (agent.bridge_bot && [...bridge.options].some((option) => option.value === agent.bridge_bot)) {
      bridge.value = agent.bridge_bot;
    }
    const order = Array.isArray(agent.media_backends) ? agent.media_backends : [];
    backends.replaceChildren();
    backendInputs.length = 0;
    const source = order.length ? order : (meta.backends || []).map((item) => ({ id: item.id, enabled: true }));
    for (const item of source) {
      const spec = (meta.backends || []).find((row) => row.id === item.id) || { id: item.id, label: item.id };
      const box = checkboxRow(`backend-${spec.id}`, spec.label || spec.id, item.enabled !== false);
      backends.append(box.row);
      backendInputs.push({ id: spec.id, input: box.input });
    }
    syncBridge();
    syncMedia();
    loadAgentModels(provider.value, agent.model || "");
    dirty = false;
  }

  function paintColors() {
    colors.replaceChildren();
    for (const hex of meta.colors || []) {
      const button = el("button", { type: "button", class: "swatch", "aria-label": hex });
      button.style.background = hex;
      if (hex.toLowerCase() === String(color).toLowerCase()) button.setAttribute("aria-checked", "true");
      button.addEventListener("click", () => {
        color = hex;
        mark();
        paintColors();
      });
      colors.append(button);
    }
  }

  function buildForm() {
    provider.replaceChildren();
    const blank = el("option", { value: "", text: "None" });
    provider.append(blank);
    for (const item of meta.providers || []) {
      provider.append(el("option", { value: item.id, text: item.name || item.kind || item.id }));
    }
    bridge.replaceChildren();
    bridge.append(el("option", { value: "", text: "None" }));
    for (const bot of meta.bots || []) {
      bridge.append(el("option", { value: bot.id, text: bot.name || bot.id }));
    }
    reply.replaceChildren();
    for (const item of meta.reply_modes || []) {
      reply.append(el("option", { value: item.id, text: item.label }));
    }
    presets.replaceChildren();
    for (const preset of meta.presets || []) {
      const button = el("button", { type: "button", class: "chip", text: preset.id });
      button.addEventListener("click", () => {
        personality.value = preset.text || "";
        mark();
      });
      presets.append(button);
    }
    tools.replaceChildren();
    toolInputs.clear();
    for (const tool of meta.tools || []) {
      const box = checkboxRow(tool.id, tool.label, false);
      tools.append(box.row);
      toolInputs.set(tool.id, box.input);
    }
    const helpful = (meta.presets || []).find((item) => item.id === "Helpful");
    fill(loaded || {
      name: "",
      personality: helpful ? helpful.text : "",
      model: "",
      temperature: 0.7,
      max_tokens: 1024,
      reply_mode: "auto",
      enabled: true,
      provider_id: (meta.providers && meta.providers[0] && meta.providers[0].id) || "",
      avatar_color: (meta.colors && meta.colors[0]) || "#7c6df2",
    });
  }

  form.append(
    field("Name", name),
    field("Personality", personality),
    el("p", { class: "set-label", text: "Presets" }),
    presets,
    field("Colour", colors),
    field("Provider", provider),
    bridgeField,
    el("div", { class: "field" }, [el("span", { id: "agent-model-label", text: "Model" }), modelFieldWrap]),
    field("Temperature", temperature),
    field("Max tokens", maxTokens),
    field("Reply", reply),
    el("label", { class: "choice" }, [enabled, el("span", { text: "Enabled" })]),
    uniqueRow,
    el("p", { class: "set-label", text: "Tools" }),
    tools,
    backendBlock,
    error,
    saved,
    submit,
  );
  scroller.append(form);
  screen.append(screenHeader(hooks.agentId ? "Edit agent" : "New agent", hooks.onBack), scroller);
  parent.append(screen);
  scroller.prepend(el("p", { class: "empty", id: "editor-loading", text: "Loading…" }));

  hooks.onLoad().then((result) => {
    if (!alive) return;
    const loading = scroller.querySelector("#editor-loading");
    if (loading) loading.remove();
    meta = result.meta;
    loaded = result.agent;
    buildForm();
  }).catch((err) => {
    if (!alive) return;
    const loading = scroller.querySelector("#editor-loading");
    if (loading) loading.remove();
    error.textContent = err.detail || err.message || "Could not load this agent";
    submit.disabled = true;
  });

  return {
    update() {},
    noteRemote() {
      if (!alive) return;
      if (dirty) {
        saved.textContent = "This agent changed on the desktop. Save will keep what you typed.";
        return;
      }
      hooks.onLoad().then((result) => {
        if (!alive || dirty) return;
        meta = result.meta || meta;
        if (result.agent) fill(result.agent);
      }).catch(() => {});
    },
    destroy() {
      alive = false;
      provider.closeMenu();
      model.closeMenu();
      bridge.closeMenu();
      reply.closeMenu();
    },
  };
}

export function mountRoom(parent, hooks) {
  const screen = el("section", { class: "screen editor" });
  const scroller = el("div", { class: "scroller editor-scroll" });
  const error = el("p", { class: "form-error" });
  const note = el("p", { class: "note", text: "Removing an agent leaves this room's messages." });
  const members = el("div", { class: "choices" });
  const addMenu = menuSelect("room-add-agent");
  const addField = field("Add an agent", addMenu);
  const addButton = el("button", { type: "button", class: "btn primary", text: "Add to room" });
  const addNote = el("p", { class: "note", text: "Every agent is already in this room." });
  addNote.hidden = true;
  const addBlock = el("div", { class: "add-row" }, [
    addField,
    addButton,
    addNote,
  ]);
  const name = el("input", {
    id: "room-title",
    type: "text",
    maxlength: "80",
    autocomplete: "off",
    required: true,
  });
  const rename = el("button", { type: "button", class: "btn primary", text: "Rename" });
  let nameDirty = false;
  let alive = true;

  name.addEventListener("input", () => {
    nameDirty = true;
    error.textContent = "";
  });

  function chat() {
    return state.chats.find((item) => item.id === hooks.chatId) || null;
  }

  function paintMembers(row) {
    members.replaceChildren();
    const ids = row.agent_ids || [];
    if (!ids.length) {
      members.append(el("p", { class: "empty", text: "No agents in this room." }));
    }
    for (const agentId of ids) {
      const agent = state.agents.find((item) => item.id === agentId);
      const label = agent && agent.name ? agent.name : agentId;
      const remove = el("button", { type: "button", class: "text-btn", text: "Remove" });
      remove.setAttribute("aria-label", `Remove ${label}`);
      remove.addEventListener("click", () => {
        confirmChoice({
          title: "Remove agent",
          message: `Remove ${label} from this room? Messages already here stay.`,
          confirmLabel: "Remove",
          onConfirm: () => hooks.onRemove(agentId),
        });
      });
      members.append(el("div", { class: "member-row" }, [
        el("span", { text: label }),
        remove,
      ]));
    }
  }

  function paintAdd(row) {
    const previous = addMenu.value;
    const taken = new Set(row.agent_ids || []);
    const available = state.agents.filter((agent) => agent.id && !taken.has(agent.id));
    addMenu.replaceChildren();
    addMenu.closeMenu();
    if (!available.length) {
      addField.hidden = true;
      addButton.hidden = true;
      addNote.hidden = false;
      return;
    }
    addField.hidden = false;
    addButton.hidden = false;
    addNote.hidden = true;
    for (const agent of available) {
      addMenu.append(el("option", { value: agent.id, text: agent.name || "Agent" }));
    }
    if (available.some((agent) => agent.id === previous)) addMenu.value = previous;
    addButton.disabled = false;
  }

  function update() {
    if (!alive) return;
    const row = chat();
    if (!row) {
      addBlock.hidden = true;
      members.replaceChildren();
      error.textContent = state.loadedLists ? "This room is gone." : "";
      if (!state.loadedLists) note.textContent = "Loading…";
      return;
    }
    note.textContent = "Removing an agent leaves this room's messages.";
    if (!nameDirty && document.activeElement !== name) name.value = row.title || "";
    if (row.kind !== "room") {
      addBlock.hidden = true;
      members.replaceChildren(el("p", { class: "note", text: "Member changes are for rooms." }));
      return;
    }
    addBlock.hidden = false;
    paintMembers(row);
    paintAdd(row);
  }

  rename.addEventListener("click", async () => {
    error.textContent = "";
    const title = name.value.trim();
    if (!title) {
      error.textContent = "A room needs a name.";
      name.focus();
      return;
    }
    rename.disabled = true;
    try {
      await hooks.onRename(title);
      nameDirty = false;
      name.value = title;
    } catch (err) {
      error.textContent = err.detail || err.message || "Could not rename";
    } finally {
      rename.disabled = false;
    }
  });

  addButton.addEventListener("click", async () => {
    error.textContent = "";
    const agentId = addMenu.value;
    if (!agentId) {
      error.textContent = "Pick an agent.";
      return;
    }
    addButton.disabled = true;
    try {
      await hooks.onAdd(agentId);
    } catch (err) {
      error.textContent = err.detail || err.message || "Could not add that agent";
      addButton.disabled = false;
    }
  });


  // --- chat mode and sandbox: the desktop chat-mode list and workspace bar ---
  const settingsError = el("p", { class: "form-error", id: "room-settings-error" });
  const modeMenu = menuSelect("room-chat-mode");
  const modeField = field("Chat mode", modeMenu);
  const modeLabel = modeField.querySelector("span");
  if (modeLabel) modeLabel.hidden = true; // the CHAT MODE heading above already names it
  const modeNote = el("p", { class: "note", id: "room-chat-mode-note" });
  const delegBlock = el("div", { class: "add-row", id: "room-delegation" });
  const workerMenu = menuSelect("room-deleg-worker");
  const delegatorMenu = menuSelect("room-deleg-delegator");
  const rounds = el("input", { id: "room-deleg-rounds", type: "number", min: "1", max: "50", step: "1", inputmode: "numeric" });
  const delegSave = el("button", { type: "button", class: "btn primary", text: "Switch to Delegation" });
  delegBlock.append(
    el("p", { class: "note", text: "Pick a Delegator (and confirm the Worker). The Delegator will ask you what to do, write the brief from your answer, and start the Worker." }),
    field("Worker", workerMenu),
    field("Delegator", delegatorMenu),
    field("Round cap", rounds),
    delegSave,
  );
  delegBlock.hidden = true;
  const sandboxBox = checkboxRow("room-sandbox", "Sandbox", true);
  const sandboxNote = el("p", { class: "note", id: "room-sandbox-note" });
  const workspace = el("input", { id: "room-workspace", type: "text", maxlength: "1024", autocomplete: "off", autocapitalize: "off", spellcheck: "false" });
  const workspaceSave = el("button", { type: "button", class: "btn primary", text: "Set workspace" });
  const workspaceReset = el("button", { type: "button", class: "btn", text: "Reset" });
  const workspaceNote = el("p", { class: "note", text: "The folder this chat's file tools use. Leave it empty for the default." });
  let settings = null;
  let workspaceDirty = false;
  let settingsBusy = false;

  workspace.addEventListener("input", () => { workspaceDirty = true; });

  function settingsFailed(err) {
    settingsError.textContent = (err && (err.detail || err.message)) || "Could not save";
  }

  async function loadSettings() {
    if (!hooks.onLoadSettings) return;
    try {
      settings = await hooks.onLoadSettings();
      settingsError.textContent = "";
    } catch (err) {
      settings = null;
      settingsFailed(err);
    }
    paintSettings();
  }

  async function saveSettings(body) {
    settingsBusy = true;
    settingsError.textContent = "";
    try {
      settings = await hooks.onSaveSettings(body);
      return true;
    } catch (err) {
      settingsFailed(err);
      try { settings = await hooks.onLoadSettings(); } catch { /* keep the last view */ }
      return false;
    } finally {
      settingsBusy = false;
      paintSettings();
    }
  }

  function fillMenu(menu, items, wanted) {
    menu.replaceChildren();
    menu.closeMenu();
    for (const item of items) menu.append(el("option", { value: item.value, text: item.label }));
    if (wanted !== undefined && items.some((item) => item.value === wanted)) menu.value = wanted;
  }

  function paintSettings() {
    if (!alive) return;
    const block = settings !== null;
    for (const node of settingsNodes) {
      if (node !== delegBlock) node.hidden = !block;
    }
    if (!block) {
      delegBlock.hidden = true;
      return;
    }
    const options = (settings.chat_mode_options || []).slice();
    const current = settings.chat_mode || "first";
    if (!options.some((item) => item.value === current)) {
      options.unshift({ value: current, label: settings.chat_mode_note || current });
    }
    if (!settingsBusy) fillMenu(modeMenu, options, current);
    modeMenu.querySelector("button").disabled = settings.chat_mode_enabled === false || settingsBusy;
    modeNote.textContent = settings.chat_mode_note || "";
    modeNote.hidden = !modeNote.textContent;
    const locked = settings.sandbox_locked !== false;
    sandboxBox.input.checked = locked;
    sandboxBox.input.disabled = settingsBusy;
    sandboxNote.textContent = locked
      ? "Locked: file tools stay inside the workspace and the shell is off."
      : "Unlocked: file tools and the shell can reach the whole computer.";
    if (!workspaceDirty && document.activeElement !== workspace) workspace.value = settings.workspace || "";
    workspace.placeholder = settings.workspace_shown || "";
    workspaceReset.disabled = settingsBusy || settings.workspace_is_default === true;
    workspaceSave.disabled = settingsBusy;
  }

  function delegationChoices() {
    const agents = (settings && settings.agents) || [];
    const enabled = agents.filter((agent) => agent.enabled !== false);
    const members = enabled.filter((agent) => agent.member);
    const others = enabled.filter((agent) => !agent.member);
    return members.concat(others).map((agent) => ({
      value: agent.id,
      label: agent.member ? (agent.name || "Agent") : `${agent.name || "Agent"} (add to chat)`,
    }));
  }

  function openDelegation() {
    const choices = delegationChoices();
    const cfg = (settings && settings.delegation) || {};
    fillMenu(workerMenu, choices, cfg.worker_id || undefined);
    const other = choices.find((item) => item.value !== workerMenu.value);
    fillMenu(delegatorMenu, choices, cfg.delegator_id || (other ? other.value : undefined));
    rounds.value = String(cfg.max_rounds || 5);
    delegBlock.hidden = false;
  }

  modeMenu.addEventListener("change", async () => {
    if (!settings) return;
    const value = modeMenu.value;
    if (value === settings.chat_mode && value !== "delegation") return;
    if (value === "delegation") {
      if (settings.delegation && settings.delegation.needs_setup === false && settings.chat_mode !== "delegation") {
        await saveSettings({ chat_mode: "delegation" });
      } else {
        openDelegation();
      }
      return;
    }
    delegBlock.hidden = true;
    await saveSettings({ chat_mode: value });
  });

  delegSave.addEventListener("click", async () => {
    const count = Number(rounds.value);
    if (!Number.isInteger(count) || count < 1 || count > 50) {
      settingsError.textContent = "Round cap must be a whole number from 1 to 50.";
      return;
    }
    const ok = await saveSettings({
      chat_mode: "delegation",
      delegation: { worker_id: workerMenu.value, delegator_id: delegatorMenu.value, max_rounds: count },
    });
    if (ok) delegBlock.hidden = true;
  });

  sandboxBox.input.addEventListener("change", () => {
    if (!settings) return;
    const wantLocked = sandboxBox.input.checked;
    if (wantLocked) {
      saveSettings({ sandbox_locked: true });
      return;
    }
    sandboxBox.input.checked = true;
    confirmChoice({
      title: "Turn the sandbox off?",
      message: "Unlocked: file tools and the shell can reach the whole computer.",
      confirmLabel: "Turn off",
      onConfirm: () => saveSettings({ sandbox_locked: false, confirm_unlock: true }),
    });
  });

  workspaceSave.addEventListener("click", async () => {
    const ok = await saveSettings({ workspace: workspace.value.trim() });
    if (ok) workspaceDirty = false;
    paintSettings();
  });
  workspaceReset.addEventListener("click", async () => {
    const ok = await saveSettings({ workspace: "" });
    if (ok) workspaceDirty = false;
    paintSettings();
  });

  const settingsNodes = [
    el("p", { class: "set-label", text: "Chat mode" }),
    modeField,
    modeNote,
    delegBlock,
    el("p", { class: "set-label", text: "Sandbox" }),
    sandboxBox.row,
    sandboxNote,
    field("Workspace", workspace),
    workspaceNote,
    workspaceSave,
    workspaceReset,
    settingsError,
  ];
  scroller.append(
    field("Room name", name),
    rename,
    error,
    el("p", { class: "set-label", text: "Members" }),
    note,
    members,
    addBlock,
    ...settingsNodes,
  );
  screen.append(screenHeader("Room", hooks.onBack), scroller);
  parent.append(screen);
  update();
  loadSettings();
  return {
    update() {
      update();
      if (settings && !settingsBusy) loadSettings();
    },
    destroy() {
      alive = false;
      addMenu.closeMenu();
      modeMenu.closeMenu();
      workerMenu.closeMenu();
      delegatorMenu.closeMenu();
    },
  };
}
