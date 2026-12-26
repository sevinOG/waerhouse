// Shared model dropdown helper for mobile_web (Agent editor, Trading AI picker, Eche tab).
// Uses menuSelect (button + sheet) instead of native <select>, which fails to open reliably in
// Android Chrome and the APK WebView. Handles async loading, sequence-token cancellation,
// preserving the saved value even when absent from the server list, and surfacing errors.
import { el } from "./dom.js";
import { menuSelect } from "./manage.js";

export function createModelSelect({
  id,
  emptyLabel = "",
  emptyValue = "",
  loadingLabel = "Loading models…",
  emptyListNote = "No models returned for this provider.",
} = {}) {
  const select = menuSelect(id);
  const note = el("p", { class: "model-select-note", "aria-live": "polite" });
  let seq = 0;

  function renderOptions(items, selected, { loading = false } = {}) {
    select.replaceChildren();
    const seen = new Set();
    const add = (value, label, disabled = false) => {
      const opt = el("option", { value, text: label });
      if (disabled) opt.disabled = true;
      select.append(opt);
    };
    if (emptyLabel) {
      add(emptyValue, emptyLabel);
      seen.add(emptyValue);
    }
    const cleanSelected = String(selected || "").trim();
    const list = [];
    for (const raw of items || []) {
      const name = String(raw || "").trim();
      if (!name || seen.has(name)) continue;
      seen.add(name);
      list.push(name);
      add(name, name);
    }
    if (cleanSelected && !seen.has(cleanSelected)) {
      add(cleanSelected, cleanSelected);
      seen.add(cleanSelected);
    }
    if (loading) {
      add("__loading__", loadingLabel, true);
    }
    if (cleanSelected) {
      select.value = cleanSelected;
    } else if (emptyLabel) {
      select.value = emptyValue;
    } else if (list.length) {
      select.value = list[0];
    } else {
      select.value = "";
    }
  }

  async function load(fetcher, selected = "", { fallbackNote = "" } = {}) {
    const token = ++seq;
    const saved = String(selected || "").trim();
    note.textContent = "";
    renderOptions([], saved, { loading: true });
    try {
      const data = await fetcher();
      if (token !== seq) return null;
      const models = Array.isArray(data && data.models) ? data.models : [];
      const target = saved || String((data && data.current) || "").trim();
      renderOptions(models, target, { loading: false });
      const msg = String((data && (data.error || data.note)) || "").trim();
      if (msg) {
        note.textContent = msg;
      } else if (!models.length && !saved) {
        note.textContent = emptyListNote;
      } else {
        note.textContent = "";
      }
      return data;
    } catch (error) {
      if (token !== seq) return null;
      renderOptions([], saved, { loading: false });
      note.textContent = (error && (error.detail || error.message)) || fallbackNote || "Could not load models.";
      return null;
    }
  }

  function setModels(items, selected = "", noteText = "") {
    ++seq;
    renderOptions(items, selected, { loading: false });
    note.textContent = String(noteText || "").trim();
  }

  return {
    node: select,
    note,
    load,
    setModels,
    closeMenu() {
      select.closeMenu();
    },
    get value() {
      return select.value;
    },
    set value(v) {
      const next = String(v ?? "");
      if (next && ![...select.options].some((o) => o.value === next)) {
        select.append(el("option", { value: next, text: next }));
      }
      select.value = next;
    },
  };
}
