export class ApiError extends Error {
  constructor(status, code, detail) {
    super(detail || code || (status ? `HTTP ${status}` : "Network error"));
    this.name = "ApiError";
    this.status = status;
    this.code = code || "";
    this.detail = detail || this.message;
  }
}

export function normalizeServer(input) {
  const parsed = new URL(String(input || "").trim());
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Server URL must start with http:// or https://");
  }
  if (parsed.username || parsed.password) {
    throw new Error("Leave the pairing code in the code field");
  }
  return parsed.origin;
}

export function createApi({ getServer, getToken, onUnauthorized }) {
  async function request(method, path, body, { auth = true, form = false } = {}) {
    const headers = { Accept: "application/json" };
    const token = auth ? getToken() : "";
    if (token) headers.Authorization = `Bearer ${token}`;
    if (/WaerhouseAndroid\//.test(navigator.userAgent || "")) headers["X-Waerhouse-Phone"] = "1";
    let payload;
    if (form) {
      payload = body;
    } else if (body !== undefined) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(getServer() + path, {
        method,
        headers,
        body: payload,
        cache: "no-store",
      });
    } catch {
      throw new ApiError(0, "network", "Can't reach the server");
    }
    const text = await response.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }
    }
    if (response.status === 401 && auth) {
      onUnauthorized();
      throw new ApiError(401, data?.error || "unauthorized", data?.detail || "Sign in again");
    }
    if (!response.ok) {
      throw new ApiError(response.status, data?.error || "error", data?.detail || response.statusText);
    }
    return data;
  }

  return {
    health() {
      return request("GET", "/api/v1/health", undefined, { auth: false });
    },
    pair(code, deviceName) {
      return request("POST", "/api/v1/pair", { code, device_name: deviceName }, { auth: false });
    },
    me() {
      return request("GET", "/api/v1/me");
    },
    appUpdate() {
      return request("GET", "/api/v1/update");
    },
    startAppUpdate() {
      return request("POST", "/api/v1/update", { confirm: true });
    },
    rollbackAppUpdate() {
      return request("POST", "/api/v1/update/rollback", { confirm: true });
    },
    dismissAppUpdate() {
      return request("POST", "/api/v1/update/dismiss", {});
    },
    echeStatus() {
      return request("GET", "/api/v1/eche/status");
    },
    echeRun() {
      return request("POST", "/api/v1/eche/run", { confirm: true });
    },
    echeStop() {
      return request("POST", "/api/v1/eche/stop", { confirm: true });
    },
    echeFeed(since, kinds) {
      const q = new URLSearchParams();
      if (since) q.set("since", since);
      if (kinds) q.set("kinds", kinds);
      const tail = q.toString();
      return request("GET", `/api/v1/eche/feed${tail ? `?${tail}` : ""}`);
    },
    echeVersions(refresh) {
      return request("GET", "/api/v1/eche/versions" + (refresh ? "?refresh=1" : ""));
    },
    echeVersionStatus() {
      return request("GET", "/api/v1/eche/versions/status");
    },
    echeVersionSwitch(commit) {
      return request("POST", "/api/v1/eche/versions/switch", { confirm: true, commit });
    },
    echeVersionPrevious() {
      return request("POST", "/api/v1/eche/versions/previous", { confirm: true });
    },
    echeModels({ slot, refresh } = {}) {
      const q = new URLSearchParams();
      if (slot) q.set("slot", slot);
      if (refresh) q.set("refresh", "1");
      const tail = q.toString();
      return request("GET", `/api/v1/eche/models${tail ? `?${tail}` : ""}`);
    },
    echeSetModel(model, slot) {
      const body = { model };
      if (slot) body.slot = slot;
      return request("POST", "/api/v1/eche/model", body);
    },
    echeVoice() {
      return request("GET", "/api/v1/eche/voice");
    },
    echeVoiceSet(body) {
      return request("POST", "/api/v1/eche/voice", { action: "set", ...(body || {}) });
    },
    echeVoiceLeave(guildId) {
      return request("POST", "/api/v1/eche/voice", { action: "leave", guild_id: guildId });
    },
    echeReasoning({ slot } = {}) {
      const q = new URLSearchParams();
      if (slot) q.set("slot", slot);
      const tail = q.toString();
      return request("GET", `/api/v1/eche/reasoning${tail ? `?${tail}` : ""}`);
    },
    echeSetReasoning(enabled, slot) {
      const body = { enabled: !!enabled };
      if (slot) body.slot = slot;
      return request("POST", "/api/v1/eche/reasoning", body);
    },
    request(method, path, body) {
      return request(method, path, body);
    },
    extensions() {
      return request("GET", "/api/v1/extensions");
    },
    extensionHealth(id) {
      return request("GET", `/api/v1/extensions/${encodeURIComponent(id)}/health`);
    },
    resources() {
      return request("GET", "/api/v1/resources");
    },
    queue() {
      return request("GET", "/api/v1/queue");
    },
    mediaLibItems(kind = "all") {
      return request("GET", `/api/v1/media-lib/items?kind=${encodeURIComponent(kind)}`);
    },
    mediaLibUpload(file) {
      const form = new FormData();
      form.append("file", file, file.name || "upload.mp4");
      return request("POST", "/api/v1/media-lib/upload", form);
    },
    mediaLibDelete(itemId) {
      return request("DELETE", `/api/v1/media-lib/items/${encodeURIComponent(itemId)}`);
    },
    mediaLibJobs() {
      return request("GET", "/api/v1/media-lib/jobs");
    },
    mediaLibCancelJob(jobId) {
      return request("POST", `/api/v1/media-lib/jobs/${encodeURIComponent(jobId)}/cancel`);
    },
    mediaLibEdls() {
      return request("GET", "/api/v1/media-lib/edls");
    },
    mediaLibApproveEdl(edlId, body = {}) {
      return request("POST", `/api/v1/media-lib/edls/${encodeURIComponent(edlId)}/approve`, body);
    },
    mediaLibRejectEdl(edlId) {
      return request("POST", `/api/v1/media-lib/edls/${encodeURIComponent(edlId)}/reject`);
    },
    agents() {
      return request("GET", "/api/v1/agents");
    },
    agentEditor() {
      return request("GET", "/api/v1/agent-editor");
    },
    providerModels(providerId, agentId) {
      const q = agentId ? `?agent_id=${encodeURIComponent(agentId)}` : "";
      return request("GET", `/api/v1/providers/${encodeURIComponent(providerId)}/models${q}`);
    },
    agent(agentId) {
      return request("GET", `/api/v1/agents/${encodeURIComponent(agentId)}`);
    },
    createAgent(body) {
      return request("POST", "/api/v1/agents", body);
    },
    updateAgent(agentId, body) {
      return request("PATCH", `/api/v1/agents/${encodeURIComponent(agentId)}`, body);
    },
    chats() {
      return request("GET", "/api/v1/chats");
    },
    createChat(body) {
      return request("POST", "/api/v1/chats", body);
    },
    deleteChat(chatId) {
      return request("DELETE", `/api/v1/chats/${encodeURIComponent(chatId)}`);
    },
    renameChat(chatId, title) {
      return request("PATCH", `/api/v1/chats/${encodeURIComponent(chatId)}`, { title });
    },
    addMember(chatId, agentId) {
      return request("POST", `/api/v1/chats/${encodeURIComponent(chatId)}/members`, { agent_id: agentId });
    },
    roomSettings(chatId) {
      return request("GET", `/api/v1/chats/${encodeURIComponent(chatId)}/settings`).then((data) => data && data.settings);
    },
    saveRoomSettings(chatId, body) {
      return request("PATCH", `/api/v1/chats/${encodeURIComponent(chatId)}/settings`, body).then((data) => data && data.settings);
    },
    removeMember(chatId, agentId) {
      return request("DELETE", `/api/v1/chats/${encodeURIComponent(chatId)}/members/${encodeURIComponent(agentId)}`);
    },
    messages(chatId, { before, limit = 50 } = {}) {
      const query = new URLSearchParams();
      query.set("limit", String(limit));
      if (before) query.set("before", before);
      return request("GET", `/api/v1/chats/${encodeURIComponent(chatId)}/messages?${query}`);
    },
    toolRuns(chatId) {
      return request("GET", `/api/v1/chats/${encodeURIComponent(chatId)}/tools`);
    },
    toolCalls(chatId, runId) {
      return request("GET", `/api/v1/chats/${encodeURIComponent(chatId)}/tools/${encodeURIComponent(runId)}`);
    },
    chatMedia(chatId) {
      return request("GET", `/api/v1/chats/${encodeURIComponent(chatId)}/media`);
    },
    send(chatId, text, clientId, files) {
      const path = `/api/v1/chats/${encodeURIComponent(chatId)}/messages`;
      if (files && files.length) {
        const form = new FormData();
        form.append("text", text || "");
        form.append("client_id", clientId || "");
        for (const file of files) form.append("file", file, file.name || "file");
        return request("POST", path, form, { form: true });
      }
      return request("POST", path, {
        text,
        client_id: clientId,
      });
    },
    stop(chatId) {
      return request("POST", `/api/v1/chats/${encodeURIComponent(chatId)}/stop`);
    },
    async mediaBlob(url) {
      const absolute = new URL(url, `${getServer()}/`).toString();
      const headers = {};
      const token = getToken();
      if (token) headers.Authorization = `Bearer ${token}`;
      let response;
      try {
        response = await fetch(absolute, { headers, cache: "no-store" });
      } catch {
        throw new ApiError(0, "network", "Can't reach the server");
      }
      if (response.status === 401) {
        onUnauthorized();
        throw new ApiError(401, "unauthorized", "Sign in again");
      }
      if (!response.ok) throw new ApiError(response.status, "media", "Attachment failed to load");
      return response.blob();
    },
    standaloneMigration() {
      return request("GET", "/api/v1/standalone/migration");
    },
    standaloneMigrationDismiss(apps) {
      return request("POST", "/api/v1/standalone/migration/dismiss", { apps: apps || null });
    },
    standaloneInstallStart(appId) {
      return request("POST", `/api/v1/standalone/install/${encodeURIComponent(appId)}`, {});
    },
    standaloneInstallStatus(appId) {
      return request("GET", `/api/v1/standalone/install/${encodeURIComponent(appId)}`);
    },
  };
}
