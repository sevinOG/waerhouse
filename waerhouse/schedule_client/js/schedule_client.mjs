/** Scheduling client for an Android WebView or APK. HTTP + SSE, protocol v1. */

const PROTOCOL_VERSION = 1;

function redact(text) {
  return String(text || "")
    .replace(/(bearer\s+)[^\s'",}]+/gi, "$1[redacted]")
    .replace(/("?(?:token|sig|signature)"?\s*[:=]\s*"?)[^"\s,}]+/gi, "$1[redacted]")
    .replace(/[0-9a-fA-F]{64}/g, "[redacted]");
}

function originToHint(origin) {
  if (!origin || typeof origin !== "object") return null;
  const hint = {};
  const channel = origin.discord_channel_id || origin.channel_id;
  const message = origin.discord_message_id || origin.message_id;
  if (channel || message) {
    hint.platform = "discord";
    if (channel) hint.channel_id = String(channel);
    if (message) hint.message_id = String(message);
  } else if (origin.room_id) {
    hint.platform = "waerhouse";
    hint.channel_id = String(origin.room_id);
  }
  return Object.keys(hint).length ? hint : null;
}

const KIND_RESOURCE = { chat: "gpu", media: "gpu", asset: "cpu", summary: "cpu" };

export class ScheduleError extends Error {
  constructor(code, detail, retryable = false) {
    super(detail || code);
    this.code = code;
    this.detail = detail || code;
    this.retryable = !!retryable;
  }
}

export class Job {
  constructor(client, record, clientReqId) {
    this.client = client;
    this.record = record || {};
    this.job_id = String(this.record.job_id || "");
    this.client_req_id = clientReqId;
    this._events = [];
    this._waiters = [];
    this._terminal = null;
  }

  _push(event) {
    if (this._terminal) return;
    if (event.type === "done" || event.type === "error") this._terminal = event;
    const waiter = this._waiters.shift();
    if (waiter) waiter(event);
    else this._events.push(event);
  }

  async *events() {
    while (true) {
      const event = this._events.length
        ? this._events.shift()
        : await new Promise((resolve) => this._waiters.push(resolve));
      yield event;
      if (event.type === "done" || event.type === "error") return;
    }
  }

  async cancel({ userStop = false } = {}) {
    return this.client.cancel(this, { userStop });
  }
}

export class SchedulerClient {
  constructor(baseUrl, token, { clientId = "trade", log = null } = {}) {
    this.baseUrl = String(baseUrl || "").replace(/\/$/, "");
    this._token = String(token || "");
    this.clientId = clientId;
    this._log = log;
    this._jobs = new Map();
    this._waitHandlers = [];
    this._clearHandlers = [];
    this._closed = false;
    this.heartbeatIntervalS = 10;
    this._timers = [];
    this._abort = null;
  }

  on_wait(handler) {
    this._waitHandlers.push(handler);
  }

  on_clear_idle_weights(handler) {
    this._clearHandlers.push(handler);
  }

  _headers(extra = {}) {
    return {
      Authorization: `Bearer ${this._token}`,
      Accept: "application/json",
      "Content-Type": "application/json; charset=utf-8",
      ...extra,
    };
  }

  async _request(method, path, body) {
    const resp = await fetch(this.baseUrl + path, {
      method,
      headers: this._headers(),
      body: body == null ? undefined : JSON.stringify(body),
    });
    const payload = await resp.json().catch(() => ({}));
    if (resp.status === 401) throw new ScheduleError("unauthorized", payload.detail || "unauthorized");
    if (resp.status >= 400) {
      throw new ScheduleError(payload.error || "internal-error", payload.detail || "", payload.retryable);
    }
    return { status: resp.status, body: payload };
  }

  async start() {
    if (!this._token) throw new ScheduleError("unauthorized", "missing pairing token");
    const { body } = await this._request("POST", "/api/v1/clients/register", {
      client_id: this.clientId,
      kind: this.clientId === "eche" || this.clientId === "trade" ? this.clientId : "other",
      protocol_version: PROTOCOL_VERSION,
      capabilities: ["gpu", "cpu", "clear-idle-weights", "wait-timers"],
    });
    this.heartbeatIntervalS = Number(body.heartbeat_interval_s || 10);
    this._listen();
    return body;
  }

  async close() {
    this._closed = true;
    for (const timer of this._timers) clearTimeout(timer);
    this._timers = [];
    if (this._abort) this._abort.abort();
    try {
      await this._request("DELETE", `/api/v1/clients/${this.clientId}`, null);
    } catch (_err) {
      /* ignore */
    }
  }

  async schedule(kind, origin, priority = 0, extra = {}) {
    const reqId = extra.client_req_id || crypto.randomUUID().replace(/-/g, "");
    const body = {
      client_id: this.clientId,
      resource: extra.resource || KIND_RESOURCE[kind] || "gpu",
      model: extra.model || "",
      priority: Number(priority || 0),
      label: extra.label || kind,
      idempotency_key: reqId,
    };
    const hint = originToHint(origin);
    if (hint) body.channel_hint = hint;
    if (extra.est_vram_mb != null) body.estimated_vram_bytes = Math.round(Number(extra.est_vram_mb) * 1024 * 1024);
    const { body: record } = await this._request("POST", "/api/v1/jobs", body);
    const job = new Job(this, record, reqId);
    this._jobs.set(job.job_id, job);
    if (record.state === "queued") {
      const queued = {
        type: "queued",
        job_id: job.job_id,
        client_req_id: reqId,
        position: record.position,
        eta_s: record.eta_s,
      };
      job._push(queued);
      this._fireWait(queued);
    } else if (record.state === "granted" || record.state === "running") {
      await this._onGranted(job, record);
    }
    return job;
  }

  async cancel(job, { userStop = false } = {}) {
    if (!userStop) throw new ScheduleError("invalid-request", "cancel is sent only on explicit user Stop");
    const jobId = typeof job === "string" ? job : job.job_id;
    return (await this._request("POST", `/api/v1/jobs/${jobId}/cancel`, { client_id: this.clientId })).body;
  }

  async release(job, outcome = "completed") {
    const { body } = await this._request("POST", `/api/v1/jobs/${job.job_id}/release`, {
      client_id: this.clientId,
      lease_id: job.record.lease_id,
      outcome,
    });
    job._push(
      outcome === "completed"
        ? { type: "done", job_id: job.job_id }
        : { type: "error", job_id: job.job_id, code: "internal-error", message: outcome, retryable: true },
    );
    return body;
  }

  async _listen() {
    try {
      this._abort = new AbortController();
      const resp = await fetch(
        `${this.baseUrl}/api/v1/events?client_id=${encodeURIComponent(this.clientId)}&topics=jobs,commands`,
        { headers: this._headers({ Accept: "text/event-stream" }), signal: this._abort.signal },
      );
      if (!resp.ok || !resp.body) return;
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (!this._closed) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop();
        for (const block of parts) {
          let data = "";
          let eventName = "message";
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            if (line.startsWith("data:")) data += line.slice(5).trim();
          }
          if (!data) continue;
          try {
            const payload = JSON.parse(data);
            if (!payload.event) payload.event = eventName;
            await this._dispatch(payload);
          } catch (_err) {
            /* skip bad frames */
          }
        }
      }
    } catch (err) {
      if (this._log) this._log("warning", redact(String(err && err.message ? err.message : err)));
    }
  }

  async _dispatch(envelope) {
    const name = envelope.event || envelope.type;
    const data = envelope.data && typeof envelope.data === "object" ? envelope.data : envelope;
    const job = this._jobs.get(String(data.job_id || ""));
    if (name === "job.queued" || name === "job.wait_timer") {
      const event = {
        type: "queued",
        job_id: data.job_id,
        client_req_id: job ? job.client_req_id : null,
        position: data.position,
        eta_s: data.eta_s,
        channel_hint: data.channel_hint,
      };
      if (job) job._push(event);
      this._fireWait(event);
    } else if (name === "job.granted" && job) {
      await this._onGranted(job, data);
    } else if (name === "job.failed" && job) {
      job._push({
        type: "error",
        job_id: job.job_id,
        code: data.error_code || "internal-error",
        message: data.detail || "",
        retryable: !!data.retryable,
      });
    } else if (name === "job.released" && job) {
      job._push({ type: "done", job_id: job.job_id });
    } else if (name === "command.clear_idle_weights") {
      await this._onClear(data);
    }
  }

  async _onGranted(job, data) {
    job.record.lease_id = data.lease_id || job.record.lease_id;
    const { body } = await this._request("POST", `/api/v1/jobs/${job.job_id}/ack`, {
      client_id: this.clientId,
      lease_id: job.record.lease_id,
    });
    job.record.started_at = body.started_at;
    job._push({ type: "started", job_id: job.job_id, started_at: body.started_at });
    this._heartbeat(job);
  }

  _heartbeat(job) {
    const tick = async () => {
      if (this._closed || job._terminal) return;
      try {
        await this._request("POST", `/api/v1/jobs/${job.job_id}/heartbeat`, {
          client_id: this.clientId,
          lease_id: job.record.lease_id,
          state: "running",
        });
      } catch (_err) {
        return;
      }
      this._timers.push(setTimeout(tick, Math.max(200, this.heartbeatIntervalS * 1000)));
    };
    this._timers.push(setTimeout(tick, Math.max(200, this.heartbeatIntervalS * 1000)));
  }

  async _onClear(data) {
    let result = { status: "ok", freed_vram_bytes: 0, unloaded_models: [] };
    for (const handler of this._clearHandlers) {
      const outcome = await handler(data);
      if (outcome && typeof outcome === "object") {
        result = {
          status: outcome.status || (outcome.unloaded === false ? "busy" : "ok"),
          freed_vram_bytes:
            outcome.freed_vram_bytes != null
              ? outcome.freed_vram_bytes
              : Math.round(Number(outcome.freed_mb || 0) * 1024 * 1024),
          unloaded_models: outcome.unloaded_models || [],
          detail: outcome.detail || outcome.reason || "",
        };
        break;
      }
    }
    if (data.command_id) {
      await this._request("POST", `/api/v1/commands/${data.command_id}/ack`, {
        client_id: this.clientId,
        ...result,
      });
    }
  }

  _fireWait(event) {
    for (const handler of this._waitHandlers) {
      try {
        handler(event);
      } catch (_err) {
        /* ignore */
      }
    }
  }
}

export async function run_when_started(job, fn) {
  for await (const event of job.events()) {
    if (event.type === "queued") continue;
    if (event.type === "error") throw new ScheduleError(event.code, event.message, event.retryable);
    if (event.type === "started") {
      const result = await fn();
      await job.client.release(job, "completed");
      return result;
    }
  }
  throw new ScheduleError("client-disconnected", "job ended before start", true);
}
