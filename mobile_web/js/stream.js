/** WebSocket with backoff. Auth is the first frame so the token stays out of the URL. */

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function connectStream({ url, token, onEvent, onStatus, onUnauthorized }) {
  let stopped = false;
  let attempt = 0;
  let socket = null;

  function endpoint() {
    const parsed = new URL(url());
    parsed.protocol = parsed.protocol === "https:" ? "wss:" : "ws:";
    parsed.pathname = "/api/v1/stream";
    parsed.search = "";
    parsed.hash = "";
    return parsed.toString();
  }

  function runOnce() {
    return new Promise((resolve, reject) => {
      const authToken = token();
      if (!authToken) {
        reject(Object.assign(new Error("unauthorized"), { auth: true }));
        return;
      }
      let sock;
      try {
        sock = new WebSocket(endpoint());
      } catch (error) {
        reject(error);
        return;
      }
      socket = sock;
      let hello = false;
      let settled = false;
      let lastRx = Date.now();
      const helloTimer = setTimeout(() => {
        try { sock.close(); } catch { /* already closing */ }
      }, 8000);
      const watchdog = setInterval(() => {
        if (hello && Date.now() - lastRx > 45000) {
          try { sock.close(); } catch { /* already closing */ }
        }
      }, 5000);

      const finish = (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(helloTimer);
        clearInterval(watchdog);
        if (socket === sock) socket = null;
        if (error) reject(error);
        else resolve();
      };

      sock.onopen = () => {
        sock.send(JSON.stringify({ type: "auth", token: token() }));
      };
      sock.onmessage = (event) => {
        lastRx = Date.now();
        let message;
        try {
          message = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!message || typeof message !== "object") return;
        if (message.type === "hello") {
          hello = true;
          clearTimeout(helloTimer);
          attempt = 0;
          onStatus("open");
        }
        if (message.type === "ping" && sock.readyState === WebSocket.OPEN) {
          sock.send(JSON.stringify({ type: "pong" }));
          return;
        }
        onEvent(message);
      };
      sock.onerror = () => {};
      sock.onclose = (event) => {
        if (!hello && (event.code === 1008 || event.code === 4001 || event.code === 4401)) {
          finish(Object.assign(new Error("unauthorized"), { auth: true }));
          return;
        }
        finish();
      };
    });
  }

  async function loop() {
    while (!stopped) {
      if (!token()) {
        onUnauthorized();
        return;
      }
      onStatus(attempt === 0 ? "connecting" : "reconnecting");
      try {
        await runOnce();
      } catch (error) {
        if (stopped) return;
        if (error && (error.auth || error.status === 401)) {
          onUnauthorized();
          return;
        }
      }
      if (stopped) return;
      attempt += 1;
      const delay = Math.min(20000, 500 * 2 ** Math.min(attempt, 5));
      onStatus(navigator.onLine === false ? "offline" : "reconnecting");
      await sleep(delay + Math.floor(Math.random() * 300));
    }
  }

  loop();
  return {
    stop() {
      stopped = true;
      if (socket) {
        try { socket.close(1000, "bye"); } catch { /* ignore */ }
      }
    },
  };
}
