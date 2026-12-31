/* App shell only. API calls are never intercepted and never cached. */

const CACHE = "waerhouse-shell-v26";
const SHELL = [
  "/",
  "/index.html",
  "/css/app.css",
  "/js/main.js",
  "/js/keyboard.js",
  "/js/manage.js",
  "/js/model_select.js",
  "/js/screens.js",
  "/js/api.js",
  "/js/state.js",
  "/js/stream.js",
  "/js/markdown.js",
  "/js/dom.js",
  "/js/eche.js",
  "/js/resources.js",
  "/js/status.js",
  "/manifest.webmanifest",
  "/sw.js",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/icons/icon-maskable-512.png",
  "/icons/apple-touch-icon.png",
];

function isShell(pathname) {
  return SHELL.includes(pathname);
}

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    try {
      const response = await fetch(request);
      if (response && response.ok && (isShell(url.pathname) || request.mode === "navigate")) {
        await cache.put(request, response.clone());
        if (request.mode === "navigate") await cache.put("/index.html", response.clone());
      }
      return response;
    } catch (error) {
      const hit = await cache.match(request);
      if (hit) return hit;
      if (request.mode === "navigate") {
        const index = (await cache.match("/index.html")) || (await cache.match("/"));
        if (index) return index;
      }
      throw error;
    }
  })());
});
