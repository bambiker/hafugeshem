// Network first, so the radar data is always the newest available; the cache is only a fallback offline.
const CACHE = "hafugeshem-v82";
const SHELL = ["./", "index.html", "app.js", "leaflet/leaflet.js", "leaflet/leaflet.css", "manifest.webmanifest", "icon-192.png", "icon-512.png"];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET" || new URL(req.url).origin !== location.origin || req.headers.has("range")) return;   // the backup map is read in pieces
  // the forecast's address is spelled differently every minute (index.html, dataUrl): keep it under one name
  const key = decodeURIComponent(new URL(req.url).pathname).endsWith("/data/nowcast.json") ? "data/nowcast.json" : req;
  e.respondWith(
    fetch(req).then(res => {
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(key, copy)); }
      return res;
    }).catch(() => caches.match(key))
  );
});
