// Service worker: deja la app usable sin conexión después de la primera visita.
// - Interfaz y runtime (CACHE_APP): se guardan al instalar. La interfaz se pide primero a la red
//   (3 s de límite) y, sin conexión, sale de la caché; el runtime sale siempre de la caché.
// - Modelos (CACHE_MODELO): PVTv2 y SAM, los guarda app.js al descargarlos; aquí solo se sirven
//   desde la caché (también al Web Worker de SAM).
// Subir VERSION cuando cambie la lista de archivos.
const VERSION = "v3"; // v3: sam.mjs y sam_worker.js (SAM en la planta); subir solo si cambia ARCHIVOS
const CACHE_APP = `coffee-leaf-app-${VERSION}`;
const CACHE_MODELO = "coffee-leaf-modelo-v1"; // mismo nombre que en app.js
const ARCHIVOS = [
  "index.html",
  "app.js",
  "procesamiento.mjs",
  "hojas.mjs",
  "sam.mjs",
  "sam_worker.js",
  "estilos.css",
  "manifest.webmanifest",
  "iconos/icono-192.png",
  "iconos/apple-touch-icon.png",
  "modelo/pvtv2_384_s43.json",
  "vendor/ort.wasm.min.mjs",
  "vendor/ort-wasm-simd-threaded.mjs",
  "vendor/ort-wasm-simd-threaded.wasm",
  "vendor/ort.webgpu.min.mjs",
  "vendor/ort-wasm-simd-threaded.asyncify.mjs",
  "vendor/ort-wasm-simd-threaded.asyncify.wasm",
];

self.addEventListener("install", (ev) => {
  ev.waitUntil(caches.open(CACHE_APP).then((c) => c.addAll(ARCHIVOS)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (ev) => {
  ev.waitUntil((async () => {
    for (const nombre of await caches.keys()) {
      if (nombre.startsWith("coffee-leaf-app-") && nombre !== CACHE_APP) await caches.delete(nombre);
    }
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (ev) => {
  const req = ev.request;
  const url = new URL(req.url);
  if (req.method !== "GET" || url.origin !== location.origin) return;
  // La verificación (17 MB, solo para pruebas) no se guarda: siempre de la red
  if (url.pathname.includes("/verificacion/")) return;

  if (url.pathname.endsWith(".onnx")) {
    // El modelo: solo desde la caché que llena app.js; si no está, la red (app.js lo guarda)
    ev.respondWith(caches.open(CACHE_MODELO).then((c) => c.match(req)).then((r) => r || fetch(req)));
    return;
  }

  // Runtime (vendor/, ~43 MB, no cambia): caché primero
  if (url.pathname.includes("/vendor/")) {
    ev.respondWith(caches.open(CACHE_APP).then(async (cache) => {
      const guardada = await cache.match(req, { ignoreSearch: true });
      if (guardada) return guardada;
      const resp = await fetch(req);
      if (resp.ok) cache.put(req, resp.clone());
      return resp;
    }));
    return;
  }

  // Interfaz (html, js, css): primero la red, con 3 s de límite, para que una versión nueva se vea
  // en la primera apertura; sin conexión o si el PC no responde, la copia guardada.
  ev.respondWith((async () => {
    const cache = await caches.open(CACHE_APP);
    const clave = req.mode === "navigate" ? "index.html" : req; // "/", "/?ep=…" e "index.html" son la misma página
    try {
      const control = new AbortController();
      const plazo = setTimeout(() => control.abort(), 3000);
      // Por URL: una petición de navegación no admite opciones nuevas (signal) en fetch(req, …)
      const resp = await fetch(req.url, { signal: control.signal, cache: "no-cache", credentials: "same-origin" });
      clearTimeout(plazo);
      if (resp.ok && !resp.redirected) await cache.put(clave, resp.clone());
      return resp;
    } catch {
      const guardada = await cache.match(clave, { ignoreSearch: true });
      if (guardada) return guardada;
      throw new Error("sin conexión y sin copia guardada");
    }
  })());
});
