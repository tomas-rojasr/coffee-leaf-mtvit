// Service worker: deja la app usable sin conexión.
// - Al instalarse guarda la app COMPLETA y de una vez: la lista de precache.json (código, estilos,
//   runtime de ONNX, fuentes, fotos, íconos y la página), que se genera al compilar (vite.config.js,
//   precacheApp). Si algo falla, la instalación falla y sigue la versión anterior, que está completa.
//   Antes se guardaba "sobre la marcha" y, la primera vez o tras una actualización, el código podía
//   quedar sin guardar: en modo avión la app abría en blanco (2026-11-18).
// - Interfaz (la página): primero la red (3 s de límite) para ver una versión nueva al abrir con el
//   PC encendido; sin conexión, la copia guardada.
// - Archivos con hash de Vite (assets/), runtime (ort/), fuentes, fotos e íconos: primero la caché.
// - Modelos (.onnx): los guarda la app (motor/local.js) en su propia caché; aquí solo se sirven.
// - Mensaje {tipo: 'precachear'} de la página: vuelve a guardar lo que falte y responde por el puerto.
const VERSION = '__VERSION_PRECACHE__' // la escribe vite.config.js al compilar
const CACHE_APP = `coffee-leaf-app-final-${VERSION}`
const CACHE_MODELO = 'coffee-leaf-modelo-v1' // mismo nombre que en motor/local.js

async function precachear({ soloFaltantes = false } = {}) {
  const resp = await fetch('precache.json', { cache: 'no-store' })
  if (!resp.ok) throw new Error(`precache.json: HTTP ${resp.status}`)
  const { archivos } = await resp.json()
  const cache = await caches.open(CACHE_APP)
  let pedir = archivos
  if (soloFaltantes) {
    pedir = []
    for (const a of archivos) if (!(await cache.match(a, { ignoreSearch: true, ignoreVary: true }))) pedir.push(a)
  }
  // cache: 'reload' evita copias viejas de la caché HTTP del navegador
  await cache.addAll(pedir.map((a) => new Request(a, { cache: 'reload' })))
  return { total: archivos.length, guardados: pedir.length }
}

self.addEventListener('install', (ev) => {
  ev.waitUntil(precachear().then(() => self.skipWaiting()))
})

self.addEventListener('activate', (ev) => {
  ev.waitUntil(
    (async () => {
      for (const nombre of await caches.keys()) {
        if (nombre.startsWith('coffee-leaf-app-final-') && nombre !== CACHE_APP) await caches.delete(nombre)
      }
      await self.clients.claim()
    })(),
  )
})

self.addEventListener('message', (ev) => {
  if (ev.data?.tipo !== 'precachear') return
  const responder = (r) => ev.ports[0]?.postMessage(r)
  ev.waitUntil(
    precachear({ soloFaltantes: true })
      .then((r) => responder({ ok: true, version: VERSION, ...r }))
      .catch((e) => responder({ ok: false, error: String(e?.message ?? e) })),
  )
})

const inmutable = (ruta) => /\/(assets|ort|fonts|finca|iconos)\//.test(ruta)

// Hugging Face (2026-11-29) responde con "Vary: Origin" y el navegador manda Origin en lo que se pide con
// crossorigin (el JS y el CSS de Vite, las fuentes, las fotos): sin ignoreVary esas peticiones no encuentran
// lo guardado y la app no queda lista para usar sin internet.
const BUSCAR = { ignoreSearch: true, ignoreVary: true }

// Hugging Face responde la raíz con una redirección a /index.html, y una navegación no acepta una
// respuesta redirigida (net::ERR_FAILED): se entrega una copia sin la marca de redirección.
const sinRedireccion = (r) =>
  r.redirected ? new Response(r.body, { status: r.status, statusText: r.statusText, headers: r.headers }) : r

self.addEventListener('fetch', (ev) => {
  const req = ev.request
  const url = new URL(req.url)
  if (req.method !== 'GET' || url.origin !== location.origin) return

  if (url.pathname.endsWith('.onnx')) {
    ev.respondWith(
      caches
        .open(CACHE_MODELO)
        .then((c) => c.match(req))
        .then((r) => r || fetch(req)),
    )
    return
  }

  if (inmutable(url.pathname)) {
    ev.respondWith(
      caches.open(CACHE_APP).then(async (cache) => {
        const guardada = await cache.match(req, BUSCAR)
        if (guardada) return guardada
        const resp = await fetch(req)
        if (resp.ok) cache.put(req, resp.clone())
        return resp
      }),
    )
    return
  }

  ev.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_APP)
      const clave = req.mode === 'navigate' ? './' : req // cualquier ruta de la app es la misma página
      try {
        const control = new AbortController()
        const plazo = setTimeout(() => control.abort(), 3000)
        const resp = sinRedireccion(
          await fetch(req.url, { signal: control.signal, cache: 'no-cache', credentials: 'same-origin' }),
        )
        clearTimeout(plazo)
        if (resp.ok) await cache.put(clave, resp.clone())
        return resp
      } catch {
        const guardada = await cache.match(clave, BUSCAR)
        if (guardada) return sinRedireccion(guardada)
        throw new Error('sin conexión y sin copia guardada')
      }
    })(),
  )
})
