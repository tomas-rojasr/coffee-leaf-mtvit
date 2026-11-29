// Motor "local": analiza dentro del navegador, sin servidor y sin internet, con los módulos
// verificados de app/nucleo (@nucleo) y ONNX Runtime Web en la CPU (WebAssembly). Guarda el
// historial en el teléfono (almacen.js). Las vistas lo usan a través de api.js.
// El modo técnico (entorno, "Verificar SAM") se quitó el 2026-11-18: está en
// app/respaldo_modo_tecnico/.
//
// Lo aprendido en el iPhone 16 Pro (BITÁCORA, 2026-11-16 y 2026-11-17) que se respeta aquí:
// - el modelo se carga una sola vez por apertura (las recargas acumulan memoria en Safari);
// - CPU en todos los equipos (SAM con WebGPU cierra la página en el iPhone);
// - SAM en su propio Web Worker, que se termina al acabar cada foto, con 4 hilos;
// - la foto se reduce antes si pasa el límite de canvas de iOS (~16,7 MP).
import * as ort from 'onnxruntime-web/wasm'
import { CLASES, S } from '@nucleo/procesamiento.mjs'
import { predecirHojas } from '@nucleo/hojas.mjs'
import * as almacen from './almacen'
import { COLORES, COLORES_INDICE, METRICAS, NIVELES, nivel } from './constantes'
import { contornoYCentro } from './geometria'

const enApp = (ruta) => new URL(import.meta.env.BASE_URL + ruta, location.href).href

// Mismo nombre de caché y mismas rutas que app/nucleo: si se sirven desde el mismo origen,
// los modelos ya descargados se reutilizan
const CACHE = 'coffee-leaf-modelo-v1'
export const MODELOS = {
  pvtv2: { url: enApp('modelo/pvtv2_384_s43.onnx'), bytes: 103589460 },
  decodificador: { url: enApp('modelo/sam2.1_hiera_small_decodificador.onnx'), bytes: 16445890 },
  codificador: { url: enApp('modelo/sam2.1_hiera_small_codificador.onnx'), bytes: 139607080 },
}
const WASM = enApp('ort/')
const MAX_PIXELES = 16_000_000 // límite de canvas de Safari en iOS
const LADO_ORIGINAL = 1600 // como main.LADO_ORIGINAL
const LADO_MINIATURA = 320
const LOTE_SAM = 8
// SAM con 4 hilos (o los núcleos que informe el navegador): en el iPhone bajó ~15 % con resultados
// idénticos. PVTv2 queda con los de ONNX Runtime (la mitad de los núcleos): con 4 no ganó nada.
const HILOS_SAM = Math.min(4, navigator.hardwareConcurrency || 1)

ort.env.wasm.wasmPaths = WASM

// ---------------------------------------------------------------------------------------------
// Modelos: descarga a Cache Storage (una vez) y sesión de PVTv2 (una por apertura)

async function abrirCache() {
  try {
    return await caches.open(CACHE)
  } catch {
    return null // Cache Storage no disponible (p. ej. sin HTTPS)
  }
}

/** Qué modelos están guardados en el teléfono: {pvtv2, sam}. */
export async function modelosGuardados() {
  const cache = await abrirCache()
  if (!cache) return { pvtv2: false, sam: false }
  const [p, d, c] = await Promise.all(Object.values(MODELOS).map((m) => cache.match(m.url)))
  return { pvtv2: Boolean(p), sam: Boolean(d && c) }
}

/**
 * Descarga a la caché los modelos que falten, contando los bytes sin copiar el archivo entero en la
 * memoria de JavaScript (el codificador de SAM pesa 133 MB). alAvanzar({recibido, total}).
 */
export async function descargarModelos(alAvanzar = () => {}) {
  const cache = await abrirCache()
  if (!cache) throw new Error('sinCache')
  const faltan = []
  for (const m of Object.values(MODELOS)) if (!(await cache.match(m.url))) faltan.push(m)
  const total = faltan.reduce((s, m) => s + m.bytes, 0)
  let recibido = 0
  for (const m of faltan) {
    let resp
    try {
      resp = await fetch(m.url)
    } catch {
      throw new Error('sinConexion')
    }
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${m.url}`)
    const esperado = Number(resp.headers.get('content-length')) || 0
    const contador = new TransformStream({
      transform(trozo, ctrl) {
        recibido += trozo.byteLength
        alAvanzar({ recibido, total })
        ctrl.enqueue(trozo)
      },
    })
    const cabeceras = { 'Content-Type': 'application/octet-stream' }
    try {
      await cache.put(m.url, new Response(resp.body.pipeThrough(contador), { headers: cabeceras }))
    } catch {
      // Navegadores que no guardan un flujo: se baja entero en memoria y se guarda después
      const r2 = await fetch(m.url)
      if (!r2.ok) throw new Error(`HTTP ${r2.status}: ${m.url}`)
      await cache.put(m.url, new Response(await r2.arrayBuffer(), { headers: cabeceras }))
    }
    const guardado = await cache.match(m.url)
    const tam = guardado ? (await guardado.blob()).size : 0
    if (esperado && tam !== esperado) {
      await cache.delete(m.url)
      throw new Error('descargaIncompleta')
    }
  }
  try {
    await navigator.storage?.persist?.() // que el navegador no borre los modelos si falta espacio
  } catch {
    // no soportado
  }
  alAvanzar({ recibido: total, total })
}

let sesion = null
let cargando = null

async function obtenerSesion() {
  if (sesion) return sesion
  cargando ??= (async () => {
    const cache = await abrirCache()
    const guardado = cache && (await cache.match(MODELOS.pvtv2.url))
    if (!guardado) throw new Error('faltanModelos')
    const datos = new Uint8Array(await guardado.arrayBuffer())
    sesion = await ort.InferenceSession.create(datos, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' })
    return sesion
  })().finally(() => {
    cargando = null
  })
  return cargando
}

/** Borra los modelos guardados (vista Modelo, con confirmación). El historial no se toca. */
export async function borrarModelos() {
  await cargando?.catch(() => {}) // si se estaba cargando, que termine antes de soltarla
  await sesion?.release()
  sesion = null
  try {
    await caches.delete(CACHE)
  } catch {
    // sin Cache Storage
  }
}

// ---------------------------------------------------------------------------------------------
// SAM en su Web Worker

function samEnWorker({ rgb, ancho, alto }, paso) {
  return new Promise((resolver, rechazar) => {
    const w = new Worker(new URL('./sam.worker.js', import.meta.url), { type: 'module' })
    w.onmessage = ({ data }) => {
      if (data.tipo === 'progreso') return paso(data.paso)
      w.terminate()
      if (data.tipo === 'listo') resolver(data)
      else rechazar(new Error(`SAM: ${data.mensaje}`))
    }
    w.onerror = (e) => {
      w.terminate()
      rechazar(new Error(`SAM: ${e.message ?? 'no se pudo iniciar el worker'}`))
    }
    const urls = { codificador: MODELOS.codificador.url, decodificador: MODELOS.decodificador.url }
    const copia = rgb.slice() // se transfiere una copia: la imagen de trabajo no queda vacía en la página
    w.postMessage({ rgb: copia, ancho, alto, hilos: HILOS_SAM, lote: LOTE_SAM, urls, cache: CACHE, wasmPaths: WASM }, [copia.buffer])
  })
}

/** Paso interno -> fase para la interfaz: {fase, avance?} (avance de 0 a 1 mientras SAM recorre los puntos). */
function fase(paso) {
  const puntos = /^SAM: puntos \d+-(\d+) de (\d+)/.exec(paso)
  if (puntos) return { fase: 'separando', avance: Number(puntos[1]) / Number(puntos[2]) }
  if (paso.startsWith('SAM: revisar')) return { fase: 'hojas' }
  if (paso.startsWith('SAM')) return { fase: 'preparandoSam' }
  if (paso === 'primera pasada') return { fase: 'revisando' }
  return { fase: 'hojas' }
}

// ---------------------------------------------------------------------------------------------
// Imágenes

async function leerImagen(archivo) {
  try {
    return await createImageBitmap(archivo, { imageOrientation: 'from-image' })
  } catch {
    const img = new Image()
    img.src = URL.createObjectURL(archivo)
    await img.decode()
    return img
  }
}

function lienzo(ancho, alto) {
  const c =
    typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(ancho, alto)
      : Object.assign(document.createElement('canvas'), { width: ancho, height: alto })
  return [c, c.getContext('2d', { willReadFrequently: true })]
}

function aBlob(c, tipo, calidad) {
  const blob = c.convertToBlob
    ? c.convertToBlob({ type: tipo, quality: calidad })
    : new Promise((r) => c.toBlob(r, tipo, calidad))
  return blob.finally(() => {
    c.width = 0 // Safari libera la memoria del canvas al dejarlo en 0x0
    c.height = 0
  })
}

/** Copia de la foto con el lado mayor <= lado, en JPEG. */
function copiaJpeg(bmp, lado) {
  const f = Math.min(1, lado / Math.max(bmp.width, bmp.height))
  const [c, ctx] = lienzo(Math.round(bmp.width * f), Math.round(bmp.height * f))
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bmp, 0, 0, c.width, c.height)
  return aBlob(c, 'image/jpeg', 0.88)
}

/** Capa RGBA con las lesiones coloreadas, transparente fuera de ellas (main._capa_lesiones). */
function capaLesiones(mascara, ancho, alto) {
  const [c, ctx] = lienzo(ancho, alto)
  const img = ctx.createImageData(ancho, alto)
  const p = img.data
  for (let i = 0; i < mascara.length; i++) {
    const color = COLORES_INDICE[mascara[i]]
    if (mascara[i] >= 2 && color) {
      p[4 * i] = color[0]
      p[4 * i + 1] = color[1]
      p[4 * i + 2] = color[2]
      p[4 * i + 3] = 255
    }
  }
  ctx.putImageData(img, 0, 0)
  return aBlob(c, 'image/png')
}

// URLs de las imágenes guardadas: se crean al pedirlas y se sueltan al borrar el análisis
const urlsCreadas = new Map()

async function urlDe(id, nombre) {
  const clave = `${id}/${nombre}`
  if (!urlsCreadas.has(clave)) {
    const blob = await almacen.imagen(id, nombre)
    urlsCreadas.set(clave, blob ? URL.createObjectURL(blob) : '')
  }
  return urlsCreadas.get(clave)
}

async function conUrls(registro, nombres = ['original', 'lesiones', 'miniatura']) {
  const urls = {}
  for (const n of nombres) urls[n] = await urlDe(registro.id, n)
  return { ...registro, urls }
}

// ---------------------------------------------------------------------------------------------
// Pipeline

/**
 * Analiza una foto como predecir(modelo, imagen, "promedio", sam) de Python. `fuente` = {rgba, ancho,
 * alto} a resolución completa (o reducida por `factor` si superaba el límite de canvas).
 */
async function correr(fuente, ancho0, alto0, factor, campo, progreso) {
  const ses = await obtenerSesion()
  let inferencias = 0
  const inferir = async (x) => {
    const salida = await ses.run({ imagen: new ort.Tensor('float32', x, [1, 3, S, S]) })
    inferencias++
    return { prob: salida.prob_clase.data, logits: salida.logits_seg.data }
  }
  const paso = (p) => progreso(fase(p))
  const r = await predecirHojas(inferir, fuente, ancho0, alto0, {
    segundaPasada: true,
    factor,
    progreso: paso,
    sam: campo ? (trabajo) => samEnWorker(trabajo, paso) : null,
  })
  return { ...r, inferencias }
}

export async function analizar(archivo, campo, progreso = () => {}) {
  const inicio = performance.now()
  progreso({ fase: 'cargando' })
  await obtenerSesion()
  progreso({ fase: 'leyendo' })
  const bmp = await leerImagen(archivo)
  const [ancho0, alto0] = [bmp.width, bmp.height]
  // Píxeles a resolución completa (la primera pasada y los recortes salen de aquí, como en
  // predecir.py); si la foto supera el límite de canvas de iOS, se reduce antes
  const f = Math.min(1, Math.sqrt(MAX_PIXELES / (ancho0 * alto0)))
  const [ancho, alto] = [Math.round(ancho0 * f), Math.round(alto0 * f)]
  const [c, ctx] = lienzo(ancho, alto)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bmp, 0, 0, ancho, alto)
  const rgba = ctx.getImageData(0, 0, ancho, alto).data
  c.width = 0
  c.height = 0
  const original = await copiaJpeg(bmp, LADO_ORIGINAL)
  const miniatura = await copiaJpeg(bmp, LADO_MINIATURA)
  bmp.close?.()

  const r = await correr({ rgba, ancho, alto }, ancho0, alto0, f, campo, progreso)

  progreso({ fase: 'guardando' })
  const hojas = r.hojas.map((h) => ({
    hoja: h.hoja,
    clase: h.clase,
    confianza: h.confianza,
    severidad: h.severidad,
    lesiones: h.lesiones,
    area_pct: h.areaPct,
    caja: h.caja,
    nivel: nivel(h.clase, h.severidad),
    ...contornoYCentro(r.instancias, r.ancho, r.alto, h.hoja, h.caja),
  }))
  const lesiones = await capaLesiones(r.mascara, r.ancho, r.alto)
  const registro = {
    id: crypto.randomUUID().replaceAll('-', '').slice(0, 12),
    fecha: new Date().toISOString(),
    archivo: archivo.name || 'foto.jpg',
    modo: campo ? 'campo' : 'laboratorio',
    segundos: +((performance.now() - inicio) / 1000).toFixed(1),
    ancho: r.ancho,
    alto: r.alto,
    clase_imagen: CLASES[r.claseImagen],
    confianza_imagen: r.confianzaImagen,
    hojas,
    // Para la tesis: cómo y cuánto tardó (se guarda con el análisis; no se muestra al agricultor)
    diagnostico: {
      motor: 'local (CPU, WebAssembly)',
      resolucion: `${ancho0}x${alto0}`,
      reducidaAntes: f < 1 ? `${ancho}x${alto}` : false,
      inferencias: r.inferencias,
      tiempos: r.tiempos,
      sam: r.sam,
      hilosSam: campo ? HILOS_SAM : null,
    },
  }
  await almacen.guardar(registro, { original, lesiones, miniatura })
  return conUrls(registro)
}

// ---------------------------------------------------------------------------------------------
// Historial (misma forma que las respuestas del backend)

// ---------------------------------------------------------------------------------------------
// Uso sin internet: ¿está todo guardado en el dispositivo?

/**
 * Comprueba que la app pueda abrir y analizar sin internet: los dos modelos guardados, el service
 * worker controlando la página y todos los archivos de precache.json en la caché.
 * Devuelve {lista, modelos, servicio, faltan: [rutas]}. Sin service worker (desarrollo) nunca está lista.
 */
export async function preparacionSinConexion() {
  const m = await modelosGuardados()
  const modelos = m.pvtv2 && m.sam
  const servicio = Boolean(navigator.serviceWorker?.controller)
  let faltan = []
  try {
    const guardada = await caches.match(enApp('precache.json'), { ignoreSearch: true, ignoreVary: true })
    if (!guardada) faltan = ['precache.json']
    else {
      const { archivos } = await guardada.json()
      const presentes = await Promise.all(archivos.map((a) => caches.match(enApp(a), { ignoreSearch: true, ignoreVary: true })))
      faltan = archivos.filter((_, i) => !presentes[i])
    }
  } catch {
    faltan = ['precache.json']
  }
  return { lista: modelos && servicio && faltan.length === 0, modelos, servicio, faltan }
}

/**
 * Si falta algo de la app en la caché y hay internet, le pide al service worker que lo guarde y
 * vuelve a comprobar. Si la página aún no está controlada (primera apertura), espera a que lo esté.
 */
export async function completarSinConexion() {
  const sw = navigator.serviceWorker
  if (!sw) return preparacionSinConexion()
  const registro = await Promise.race([sw.ready, new Promise((r) => setTimeout(() => r(null), 8000))])
  if (registro && !sw.controller) {
    await new Promise((r) => {
      sw.addEventListener('controllerchange', r, { once: true })
      setTimeout(r, 5000)
    })
  }
  const destino = sw.controller ?? registro?.active
  if (destino && navigator.onLine) {
    await new Promise((r) => {
      const canal = new MessageChannel()
      canal.port1.onmessage = (e) => r(e.data)
      destino.postMessage({ tipo: 'precachear' }, [canal.port2])
      setTimeout(() => r(null), 120_000) // el runtime de ONNX pesa 15 MB
    })
  }
  return preparacionSinConexion()
}

export async function estado() {
  const guardados = await modelosGuardados()
  return {
    local: true,
    listo: guardados.pvtv2,
    modelos: guardados,
    sinConexion: await preparacionSinConexion(),
    dispositivo: 'local',
    sam_instalado: true,
    sam_cargado: guardados.sam,
    clases: CLASES,
    colores: COLORES,
    niveles: NIVELES,
    metricas: METRICAS,
  }
}

export async function historial() {
  const todos = await almacen.todos()
  todos.sort((a, b) => (a.fecha < b.fecha ? 1 : -1))
  return Promise.all(todos.map((r) => conUrls(r, ['miniatura'])))
}

export async function detalle(id) {
  const r = await almacen.uno(id)
  if (!r) throw new Error('noEncontrado')
  return conUrls(r)
}

export async function eliminar(id) {
  await almacen.borrar(id)
  for (const [clave, u] of urlsCreadas) {
    if (clave.startsWith(`${id}/`)) {
      if (u) URL.revokeObjectURL(u)
      urlsCreadas.delete(clave)
    }
  }
}

export async function borrarHistorial() {
  await almacen.borrarTodo()
  for (const u of urlsCreadas.values()) if (u) URL.revokeObjectURL(u)
  urlsCreadas.clear()
}

const celda = (v) => {
  const s = String(v ?? '')
  return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s
}

/** CSV con las mismas columnas que /api/analisis/{id}/csv; devuelve una URL para descargar. */
export async function urlCsv(id) {
  const r = await almacen.uno(id)
  if (!r) throw new Error('noEncontrado')
  const lesionesCols = CLASES.filter((c) => c !== 'Healthy')
  const filas = [
    ['id', 'fecha', 'archivo', 'modo', 'clase_imagen', 'confianza_imagen', 'hoja', 'clase', 'pureza_lesion',
      'severidad_pct', 'nivel', 'area_pct', ...lesionesCols.map((c) => `lesion_${c}_pct`)],
  ]
  for (const h of r.hojas.length ? r.hojas : [null]) {
    filas.push([
      r.id, r.fecha, r.archivo, r.modo, r.clase_imagen, r.confianza_imagen.toFixed(4),
      h?.hoja ?? '', h?.clase ?? '', h ? h.confianza.toFixed(4) : '', h ? h.severidad.toFixed(3) : '',
      h?.nivel ?? '', h ? h.area_pct.toFixed(2) : '', ...lesionesCols.map((c) => (h ? (h.lesiones[c] ?? 0).toFixed(3) : '')),
    ])
  }
  const texto = filas.map((f) => f.map(celda).join(',')).join('\r\n')
  return URL.createObjectURL(new Blob([texto], { type: 'text/csv' }))
}
