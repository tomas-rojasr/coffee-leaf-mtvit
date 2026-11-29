// SAM 2.1 en un Web Worker propio: la página lo crea para cada foto "en la planta" y lo termina al
// recibir el resultado, así la memoria de WebAssembly de SAM se libera al acabar. Es el mismo flujo
// que app/nucleo/sam_worker.js (verificado en el iPhone: "Verificar SAM" 3 de 3), solo con CPU:
// en el iPhone, SAM con WebGPU cierra la página por memoria (2026-11-17).
//
// Entrada: {rgb, ancho, alto, hilos, lote, urls: {codificador, decodificador}, cache, wasmPaths}.
// Salida: {tipo: "progreso", paso} | {tipo: "listo", candidatas, conteo, tiempos} | {tipo: "error", mensaje}
import * as ort from 'onnxruntime-web/wasm'
import { generarMascaras } from '@nucleo/sam.mjs'

const enviar = (m, transferir = []) => self.postMessage(m, transferir)

async function leerModelo(url, nombreCache) {
  try {
    const cache = await caches.open(nombreCache)
    const r = await cache.match(url)
    if (r) return new Uint8Array(await r.arrayBuffer())
  } catch {
    // sin Cache Storage en el worker: se pide a la red
  }
  const r = await fetch(url)
  if (!r.ok) throw new Error(`HTTP ${r.status} al leer ${url}`)
  return new Uint8Array(await r.arrayBuffer())
}

self.onmessage = async ({ data }) => {
  const { rgb, ancho, alto, hilos, lote, urls, cache, wasmPaths } = data
  const tiempos = {}
  try {
    ort.env.wasm.wasmPaths = wasmPaths
    if (hilos) ort.env.wasm.numThreads = hilos
    const opciones = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }

    enviar({ tipo: 'progreso', paso: 'SAM: cargar el codificador' })
    let t0 = performance.now()
    let cod = await ort.InferenceSession.create(await leerModelo(urls.codificador, cache), opciones)
    tiempos.cargarCodificadorMs = Math.round(performance.now() - t0)
    tiempos.hilos = ort.env.wasm.numThreads ?? 'auto'

    let dec = null
    const r = await generarMascaras(
      async (x) => cod.run({ imagen: new ort.Tensor('float32', x, [1, 3, 1024, 1024]) }),
      async (feats, puntos, b) => {
        if (!dec) {
          const t1 = performance.now()
          enviar({ tipo: 'progreso', paso: 'SAM: cargar el decodificador' })
          dec = await ort.InferenceSession.create(await leerModelo(urls.decodificador, cache), opciones)
          tiempos.cargarDecodificadorMs = Math.round(performance.now() - t1)
        }
        const o = await dec.run({ ...feats, puntos: new ort.Tensor('float32', puntos, [b, 1, 2]) })
        return { low: o.low_res_masks.data, iou: o.iou_predictions.data }
      },
      rgb,
      ancho,
      alto,
      {
        lote,
        progreso: (paso) => enviar({ tipo: 'progreso', paso }),
        // El codificador (133 MB) ya no hace falta: se suelta antes de cargar el decodificador
        liberarCodificador: async () => {
          await cod.release()
          cod = null
        },
      },
    )
    await dec?.release()
    // Los recortes de las máscaras se transfieren (sin copiarlos) a la página
    enviar(
      { tipo: 'listo', candidatas: r.candidatas, conteo: r.conteo, tiempos: { ...tiempos, ...r.tiempos } },
      r.candidatas.map((c) => c.bits.buffer),
    )
  } catch (e) {
    enviar({ tipo: 'error', mensaje: String(e?.message ?? e) })
  }
}
