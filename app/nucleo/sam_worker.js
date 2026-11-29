// SAM 2.1 en un Web Worker propio. La página lo crea para cada foto "en la planta" y lo termina
// al recibir el resultado: así la memoria de WebAssembly de SAM (el codificador y su espacio de
// trabajo) se libera al acabar, aparte de la de PVTv2, que vive en la página (hipótesis a medir
// en el iPhone, PLAN_SAM_MOVIL.md).
//
// Mensaje de entrada: {rgb, ancho, alto, motores: {codificador, decodificador} ("wasm" | "webgpu"),
// cacheGpu, hilos, lote, urls: {codificador, decodificador}, cache}. Con WebGPU, la página manda
// por defecto el codificador en "wasm" y el decodificador en "webgpu" (motoresSam en app.js).
// Mensajes de salida: {tipo: "progreso", paso} | {tipo: "listo", candidatas, conteo, tiempos} |
// {tipo: "error", mensaje}
import { generarMascaras } from "./sam.mjs";

const enviar = (m, transferir = []) => self.postMessage(m, transferir);

async function leerModelo(url, nombreCache) {
  try {
    const cache = await caches.open(nombreCache);
    const r = await cache.match(url);
    if (r) return { datos: new Uint8Array(await r.arrayBuffer()), origen: "guardado" };
  } catch { /* sin Cache Storage en el worker */ }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} al leer ${url}`);
  return { datos: new Uint8Array(await r.arrayBuffer()), origen: "red" };
}

self.onmessage = async ({ data }) => {
  const { rgb, ancho, alto, motores, cacheGpu, hilos, lote, urls, cache } = data;
  const tiempos = {};
  try {
    let t0 = performance.now();
    // El paquete de WebGPU también trae el motor wasm: sirve para la combinación de los dos
    const usaGpu = motores.codificador === "webgpu" || motores.decodificador === "webgpu";
    const ort = await import(usaGpu ? "./vendor/ort.webgpu.min.mjs" : "./vendor/ort.wasm.min.mjs");
    ort.env.wasm.wasmPaths = new URL("./vendor/", self.location.href).href;
    if (hilos) ort.env.wasm.numThreads = hilos;
    const opciones = (ep) => ({
      executionProviders: [ep === "webgpu" ? { name: "webgpu", storageBufferCacheMode: cacheGpu ?? "simple" } : "wasm"],
      graphOptimizationLevel: "all",
    });
    tiempos.runtimeMs = Math.round(performance.now() - t0);
    tiempos.motorCodificador = motores.codificador;
    tiempos.motorDecodificador = motores.decodificador;
    tiempos.hilos = ort.env.wasm.numThreads ?? "auto";

    enviar({ tipo: "progreso", paso: `SAM: cargar el codificador (${motores.codificador})` });
    t0 = performance.now();
    let modelo = await leerModelo(urls.codificador, cache);
    let cod = await ort.InferenceSession.create(modelo.datos, opciones(motores.codificador));
    modelo = null;
    tiempos.cargarCodificadorMs = Math.round(performance.now() - t0);

    let dec = null;
    const r = await generarMascaras(
      async (x) => cod.run({ imagen: new ort.Tensor("float32", x, [1, 3, 1024, 1024]) }),
      async (feats, puntos, b) => {
        if (!dec) {
          const t1 = performance.now();
          enviar({ tipo: "progreso", paso: `SAM: cargar el decodificador (${motores.decodificador})` });
          dec = await ort.InferenceSession.create((await leerModelo(urls.decodificador, cache)).datos, opciones(motores.decodificador));
          tiempos.cargarDecodificadorMs = Math.round(performance.now() - t1);
        }
        const o = await dec.run({ ...feats, puntos: new ort.Tensor("float32", puntos, [b, 1, 2]) });
        return { low: o.low_res_masks.data, iou: o.iou_predictions.data };
      },
      rgb, ancho, alto, {
        lote,
        progreso: (paso) => enviar({ tipo: "progreso", paso }),
        // El codificador (133 MB) ya no hace falta: se suelta antes de cargar el decodificador
        liberarCodificador: async () => { await cod.release(); cod = null; },
      },
    );
    await dec?.release();
    // Los recortes de las máscaras se transfieren (sin copiarlos) a la página
    enviar({ tipo: "listo", candidatas: r.candidatas, conteo: r.conteo, tiempos: { ...tiempos, ...r.tiempos } },
      r.candidatas.map((c) => c.bits.buffer));
  } catch (e) {
    enviar({ tipo: "error", mensaje: String(e?.message ?? e) });
  }
};
