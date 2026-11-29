// Prueba de concepto: PVTv2-B2 (ONNX) dentro del navegador con ONNX Runtime Web.
// Mide descarga, carga, preproceso, inferencia y posproceso, y arma un informe para copiar.
import { CLASES, CLASES_LESION, S, mascaraDeLogits, severidad, tamanoTrabajo } from "./procesamiento.mjs";
import { predecirHojas } from "./hojas.mjs";
import { generarMascaras } from "./sam.mjs";

// Versión de la página (se muestra abajo y va en el informe): subirla con cada cambio
const VERSION_APP = "2026-11-17.6 (SAM con 4 hilos)";
// Ajustes de prueba (motor, precisión, hilos, caché GPU, pasada): los de la URL, y si no vienen, los
// guardados. Así se puede elegir, cerrar la app del todo y reabrirla limpia con esa elección (la app
// instalada siempre abre en "./", sin parámetros).
const CLAVE_AJUSTES = "coffee-leaf-ajustes";
const AJUSTES = (() => {
  let a = {};
  try { a = JSON.parse(localStorage.getItem(CLAVE_AJUSTES)) ?? {}; } catch { /* sin localStorage */ }
  const url = new URLSearchParams(location.search);
  for (const k of ["ep", "precision", "hilos", "cachegpu", "pasada"]) if (url.has(k)) a[k] = url.get(k);
  try { localStorage.setItem(CLAVE_AJUSTES, JSON.stringify(a)); } catch { /* sin localStorage */ }
  return a;
})();
// Cuántas veces se cargó la página desde que se abrió la app (sessionStorage se borra al cerrarla):
// las recargas acumulan memoria en Safari hasta que iOS mata la página.
const CARGA_N = (() => {
  try {
    const n = (Number(sessionStorage.getItem("coffee-leaf-cargas")) || 0) + 1;
    sessionStorage.setItem("coffee-leaf-cargas", String(n));
    return n;
  } catch { return null; }
})();
// precision=fp16: el mismo modelo con pesos y activaciones en 16 bits (mitad de memoria; a prueba)
const PRECISION = AJUSTES.precision === "fp16" ? "fp16" : "fp32";
const NOMBRE_MODELO = PRECISION === "fp16" ? "pvtv2_384_s43_fp16" : "pvtv2_384_s43";
const MODELO_URL = `modelo/${NOMBRE_MODELO}.onnx`;
const META_URL = `modelo/${NOMBRE_MODELO}.json`;
const CACHE = "coffee-leaf-modelo-v1";
// SAM 2.1 Hiera Small (scripts/exportar_sam_onnx.py), para las fotos en la planta. Siempre en fp32
// (el que se verificó contra PyTorch); se descarga aparte y queda en la misma caché que PVTv2.
const SAM_URLS = {
  codificador: "modelo/sam2.1_hiera_small_codificador.onnx",
  decodificador: "modelo/sam2.1_hiera_small_decodificador.onnx",
};
// Modo de análisis y ajustes de SAM: se cambian sin recargar la página (las recargas acumulan
// memoria en Safari) y se recuerdan entre aperturas.
const CLAVE_MODO = "coffee-leaf-modo";
const CLAVE_AJUSTES_SAM = "coffee-leaf-ajustes-sam";
const leerLocal = (clave, defecto) => {
  try { return JSON.parse(localStorage.getItem(clave)) ?? defecto; } catch { return defecto; }
};
const guardarLocal = (clave, valor) => {
  try { localStorage.setItem(clave, JSON.stringify(valor)); } catch { /* sin localStorage */ }
};
let modo = leerLocal(CLAVE_MODO, "fondo") === "planta" ? "planta" : "fondo";
const ajustesSam = { lote: 8, enPagina: false, liberar: false, codificadorGpu: false, ...leerLocal(CLAVE_AJUSTES_SAM, {}) };
// Motores de SAM. Con WebGPU, solo el decodificador (16 MB, ~80 % del tiempo) va a la GPU: en el
// iPhone, el codificador en WebGPU cerró la página al cargarlo y, soltando PVTv2, al ejecutarlo
// (2026-11-17). El codificador en WebGPU queda como ajuste para otros dispositivos.
// En el iPhone, SAM con WebGPU quedó descartado (2026-11-17, noche): también el decodificador solo
// en la GPU cerró la página (al cargarlo o a los 11 puntos, con lote 1). "Automático" usa CPU en
// WebKit, así que esto solo se usa al pedir WebGPU a mano (otros dispositivos).
function motoresSam() {
  return {
    codificador: EP === "webgpu" && ajustesSam.codificadorGpu ? "webgpu" : "wasm",
    decodificador: EP === "webgpu" ? "webgpu" : "wasm",
  };
}
const MAX_PIXELES = 16_000_000; // límite de canvas de Safari en iOS (~16,7 MP)
const COLORES = { 1: [60, 220, 60], 2: [255, 140, 0], 3: [255, 230, 0], 4: [170, 70, 255], 5: [230, 30, 30] };
const NOMBRES = { Cercospora: "Cercospora", Healthy: "Sana", Miner: "Minador", Phoma: "Phoma", Rust: "Roya" };

const params = { get: (k) => AJUSTES[k] ?? null };
// ?ep=auto (por defecto): WebGPU si el navegador da un adaptador; si no, o si falla, WebAssembly
const PEDIDO = ["webgpu", "wasm"].includes(params.get("ep")) ? params.get("ep") : "auto";
let EP = PEDIDO === "wasm" ? "wasm" : "webgpu"; // motor en uso; se confirma en cargar()
const NOMBRE_EP = { webgpu: "WebGPU", wasm: "WebAssembly (CPU)" };
const HILOS = Number(params.get("hilos")) || 0; // 0 = lo que decida ONNX Runtime
// Hilos de SAM (su propio Web Worker): con "auto", 4 (o los núcleos que informe el navegador, si son
// menos). ONNX Runtime pone por defecto la mitad (2 en el iPhone, que informa 4); con 4, SAM bajó un
// 15 % en el iPhone 16 Pro con resultados idénticos ("Verificar SAM" 3 de 3, 2026-11-17). PVTv2 no
// ganó nada con 4, así que la página sigue con lo que decida ONNX Runtime.
const HILOS_SAM = HILOS || Math.min(4, navigator.hardwareConcurrency || 1);
// Caché de buffers de la GPU (WebGPU): "simple" reutiliza buffers del mismo tamaño; con un modelo de
// forma fija gasta menos memoria que "bucket" (el valor por defecto de ONNX Runtime). ?cachegpu=…
const CACHE_GPU = ["disabled", "lazyRelease", "simple", "bucket"].includes(params.get("cachegpu"))
  ? params.get("cachegpu") : "simple";
// ?pasada=una: sin segunda pasada (predecir.py --segunda-pasada ninguna); por defecto "promedio"
const SEGUNDA_PASADA = params.get("pasada") !== "una";

const $ = (id) => document.getElementById(id);
const informe = { version: VERSION_APP, cargaDesdeQueSeAbrio: CARGA_N, ajustes: AJUSTES, precision: PRECISION, cacheGpu: CACHE_GPU, modo, ajustesSam, fecha: new Date().toISOString(), entorno: {}, modelo: {}, sam: {}, analisis: [], latencia: null, errores: [] };
let ort;
let sesion;
let ultimaEntrada;

function estado(texto, tipo = "") {
  $("estado").textContent = texto;
  $("estado").dataset.tipo = tipo;
}

// Antes de cada paso pesado se deja una marca en localStorage y se borra al terminar. Si iOS
// cierra la página (falta de memoria), la marca sobrevive y el siguiente informe dice dónde fue.
const CLAVE_MARCA = "coffee-leaf-paso-en-curso";
let relojReposo = null;
function marcar(paso) {
  clearTimeout(relojReposo);
  try {
    if (paso) localStorage.setItem(CLAVE_MARCA, JSON.stringify({ paso, motor: EP, pedido: PEDIDO, precision: PRECISION, hilos: HILOS || "auto", carga: CARGA_N, hora: new Date().toISOString() }));
    else localStorage.removeItem(CLAVE_MARCA);
  } catch { /* sin localStorage */ }
}
// Al terminar un paso pesado la marca sigue 30 s como "reposo": iOS ha cerrado la página
// segundos después de terminar (verificación completa y, 2 s después, pantalla blanca).
function reposo(despuesDe) {
  marcar(`reposo después de: ${despuesDe}`);
  relojReposo = setTimeout(() => marcar(null), 30000);
}
// Salir de la página en reposo (recargar, cambiar de motor o de hilos, pasar a segundo plano o
// cerrarla) no es un cierre: se borra la marca de reposo. Si iOS la mata en segundo plano, lo
// anota la marca de segundo plano. Las marcas de un paso en curso (análisis, carga) se conservan.
// Antes de 2026-11-17.6 estas salidas quedaban como "reposo después de: …" en el historial.
function quitarReposo() {
  try {
    if (JSON.parse(localStorage.getItem(CLAVE_MARCA))?.paso?.startsWith("reposo")) marcar(null);
  } catch { /* sin localStorage */ }
}
// Historial de cierres (los últimos 10): se conserva entre aperturas hasta borrarlo a mano
const CLAVE_CIERRES = "coffee-leaf-cierres";
const CLAVE_SW = "coffee-leaf-actualizando"; // el service worker baja una versión nueva
const CLAVE_FONDO = "coffee-leaf-en-segundo-plano"; // la app pasó a segundo plano y no ha vuelto
const CLAVE_ANALISIS = "coffee-leaf-ultimos-analisis"; // los últimos 5 análisis (resumen), entre aperturas
const CLAVE_VERIFICACION = "coffee-leaf-ultima-verificacion";
function guardarAnalisis(fila) {
  try {
    const previos = JSON.parse(localStorage.getItem(CLAVE_ANALISIS)) ?? [];
    const resumen = { ...fila, hora: new Date().toISOString(), version: VERSION_APP, motor: EP, precision: PRECISION };
    localStorage.setItem(CLAVE_ANALISIS, JSON.stringify([...previos, resumen].slice(-5)));
  } catch { /* sin localStorage */ }
}
function leerCierres() {
  try { return JSON.parse(localStorage.getItem(CLAVE_CIERRES)) ?? []; } catch { return []; }
}
function revisarCierreAnterior() {
  try {
    const nuevos = [];
    const previo = localStorage.getItem(CLAVE_MARCA);
    if (previo) {
      const m = JSON.parse(previo);
      nuevos.push({ ...m, segundosHastaReabrir: Math.round((Date.now() - Date.parse(m.hora)) / 1000) });
    }
    const sw = localStorage.getItem(CLAVE_SW);
    if (sw) nuevos.push({ paso: "actualización en segundo plano (service worker)", ...JSON.parse(sw) });
    const fondo = localStorage.getItem(CLAVE_FONDO);
    if (fondo) {
      nuevos.push({ paso: "en segundo plano: iOS la cerró (o se cerró desde el selector de apps)", ...JSON.parse(fondo),
        segundosFuera: Math.round((Date.now() - Date.parse(JSON.parse(fondo).hora)) / 1000) });
    }
    localStorage.removeItem(CLAVE_MARCA);
    localStorage.removeItem(CLAVE_SW);
    localStorage.removeItem(CLAVE_FONDO);
    if (nuevos.length) {
      informe.cierreAnterior = nuevos.at(-1);
      localStorage.setItem(CLAVE_CIERRES, JSON.stringify([...leerCierres(), ...nuevos].slice(-10)));
    }
  } catch { /* sin localStorage */ }
  informe.historialCierres = leerCierres();
  try { informe.analisisAnteriores = JSON.parse(localStorage.getItem(CLAVE_ANALISIS)) ?? []; } catch { /* sin localStorage */ }
  try { informe.verificacionAnterior = JSON.parse(localStorage.getItem(CLAVE_VERIFICACION)); } catch { /* sin localStorage */ }
}

function registrarError(donde, e) {
  console.error(e);
  marcar(null); // fue un error de JavaScript, no un cierre
  informe.errores.push({ donde, mensaje: String(e?.message ?? e) });
  estado(`Error en ${donde}: ${e?.message ?? e}`, "error");
  pintarInforme();
}

const ms = (t0) => Math.round(performance.now() - t0);
const pausa = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));

async function entorno() {
  const e = informe.entorno;
  e.navegador = navigator.userAgent;
  e.plataforma = navigator.userAgentData?.platform ?? navigator.platform;
  e.pantalla = `${screen.width}x${screen.height} @${devicePixelRatio}x`;
  e.instalada = matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
  e.crossOriginIsolated = self.crossOriginIsolated === true;
  e.nucleos = navigator.hardwareConcurrency ?? null;
  e.memoriaGB = navigator.deviceMemory ?? null;
  e.webgpuDisponible = "gpu" in navigator;
  if (e.webgpuDisponible) {
    try {
      const adaptador = await navigator.gpu.requestAdapter();
      e.webgpuAdaptador = adaptador ? { ...(adaptador.info ? {
        vendor: adaptador.info.vendor, arquitectura: adaptador.info.architecture, descripcion: adaptador.info.description,
      } : {}), f16: adaptador.features.has("shader-f16") } : "sin adaptador";
    } catch (err) {
      e.webgpuAdaptador = `error: ${err.message}`;
    }
  }
  try {
    e.almacenamientoPersistente = await navigator.storage?.persisted?.();
    const est = await navigator.storage?.estimate?.();
    if (est) e.almacenamiento = { usoMB: +(est.usage / 2 ** 20).toFixed(1), cuotaMB: Math.round(est.quota / 2 ** 20) };
  } catch { /* sin API de almacenamiento */ }
}

async function obtenerModelo() {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* Cache Storage no disponible */ }
  const guardado = cache && (await cache.match(MODELO_URL));
  if (guardado) return { buffer: await guardado.arrayBuffer(), origen: "guardado en el teléfono" };

  const resp = await fetch(MODELO_URL);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} al bajar el modelo`);
  const total = Number(resp.headers.get("content-length")) || 0;
  const lector = resp.body.getReader();
  let datos = new Uint8Array(total || 128 * 2 ** 20);
  let recibido = 0;
  for (;;) {
    const { done, value } = await lector.read();
    if (done) break;
    if (recibido + value.length > datos.length) { // sin content-length o más largo de lo dicho
      const mayor = new Uint8Array(Math.max(2 * datos.length, recibido + value.length));
      mayor.set(datos.subarray(0, recibido));
      datos = mayor;
    }
    datos.set(value, recibido);
    recibido += value.length;
    const mb = (recibido / 2 ** 20).toFixed(1);
    estado(total ? `Descargando el modelo: ${mb} de ${(total / 2 ** 20).toFixed(1)} MB` : `Descargando el modelo: ${mb} MB`);
    $("progreso").value = total ? recibido / total : 0;
  }
  if (recibido !== datos.length) datos = datos.slice(0, recibido);
  if (cache) {
    try {
      await cache.put(MODELO_URL, new Response(datos, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (e) {
      informe.errores.push({ donde: "guardar modelo", mensaje: String(e?.message ?? e) });
    }
  }
  return { buffer: datos.buffer, origen: "descargado" };
}

function crearSesion(buffer, ep = EP) {
  return ort.InferenceSession.create(new Uint8Array(buffer), {
    executionProviders: [ep === "webgpu" ? { name: "webgpu", storageBufferCacheMode: CACHE_GPU } : ep],
    graphOptimizationLevel: "all",
  });
}

// ---------------------------------------------------------------------------------------
// SAM: descarga a la caché, estado y ejecución (en un Web Worker que se termina al acabar)
async function samGuardado() {
  try {
    const cache = await caches.open(CACHE);
    const r = await Promise.all(Object.values(SAM_URLS).map((u) => cache.match(u)));
    return r.every(Boolean);
  } catch { return false; }
}

async function revisarSam() {
  const listo = await samGuardado();
  informe.sam.guardado = listo;
  $("estadoSam").textContent = listo
    ? "SAM guardado en el teléfono: las fotos en la planta funcionan sin conexión."
    : "SAM no está guardado: se descarga (149 MB) la primera vez que analices una foto en la planta, o con el botón.";
  $("descargarSam").hidden = listo;
  $("descargarSam").disabled = listo || !sesion;
  return listo;
}

/**
 * Descarga un modelo directo a Cache Storage contando los bytes, sin copiarlo entero en la memoria
 * de JavaScript (el codificador de SAM pesa 133 MB). Si el navegador no acepta guardar el flujo,
 * lo baja en memoria y lo guarda después.
 */
async function descargarAlCache(url, etiqueta) {
  const cache = await caches.open(CACHE);
  if (await cache.match(url)) return "guardado";
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} al bajar ${url}`);
  const total = Number(resp.headers.get("content-length")) || 0;
  let recibido = 0;
  const avisar = () => {
    const mb = (recibido / 2 ** 20).toFixed(1);
    estado(total ? `Descargando ${etiqueta}: ${mb} de ${(total / 2 ** 20).toFixed(1)} MB` : `Descargando ${etiqueta}: ${mb} MB`);
    $("progreso").hidden = false;
    $("progreso").value = total ? recibido / total : 0;
  };
  const contador = new TransformStream({
    transform(trozo, ctrl) {
      recibido += trozo.byteLength;
      avisar();
      ctrl.enqueue(trozo);
    },
  });
  const cabeceras = { "Content-Type": "application/octet-stream" };
  try {
    await cache.put(url, new Response(resp.body.pipeThrough(contador), { headers: cabeceras }));
  } catch (e) {
    informe.sam.descargaEnMemoria = String(e?.message ?? e);
    const r2 = await fetch(url);
    if (!r2.ok) throw new Error(`HTTP ${r2.status} al bajar ${url}`);
    await cache.put(url, new Response(await r2.arrayBuffer(), { headers: cabeceras }));
  }
  const guardado = await cache.match(url);
  const tam = guardado ? (await guardado.blob()).size : 0;
  if (total && tam !== total) {
    await cache.delete(url);
    throw new Error(`descarga incompleta de ${url}: ${tam} de ${total} bytes`);
  }
  $("progreso").hidden = true;
  return "descargado";
}

async function asegurarSam() {
  if (await samGuardado()) return;
  marcar("descargar SAM");
  const t0 = performance.now();
  await descargarAlCache(SAM_URLS.decodificador, "SAM (decodificador, 16 MB)");
  await descargarAlCache(SAM_URLS.codificador, "SAM (codificador, 133 MB)");
  informe.sam.descargaMs = ms(t0);
  reposo("descargar SAM");
  await revisarSam();
}

/** SAM en un Web Worker: la memoria de su WebAssembly se libera al terminar el worker. */
function samEnWorker({ rgb, ancho, alto }, progreso) {
  return new Promise((resolver, rechazar) => {
    const w = new Worker(new URL("./sam_worker.js", import.meta.url), { type: "module" });
    w.onmessage = ({ data }) => {
      if (data.tipo === "progreso") progreso(data.paso);
      else {
        w.terminate();
        if (data.tipo === "listo") resolver(data);
        else rechazar(new Error(`SAM (worker): ${data.mensaje}`));
      }
    };
    w.onerror = (e) => {
      w.terminate();
      rechazar(new Error(`SAM (worker): ${e.message ?? "error al iniciar el worker"}`));
    };
    // Se transfiere una copia: la original queda para reintentar en la página si el worker falla
    const copia = rgb.slice();
    w.postMessage({ rgb: copia, ancho, alto, motores: motoresSam(), cacheGpu: CACHE_GPU, hilos: HILOS_SAM, lote: ajustesSam.lote, urls: SAM_URLS, cache: CACHE }, [copia.buffer]);
  });
}

/** SAM en la misma página (ajuste de prueba): misma lógica que sam_worker.js. */
async function samEnPagina({ rgb, ancho, alto }, progreso) {
  const motores = motoresSam();
  const opciones = (ep) => ({
    executionProviders: [ep === "webgpu" ? { name: "webgpu", storageBufferCacheMode: CACHE_GPU } : "wasm"],
    graphOptimizationLevel: "all",
  });
  const cache = await caches.open(CACHE);
  const leer = async (u) => new Uint8Array(await (await cache.match(u)).arrayBuffer());
  progreso(`SAM: cargar el codificador (${motores.codificador})`);
  let cod = await ort.InferenceSession.create(await leer(SAM_URLS.codificador), opciones(motores.codificador));
  let dec = null;
  const r = await generarMascaras(
    async (x) => cod.run({ imagen: new ort.Tensor("float32", x, [1, 3, 1024, 1024]) }),
    async (feats, puntos, b) => {
      dec ??= await ort.InferenceSession.create(await leer(SAM_URLS.decodificador), opciones(motores.decodificador));
      const o = await dec.run({ ...feats, puntos: new ort.Tensor("float32", puntos, [b, 1, 2]) });
      return { low: o.low_res_masks.data, iou: o.iou_predictions.data };
    },
    rgb, ancho, alto, { lote: ajustesSam.lote, progreso, liberarCodificador: async () => { await cod.release(); cod = null; } },
  );
  await dec?.release();
  r.tiempos.motorCodificador = motores.codificador;
  r.tiempos.motorDecodificador = motores.decodificador;
  return r;
}

/** Función `sam` para predecirHojas: corre SAM y, si se pidió, suelta PVTv2 mientras tanto. */
function crearSam(progreso) {
  return async (trabajo) => {
    let buffer = null;
    if (ajustesSam.liberar) {
      progreso("soltar PVTv2");
      await sesion.release();
      sesion = null;
    }
    try {
      if (ajustesSam.enPagina) return await samEnPagina(trabajo, progreso);
      try {
        return await samEnWorker(trabajo, progreso);
      } catch (e) {
        // Respaldo: si el worker no pudo correr SAM, se intenta en la página y queda en el informe
        informe.sam.errorWorker = { mensaje: String(e?.message ?? e), hora: new Date().toISOString() };
        progreso("SAM en la página (el worker falló)");
        return await samEnPagina(trabajo, progreso);
      }
    } finally {
      if (!sesion) {
        progreso("volver a cargar PVTv2");
        ({ buffer } = await obtenerModelo());
        sesion = await crearSesion(buffer);
      }
    }
  };
}

async function registrarServiceWorker() {
  if (!("serviceWorker" in navigator)) {
    informe.entorno.serviceWorker = "no soportado";
    return;
  }
  try {
    const reg = await navigator.serviceWorker.register("sw.js");
    const vigilar = (sw) => {
      if (!sw) return;
      const actualizar = () => {
        try {
          if (sw.state === "installing") localStorage.setItem(CLAVE_SW, JSON.stringify({ hora: new Date().toISOString() }));
          else localStorage.removeItem(CLAVE_SW);
        } catch { /* sin localStorage */ }
      };
      actualizar();
      sw.addEventListener("statechange", actualizar);
    };
    vigilar(reg.installing);
    reg.addEventListener("updatefound", () => vigilar(reg.installing));
    const listo = await navigator.serviceWorker.ready;
    informe.entorno.serviceWorker = listo.active ? "activo" : "registrado";
    informe.entorno.paginaDesdeServiceWorker = Boolean(navigator.serviceWorker.controller);
  } catch (e) {
    informe.entorno.serviceWorker = `error: ${e.message}`;
  }
  pintarInforme();
}

async function cargar() {
  $("version").textContent = VERSION_APP;
  revisarCierreAnterior();
  marcar("abrir la app (antes de cargar el modelo)");
  registrarServiceWorker();
  informe.entorno.enLinea = navigator.onLine;
  // Cada botón cambia un ajuste y conserva los demás
  const enlace = (clave, valor) => `./?${new URLSearchParams({ ...AJUSTES, [clave]: valor })}`;
  for (const a of document.querySelectorAll("[data-ep]")) {
    a.href = enlace("ep", a.dataset.ep);
    a.setAttribute("aria-current", a.dataset.ep === PEDIDO);
  }
  for (const a of document.querySelectorAll("[data-hilos]")) {
    a.href = enlace("hilos", a.dataset.hilos);
    a.setAttribute("aria-current", Number(a.dataset.hilos) === HILOS);
  }
  for (const a of document.querySelectorAll("[data-precision]")) {
    a.href = enlace("precision", a.dataset.precision);
    a.setAttribute("aria-current", a.dataset.precision === PRECISION);
  }
  try {
    await entorno();
    const adaptador = informe.entorno.webgpuAdaptador;
    if (PEDIDO === "auto") {
      const hayGpu = adaptador && typeof adaptador === "object";
      // WebKit (Safari, y todos los navegadores de iPhone/iPad): con WebGPU iOS cerró la página
      // segundos después de cargar el modelo o de verificar (iPhone 16 Pro, 2026-11-17); con CPU no.
      const ua = navigator.userAgent;
      const webkit = /AppleWebKit/.test(ua) && !/Chrome\/|Chromium|Edg\//.test(ua);
      EP = hayGpu && !webkit ? "webgpu" : "wasm";
      const motivo = !hayGpu ? "sin WebGPU en este navegador"
        : webkit ? "WebKit (Safari/iOS): WebGPU inestable con este modelo, se usa CPU" : "WebGPU disponible";
      informe.motor = { pedido: "auto", elegido: EP, motivo };
    } else {
      informe.motor = { pedido: PEDIDO, elegido: EP, motivo: "elegido a mano" };
    }
    $("ep").textContent = NOMBRE_EP[EP];
    let t0 = performance.now();
    ort = await import(EP === "webgpu" ? "./vendor/ort.webgpu.min.mjs" : "./vendor/ort.wasm.min.mjs");
    ort.env.wasm.wasmPaths = new URL("./vendor/", location.href).href;
    if (HILOS) ort.env.wasm.numThreads = HILOS;
    informe.modelo.runtimeMs = ms(t0);

    try {
      informe.modelo.persistenciaConcedida = await navigator.storage?.persist?.();
    } catch { /* no soportado */ }

    estado("Buscando el modelo…");
    marcar("leer o descargar el modelo");
    t0 = performance.now();
    const { buffer, origen } = await obtenerModelo();
    informe.modelo.origen = origen;
    informe.modelo.tamanoMB = +(buffer.byteLength / 2 ** 20).toFixed(1);
    informe.modelo.obtenerMs = ms(t0);
    try { informe.modelo.meta = await (await fetch(META_URL)).json(); } catch { /* sin conexión: no es necesario */ }

    estado("Preparando el modelo…");
    await pausa();
    t0 = performance.now();
    const crear = (ep) => {
      marcar(`crear la sesión (${ep})`);
      return crearSesion(buffer, ep);
    };
    try {
      sesion = await crear(EP);
    } catch (e) {
      if (PEDIDO !== "auto" || EP !== "webgpu") throw e;
      // El paquete de WebGPU también trae WebAssembly: se cae a la CPU sin recargar
      informe.motor = { pedido: "auto", elegido: "wasm", motivo: `WebGPU falló al crear la sesión: ${e?.message ?? e}` };
      EP = "wasm";
      $("ep").textContent = NOMBRE_EP[EP];
      t0 = performance.now();
      sesion = await crear(EP);
    }
    informe.modelo.crearSesionMs = ms(t0);
    informe.entorno.hilosWasm = ort.env.wasm.numThreads ?? "auto";
    reposo("cargar el modelo");
    $("progreso").hidden = true;
    const aviso = informe.cierreAnterior
      ? ` La vez anterior la app se cerró durante «${informe.cierreAnterior.paso}» (${informe.cierreAnterior.motor}); queda en el informe.`
      : "";
    estado(`Modelo listo (${origen}). Elige o toma una foto de una hoja.${aviso}`, "ok");
    $("foto").disabled = false;
    $("borrar").disabled = false;
    $("verificar").disabled = false;
    $("verificarSam").disabled = false;
    await revisarSam();
  } catch (e) {
    registrarError("carga", e);
  }
  pintarInforme();
}

async function leerImagen(archivo) {
  try {
    return await createImageBitmap(archivo, { imageOrientation: "from-image" });
  } catch {
    const img = new Image();
    img.src = URL.createObjectURL(archivo);
    await img.decode();
    return img;
  }
}

function lienzo(ancho, alto) {
  const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(ancho, alto) : Object.assign(document.createElement("canvas"), { width: ancho, height: alto });
  return [c, c.getContext("2d", { willReadFrequently: true })];
}

function ponerEtapa(fila, etapa) {
  fila.etapa = etapa;
  if (etapa === "terminado") reposo("análisis");
  else marcar(`análisis: ${etapa}`);
}

async function analizar(archivo) {
  $("foto").disabled = true;
  $("latencia").disabled = true;
  $("verificarSam").disabled = true;
  const fila = { archivo: archivo.name, tipo: archivo.type, tamanoKB: Math.round(archivo.size / 1024), modo, etapa: "lectura" };
  // Se registra desde el inicio: si algo se cuelga, el informe muestra en qué etapa quedó
  informe.analisis.push(fila);
  marcar(`análisis: lectura (${archivo.size >> 10} KB)`);
  pintarInforme();
  try {
    if (modo === "planta") {
      ponerEtapa(fila, "preparar SAM");
      const t = performance.now();
      await asegurarSam();
      fila.prepararSamMs = ms(t);
    }
    estado("Leyendo la foto…");
    await pausa();
    const tTotal = performance.now();
    let t0 = performance.now();
    const bmp = await leerImagen(archivo);
    const ancho0 = bmp.width;
    const alto0 = bmp.height;
    fila.resolucion = `${ancho0}x${alto0}`;
    // Píxeles a resolución completa (la primera pasada y los recortes de la segunda salen de
    // aquí, como en predecir.py); si la foto supera el límite de canvas de iOS, se reduce antes.
    const f = Math.min(1, Math.sqrt(MAX_PIXELES / (ancho0 * alto0)));
    const [ancho, alto] = [Math.round(ancho0 * f), Math.round(alto0 * f)];
    fila.reducidaAntes = f < 1 ? `${ancho}x${alto}` : false;
    const [lz, ctx] = lienzo(ancho, alto);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, ancho, alto);
    let rgba = ctx.getImageData(0, 0, ancho, alto).data;
    lz.width = 0; // Safari libera la memoria del canvas al dejarlo en 0x0
    lz.height = 0;
    // Base del dibujo a resolución de trabajo; después se suelta la foto decodificada (memoria)
    const [aw, ah] = tamanoTrabajo(ancho0, alto0);
    const base = $("original");
    base.width = aw;
    base.height = ah;
    const bctx = base.getContext("2d");
    bctx.imageSmoothingQuality = "high";
    bctx.drawImage(bmp, 0, 0, aw, ah);
    bmp.close?.();
    fila.lecturaMs = ms(t0);

    estado("Analizando…");
    await pausa();
    let inferencias = 0;
    let msModelo = 0;
    const inferir = async (x) => {
      const tensor = new ort.Tensor("float32", x, [1, 3, S, S]);
      if (!inferencias) ultimaEntrada = tensor; // para "Medir velocidad"
      const ti = performance.now();
      const salida = await sesion.run({ imagen: tensor });
      msModelo += performance.now() - ti;
      inferencias++;
      return { prob: salida.prob_clase.data, logits: salida.logits_seg.data };
    };
    t0 = performance.now();
    const progreso = (paso) => {
      ponerEtapa(fila, paso);
      estado(`Analizando: ${paso}…`);
    };
    const r = await predecirHojas(inferir, { rgba, ancho, alto }, ancho0, alto0, {
      segundaPasada: SEGUNDA_PASADA,
      factor: f,
      progreso,
      sam: modo === "planta" ? crearSam(progreso) : null,
    });
    rgba = null; // la foto a resolución completa ya no hace falta
    fila.analisisMs = ms(t0);
    fila.inferencias = inferencias;
    fila.modeloMs = Math.round(msModelo);
    fila.tiempos = r.tiempos;
    fila.primeraInferencia = !informe.analisis.some((a) => a !== fila && a.modeloMs !== undefined);

    ponerEtapa(fila, "dibujo");
    t0 = performance.now();
    dibujar(r);
    fila.dibujoMs = ms(t0);
    fila.totalMs = ms(tTotal);

    fila.segundaPasada = SEGUNDA_PASADA ? "promedio" : "ninguna";
    if (r.sam) fila.sam = { ...r.sam, lote: ajustesSam.lote, enWorker: !ajustesSam.enPagina, soltoPvtv2: ajustesSam.liberar, motores: motoresSam(), hilos: ajustesSam.enPagina ? HILOS || "auto" : HILOS_SAM };
    fila.claseImagen = CLASES[r.claseImagen];
    fila.confianzaImagen = +r.confianzaImagen.toFixed(4);
    fila.hojas = r.hojas.map((h) => ({
      hoja: h.hoja,
      clase: h.clase,
      severidad: +h.severidad.toFixed(3),
      lesiones: Object.fromEntries(Object.entries(h.lesiones).filter(([, v]) => v > 0).map(([c, v]) => [c, +v.toFixed(3)])),
      areaPct: +h.areaPct.toFixed(2),
    }));
    ponerEtapa(fila, "terminado");
    guardarAnalisis(fila);
    mostrarResultado(fila);
    estado(`Listo en ${(fila.totalMs / 1000).toFixed(2)} s (${fila.hojas.length} hoja${fila.hojas.length === 1 ? "" : "s"}, `
      + `${inferencias} pasada${inferencias === 1 ? "" : "s"} del modelo${r.sam ? `, SAM ${(r.tiempos.samMs / 1000).toFixed(1)} s` : ""}).`, "ok");
  } catch (e) {
    fila.error = String(e?.message ?? e);
    registrarError("análisis", e);
  }
  $("foto").disabled = false;
  $("verificarSam").disabled = false;
  $("latencia").disabled = !ultimaEntrada;
  pintarInforme();
}

function dibujar(r) {
  const { mascara, instancias, ancho, alto, hojas } = r;
  const canvas = $("resultado");
  canvas.width = ancho;
  canvas.height = alto;
  const ctx = canvas.getContext("2d");
  ctx.drawImage($("original"), 0, 0); // la base ya dibujada a resolución de trabajo

  // Lesiones coloreadas (como predecir.superponer)
  const img = ctx.getImageData(0, 0, ancho, alto);
  const p = img.data;
  const alfa = 0.55;
  for (let i = 0; i < mascara.length; i++) {
    const m = mascara[i];
    if (m >= CLASES_LESION[0]) {
      const c = COLORES[m];
      for (let k = 0; k < 3; k++) p[4 * i + k] = (1 - alfa) * p[4 * i + k] + alfa * c[k];
    }
  }
  ctx.putImageData(img, 0, 0);
  // Contorno de cada hoja: píxel de la hoja con un vecino que no lo es
  const grosor = Math.max(2, Math.round(Math.max(ancho, alto) / 400));
  ctx.fillStyle = `rgb(${COLORES[1].join(",")})`;
  const de = (x, y) => (x >= 0 && y >= 0 && x < ancho && y < alto ? instancias[y * ancho + x] : 0);
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      const j = instancias[y * ancho + x];
      if (j && (de(x - 1, y) !== j || de(x + 1, y) !== j || de(x, y - 1) !== j || de(x, y + 1) !== j)) {
        ctx.fillRect(x - grosor / 2, y - grosor / 2, grosor, grosor);
      }
    }
  }
  // Número de cada hoja arriba de su caja (como predecir.panel)
  if (hojas.length > 1) {
    const t = Math.max(14, Math.round(Math.max(ancho, alto) / 36));
    ctx.font = `600 ${t}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const h of hojas) {
      const [x0, y0, x1] = h.caja;
      const cx = (x0 + x1) / 2;
      const cy = y0 + t;
      ctx.fillStyle = "white";
      ctx.strokeStyle = `rgb(${COLORES[1].join(",")})`;
      ctx.lineWidth = Math.max(2, t / 8);
      ctx.beginPath();
      ctx.roundRect?.(cx - t * 0.8, cy - t * 0.7, t * 1.6, t * 1.4, t / 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "black";
      ctx.fillText(String(h.hoja), cx, cy);
    }
  }
  $("vista").hidden = false;
}

function mostrarResultado(f) {
  const textoLesiones = (l) => {
    const lista = Object.entries(l).sort((a, b) => b[1] - a[1]);
    return lista.length ? lista.map(([c, v]) => `${NOMBRES[c]} ${v.toFixed(2)} %`).join(" · ") : "sin lesiones";
  };
  const hojas = f.hojas.map((h) => `
    <li>
      <p class="clase">${f.hojas.length > 1 ? `Hoja ${h.hoja}: ` : ""}${NOMBRES[h.clase] ?? h.clase}</p>
      <p>Severidad <strong>${h.severidad.toFixed(2)} %</strong> · ${textoLesiones(h.lesiones)}</p>
    </li>`).join("");
  $("diagnostico").innerHTML = `
    ${f.hojas.length ? `<ol class="hojas">${hojas}</ol>` : '<p class="clase">No se encontró ninguna hoja</p>'}
    <dl>
      <div><dt>Imagen completa</dt><dd>${NOMBRES[f.claseImagen]} (${(100 * f.confianzaImagen).toFixed(1)} %)</dd></div>
      <div><dt>Tiempo</dt><dd>${(f.totalMs / 1000).toFixed(2)} s en total · modelo ${f.modeloMs} ms en ${f.inferencias} pasada${f.inferencias === 1 ? "" : "s"}${f.primeraInferencia ? " (primera vez, incluye preparación)" : ""}${f.sam ? ` · SAM ${(f.tiempos.samMs / 1000).toFixed(1)} s (${f.sam.despuesNms} candidatas)` : ""}</dd></div>
      <div><dt>Tipo de foto</dt><dd>${f.modo === "planta" ? "En la planta (SAM)" : "Fondo uniforme"}</dd></div>
    </dl>`;
}

async function medirLatencia() {
  $("latencia").disabled = true;
  $("foto").disabled = true;
  const tiempos = [];
  try {
    for (let i = 0; i < 10; i++) {
      estado(`Midiendo: inferencia ${i + 1} de 10…`);
      marcar(`velocidad: inferencia ${i + 1} de 10`);
      await pausa();
      const t0 = performance.now();
      const salida = await sesion.run({ imagen: ultimaEntrada });
      tiempos.push(performance.now() - t0);
      for (const t of Object.values(salida)) t.dispose?.();
    }
    const orden = [...tiempos].sort((a, b) => a - b);
    informe.latencia = {
      ep: EP, n: tiempos.length, medianaMs: Math.round(orden[5]), minMs: Math.round(orden[0]),
      maxMs: Math.round(orden.at(-1)), tiemposMs: tiempos.map(Math.round),
    };
    reposo("medir velocidad");
    estado(`Latencia del modelo: mediana ${informe.latencia.medianaMs} ms (mín ${informe.latencia.minMs}, máx ${informe.latencia.maxMs}).`, "ok");
  } catch (e) {
    registrarError("latencia", e);
  }
  $("latencia").disabled = false;
  $("foto").disabled = false;
  pintarInforme();
}

// Inferencia por hoja completa (hojas.mjs) sobre imágenes enteras, contra predecir() de Python
async function verificarHojas(casos, buffer) {
  const rgb = new Uint8Array(buffer);
  const inferir = async (x) => {
    const salida = await sesion.run({ imagen: new ort.Tensor("float32", x, [1, 3, S, S]) });
    return { prob: salida.prob_clase.data, logits: salida.logits_seg.data };
  };
  let iguales = 0;
  let difSevMax = 0;
  let difAreaMax = 0;
  const detalle = [];
  for (const [i, c] of casos.entries()) {
    estado(`Verificando por hoja ${i + 1} de ${casos.length} (${c.conjunto})…`);
    marcar(`verificación por hoja: ${i + 1} de ${casos.length}`);
    await pausa();
    const n = c.ancho * c.alto;
    const rgba = new Uint8ClampedArray(4 * n);
    for (let p = 0; p < n; p++) {
      rgba[4 * p] = rgb[c.offset + 3 * p];
      rgba[4 * p + 1] = rgb[c.offset + 3 * p + 1];
      rgba[4 * p + 2] = rgb[c.offset + 3 * p + 2];
      rgba[4 * p + 3] = 255;
    }
    const t0 = performance.now();
    const r = await predecirHojas(inferir, { rgba, ancho: c.ancho, alto: c.alto }, c.ancho, c.alto);
    const ms0 = Math.round(performance.now() - t0);
    const mismas = r.hojas.length === c.hojas.length
      && r.hojas.every((h, k) => h.clase === c.hojas[k].clase && h.caja.every((x, q) => x === c.hojas[k].caja[q]))
      && CLASES[r.claseImagen] === c.clase_imagen;
    if (mismas) iguales++;
    const pares = r.hojas.length === c.hojas.length ? r.hojas.map((h, k) => [h, c.hojas[k]]) : [];
    const dSev = Math.max(0, ...pares.map(([a, b]) => Math.abs(a.severidad - b.severidad)));
    const dArea = Math.max(0, ...pares.map(([a, b]) => Math.abs(a.areaPct - b.area_pct)));
    difSevMax = Math.max(difSevMax, dSev);
    difAreaMax = Math.max(difAreaMax, dArea);
    detalle.push({
      caso: c.conjunto, hojas: `${r.hojas.length} (ref. ${c.hojas.length})`, iguales: mismas,
      clases: r.hojas.map((h) => h.clase).join(", "), difSeveridad: +dSev.toFixed(6), ms: ms0,
    });
  }
  return {
    casos: casos.length,
    mismasHojasYClases: `${iguales} de ${casos.length}`,
    difSeveridadMax: +difSevMax.toFixed(6),
    difAreaPctMax: +difAreaMax.toFixed(6),
    detalle,
  };
}

// Verificación en el teléfono: las mismas entradas de 384x384 que usó PyTorch
// (scripts/preparar_verificacion_movil.py) y comparación con su respuesta.
async function verificar() {
  for (const id of ["foto", "latencia", "verificar"]) $(id).disabled = true;
  const v = { ep: EP, etapa: "descarga" };
  informe.verificacion = v;
  pintarInforme();
  try {
    estado("Descargando las imágenes de verificación…");
    const traer = async (archivo, json) => {
      const r = await fetch(`verificacion/${archivo}`);
      if (!r.ok) throw new Error(`HTTP ${r.status} en verificacion/${archivo} (¿PC apagado o falta preparar_verificacion_movil.py?)`);
      return json ? r.json() : r.arrayBuffer();
    };
    const [ref, bufEntradas, bufMascaras] = await Promise.all([
      traer("referencia.json", true), traer("entradas.bin"), traer("mascaras.bin"),
    ]);
    const s = ref.img_size;
    const plano = s * s;
    const entradas = new Uint8Array(bufEntradas);
    const mascaras = new Uint8Array(bufMascaras);
    if (entradas.length !== ref.n * plano * 3 || mascaras.length !== ref.n * plano) throw new Error("tamaños de verificación inconsistentes");
    v.n = ref.n;
    v.referencia = ref.fuente;
    v.mismoCheckpoint = ref.checkpoint_md5 === informe.modelo.meta?.checkpoint_md5;
    let claseIgual = 0;
    let aciertos = 0;
    let difProbMax = 0;
    let pixDistintosTotal = 0;
    let difSevMax = 0;
    let difSevSuma = 0;
    const tiempos = [];
    const conDiferencias = [];
    for (let i = 0; i < ref.n; i++) {
      v.etapa = `imagen ${i + 1} de ${ref.n}`;
      marcar(`verificación: imagen ${i + 1} de ${ref.n}`);
      estado(`Verificando ${i + 1} de ${ref.n}…`);
      await pausa();
      const x = new Float32Array(3 * plano);
      const base = i * plano * 3;
      for (let p = 0; p < plano; p++) {
        x[p] = entradas[base + 3 * p];
        x[plano + p] = entradas[base + 3 * p + 1];
        x[2 * plano + p] = entradas[base + 3 * p + 2];
      }
      const t0 = performance.now();
      const salida = await sesion.run({ imagen: new ort.Tensor("float32", x, [1, 3, s, s]) });
      tiempos.push(performance.now() - t0);
      const prob = salida.prob_clase.data;
      const mascara = mascaraDeLogits(salida.logits_seg.data, salida.logits_seg.dims[1], s, s, s); // a SxS: solo argmax
      for (const t of Object.values(salida)) t.dispose?.();

      const r = ref.imagenes[i];
      let k = 0;
      for (let j = 1; j < prob.length; j++) if (prob[j] > prob[k]) k = j;
      const clase = CLASES[k];
      if (clase === r.clase) claseIgual++;
      if (clase === r.clase_real) aciertos++;
      let dp = 0;
      for (let j = 0; j < prob.length; j++) dp = Math.max(dp, Math.abs(prob[j] - r.prob[j]));
      difProbMax = Math.max(difProbMax, dp);
      let distintos = 0;
      const mb = i * plano;
      for (let p = 0; p < plano; p++) if (mascara[p] !== mascaras[mb + p]) distintos++;
      pixDistintosTotal += distintos;
      const ds = Math.abs(severidad(mascara).severidad - r.severidad);
      difSevMax = Math.max(difSevMax, ds);
      difSevSuma += ds;
      if (clase !== r.clase || distintos > 0 || ds > 0.001) {
        conDiferencias.push({ imagen: i + 1, archivo: r.archivo.slice(0, 48), clase, claseRef: r.clase,
          pixelesDistintos: distintos, difSeveridad: +ds.toFixed(5), difProb: +dp.toExponential(2) });
      }
    }
    const orden = [...tiempos].sort((a, b) => a - b);
    Object.assign(v, {
      etapa: "terminado",
      claseIgualQuePyTorch: `${claseIgual} de ${ref.n}`,
      accuracyTelefono: +(aciertos / ref.n).toFixed(4),
      accuracyPyTorch: +(ref.imagenes.filter((r) => r.clase === r.clase_real).length / ref.n).toFixed(4),
      difProbabilidadMax: +difProbMax.toExponential(2),
      pixelesDistintos: pixDistintosTotal,
      fraccionPixelesDistintos: +(pixDistintosTotal / (ref.n * plano)).toExponential(2),
      difSeveridadMax: +difSevMax.toFixed(5),
      difSeveridadMedia: +(difSevSuma / ref.n).toFixed(6),
      inferenciaMedianaMs: Math.round(orden[Math.floor(orden.length / 2)]),
      imagenesConDiferencias: conDiferencias,
    });
    let textoHojas = "";
    if (ref.hojas?.length) {
      v.porHoja = await verificarHojas(ref.hojas, await traer("hojas.bin"));
      textoHojas = ` Por hoja: ${v.porHoja.mismasHojasYClases}, severidad ±${v.porHoja.difSeveridadMax.toFixed(4)}.`;
    }
    reposo("verificación");
    try { localStorage.setItem(CLAVE_VERIFICACION, JSON.stringify({ ...v, hora: new Date().toISOString(), version: VERSION_APP, precision: PRECISION, cacheGpu: CACHE_GPU })); } catch { /* sin localStorage */ }
    estado(`Verificación (${NOMBRE_EP[EP]}): clase igual en ${claseIgual} de ${ref.n}, `
      + `${pixDistintosTotal} píxeles distintos, severidad ±${difSevMax.toFixed(4)} puntos.${textoHojas}`, "ok");
  } catch (e) {
    v.error = String(e?.message ?? e);
    registrarError("verificación", e);
  }
  $("foto").disabled = false;
  $("verificar").disabled = false;
  $("latencia").disabled = !ultimaEntrada;
  pintarInforme();
}

// Verificación de SAM en el teléfono: fotos en la planta con la respuesta de predecir(..., sam) de
// Python (scripts/preparar_verificacion_movil.py --sam): mismas hojas, clases, cajas y severidad.
async function verificarSam() {
  for (const id of ["foto", "latencia", "verificar", "verificarSam"]) $(id).disabled = true;
  const v = { ep: EP, motoresSam: motoresSam(), etapa: "descarga", lote: ajustesSam.lote, enWorker: !ajustesSam.enPagina, soltoPvtv2: ajustesSam.liberar,
    hilos: ajustesSam.enPagina ? HILOS || "auto" : HILOS_SAM };
  informe.verificacionSam = v;
  pintarInforme();
  try {
    await asegurarSam();
    estado("Descargando las fotos de verificación de SAM…");
    const r1 = await fetch("verificacion/sam.json");
    const r2 = await fetch("verificacion/sam.bin");
    if (!r1.ok || !r2.ok) throw new Error(`HTTP ${r1.ok ? r2.status : r1.status} en verificacion/sam.* (¿PC apagado o falta preparar_verificacion_movil.py --sam?)`);
    const ref = await r1.json();
    const rgb = new Uint8Array(await r2.arrayBuffer());
    const inferir = async (x) => {
      const salida = await sesion.run({ imagen: new ort.Tensor("float32", x, [1, 3, S, S]) });
      return { prob: salida.prob_clase.data, logits: salida.logits_seg.data };
    };
    let iguales = 0;
    let difSevMax = 0;
    v.detalle = [];
    for (const [i, c] of ref.casos.entries()) {
      v.etapa = `foto ${i + 1} de ${ref.casos.length}`;
      const n = c.ancho * c.alto;
      const rgba = new Uint8ClampedArray(4 * n);
      for (let p = 0; p < n; p++) {
        rgba[4 * p] = rgb[c.offset + 3 * p];
        rgba[4 * p + 1] = rgb[c.offset + 3 * p + 1];
        rgba[4 * p + 2] = rgb[c.offset + 3 * p + 2];
        rgba[4 * p + 3] = 255;
      }
      const progreso = (paso) => {
        marcar(`verificación SAM ${i + 1} de ${ref.casos.length}: ${paso}`);
        estado(`Verificando SAM ${i + 1} de ${ref.casos.length}: ${paso}…`);
      };
      const t0 = performance.now();
      const r = await predecirHojas(inferir, { rgba, ancho: c.ancho, alto: c.alto }, c.ancho, c.alto, { progreso, sam: crearSam(progreso) });
      const ms0 = ms(t0);
      const mismas = r.hojas.length === c.hojas.length
        && r.hojas.every((h, k) => h.clase === c.hojas[k].clase && h.caja.every((x, q) => x === c.hojas[k].caja[q]));
      if (mismas) iguales++;
      const pares = r.hojas.length === c.hojas.length ? r.hojas.map((h, k) => [h, c.hojas[k]]) : [];
      const dSev = Math.max(0, ...pares.map(([a, b]) => Math.abs(a.severidad - b.severidad)));
      difSevMax = Math.max(difSevMax, dSev);
      v.detalle.push({
        foto: c.archivo, hojas: `${r.hojas.length} (ref. ${c.hojas.length})`, iguales: mismas,
        candidatas: `${r.sam?.despuesNms} (ref. ${c.candidatas})`, difSeveridad: +dSev.toFixed(6),
        ms: ms0, samMs: r.tiempos.samMs, tiemposSam: r.sam?.tiempos,
      });
      pintarInforme();
    }
    Object.assign(v, { etapa: "terminado", mismasHojasYClases: `${iguales} de ${ref.casos.length}`, difSeveridadMax: +difSevMax.toFixed(6) });
    reposo("verificación SAM");
    estado(`Verificación SAM (${NOMBRE_EP[EP]}): ${v.mismasHojasYClases} fotos con las mismas hojas y clases que Python, severidad ±${difSevMax.toFixed(4)}.`, "ok");
  } catch (e) {
    v.error = String(e?.message ?? e);
    registrarError("verificación SAM", e);
  }
  for (const id of ["foto", "verificar", "verificarSam"]) $(id).disabled = false;
  $("latencia").disabled = !ultimaEntrada;
  pintarInforme();
}

function pintarInforme() {
  $("informe").textContent = JSON.stringify({ ep: EP, ...informe }, null, 2);
}

async function copiarInforme() {
  const texto = $("informe").textContent;
  try {
    await navigator.clipboard.writeText(texto);
    estado("Informe copiado. Pégalo en el chat.", "ok");
  } catch {
    const rango = document.createRange();
    rango.selectNodeContents($("informe"));
    getSelection().removeAllRanges();
    getSelection().addRange(rango);
    estado("No se pudo copiar solo: el informe quedó seleccionado, cópialo a mano.");
  }
}

async function borrarModelo() {
  await caches.delete(CACHE);
  estado("Modelos borrados del teléfono (PVTv2 y SAM). Recarga la página para descargarlos de nuevo.", "ok");
  $("foto").disabled = true;
  $("verificarSam").disabled = true;
  informe.sam.guardado = false;
}

$("foto").addEventListener("change", (ev) => {
  const archivo = ev.target.files?.[0];
  if (archivo) analizar(archivo);
  ev.target.value = "";
});
$("latencia").addEventListener("click", medirLatencia);
$("verificar").addEventListener("click", verificar);
$("verificarSam").addEventListener("click", verificarSam);
$("descargarSam").addEventListener("click", async () => {
  $("descargarSam").disabled = true;
  try {
    await asegurarSam();
    estado("SAM guardado: las fotos en la planta ya funcionan sin conexión.", "ok");
  } catch (e) {
    registrarError("descarga de SAM", e);
    $("descargarSam").disabled = false;
  }
  pintarInforme();
});
// Modo y ajustes de SAM: sin recargar la página
for (const r of document.querySelectorAll('input[name="modo"]')) {
  r.checked = r.value === modo;
  r.addEventListener("change", () => {
    modo = r.value;
    informe.modo = modo;
    guardarLocal(CLAVE_MODO, modo);
    pintarInforme();
  });
}
$("samLote").value = String(ajustesSam.lote);
$("samEnPagina").checked = ajustesSam.enPagina;
$("samLiberar").checked = ajustesSam.liberar;
$("samCodificadorGpu").checked = ajustesSam.codificadorGpu;
const cambiarAjusteSam = () => {
  ajustesSam.lote = Number($("samLote").value);
  ajustesSam.enPagina = $("samEnPagina").checked;
  ajustesSam.liberar = $("samLiberar").checked;
  ajustesSam.codificadorGpu = $("samCodificadorGpu").checked;
  guardarLocal(CLAVE_AJUSTES_SAM, ajustesSam);
  pintarInforme();
};
for (const id of ["samLote", "samEnPagina", "samLiberar", "samCodificadorGpu"]) $(id).addEventListener("change", cambiarAjusteSam);
$("copiar").addEventListener("click", copiarInforme);
$("borrar").addEventListener("click", borrarModelo);
// Segundo plano: se anota al salir y se borra al volver. Si iOS mata la página mientras tanto,
// la marca queda y la siguiente apertura la registra en el historial de cierres.
let saliendo = false; // la página se descarga (recarga o cambio de motor): no es segundo plano
document.addEventListener("visibilitychange", () => {
  try {
    if (document.visibilityState === "hidden") quitarReposo();
    if (document.visibilityState === "hidden" && !saliendo) {
      localStorage.setItem(CLAVE_FONDO, JSON.stringify({ hora: new Date().toISOString(), motor: EP, carga: CARGA_N, modeloCargado: Boolean(sesion) }));
    } else {
      localStorage.removeItem(CLAVE_FONDO);
    }
  } catch { /* sin localStorage */ }
});
// Recargar o cambiar de motor también pasa por "hidden": eso es una salida normal, no un cierre
// (pagehide llega antes que el visibilitychange de la descarga)
window.addEventListener("pagehide", (ev) => {
  saliendo = !ev.persisted;
  quitarReposo();
  try { localStorage.removeItem(CLAVE_FONDO); } catch { /* sin localStorage */ }
});
window.addEventListener("pageshow", () => { saliendo = false; });
$("borrarCierres").addEventListener("click", () => {
  try { localStorage.removeItem(CLAVE_CIERRES); } catch { /* sin localStorage */ }
  informe.historialCierres = [];
  pintarInforme();
  estado("Historial de cierres borrado.", "ok");
});
$("segmentacion").addEventListener("change", (ev) => {
  $("resultado").hidden = !ev.target.checked;
  $("original").hidden = ev.target.checked;
});
cargar();
