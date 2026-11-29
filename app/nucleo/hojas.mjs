// Inferencia por hoja de src/predecir.py: separación de hojas (separar_hojas), segunda pasada
// "promedio" (_refinar_por_hoja), hojas propuestas por SAM (hojas_sam) y resultado por hoja (predecir). Sin
// dependencias del navegador: se verifica con Node contra Python
// (scripts/verificar_hojas_js.py). Las piezas de OpenCV se reproducen tal cual:
// transformada de distancia L2 de máscara 5x5 (cv2.distanceTransform y
// distanceTransformWithLabels) y componentes 8-conexas numeradas como cv2.
import {
  CLASES_LESION, CLASES_MASCARA, LADO_TRABAJO, S, UMBRAL_SANA, argmaxCanales, probabilidades,
  redimensionarCv2, redondear,
} from "./procesamiento.mjs";
import { reducirArea, rgbDeRgba } from "./sam.mjs";

export const UMBRAL_SEMILLA = 0.2; // predecir.UMBRAL_SEMILLA
export const AREA_MIN = 0.05; // predecir.AREA_MIN
export const MARGEN_RECORTE = 0.15; // predecir.MARGEN_RECORTE
const C = CLASES_MASCARA.length;

// ---------------------------------------------------------------------------------------
// Transformada de distancia de OpenCV 5.0 (distransform.cpp): chaflán 5x5 con las métricas de
// DIST_L2 {1, 1.4f, 2.1969f}. Sin etiquetas (distanceTransform) suma en float32; con
// etiquetas (distanceTransformWithLabels) suma en punto fijo de 16 bits. Comprobado contra cv2
// en 40 máscaras: etiquetas idénticas; distancias idénticas hasta 32 px y, por encima, a 1-2
// unidades de la última cifra de float32 (0,05 % de los píxeles: OpenCV acumula distinto ahí).
const DESPL = 16;
const HV = Math.round(1 * 2 ** DESPL);
const DIAG = Math.round(Math.fround(1.4) * 2 ** DESPL);
const LARGO = Math.round(Math.fround(2.1969) * 2 ** DESPL);
const INICIAL = 0x7fffffff;
const ESCALA = 1 / 2 ** DESPL;
const F_HV = Math.fround(1);
const F_DIAG = Math.fround(1.4);
const F_LARGO = Math.fround(2.1969);
const F_INICIAL = Math.fround(3.4e38); // "infinito" que no desborda al sumar

/**
 * src: Uint8Array (alto x ancho); 0 = origen de distancia. Devuelve la distancia en float32
 * al píxel 0 más cercano y, si se dan `etiquetasIniciales` (valor en los píxeles 0), la
 * etiqueta de ese píxel más cercano propagada como lo hace OpenCV (empates incluidos).
 */
export function distancia(src, ancho, alto, etiquetasIniciales = null) {
  const B = 2;
  const W = ancho + 2 * B;
  const flotante = !etiquetasIniciales;
  const tmp = new Float64Array(W * (alto + 2 * B)).fill(flotante ? F_INICIAL : INICIAL);
  const et = etiquetasIniciales ? new Int32Array(tmp.length) : null;
  // Vecinos en el orden exacto de OpenCV (decide los empates de etiqueta)
  const offA = [-2 * W - 1, -2 * W + 1, -W - 2, -W - 1, -W, -W + 1, -W + 2, -1];
  const offB = [2 * W + 1, 2 * W - 1, W + 2, W + 1, W, W - 1, W - 2, 1];
  const pesos = flotante ? [F_LARGO, F_LARGO, F_LARGO, F_DIAG, F_HV, F_DIAG, F_LARGO, F_HV]
    : [LARGO, LARGO, LARGO, DIAG, HV, DIAG, LARGO, HV];
  const inicial = flotante ? F_INICIAL : INICIAL;
  const umbralHV = flotante ? F_HV : HV;
  // Pasada hacia adelante
  for (let i = 0; i < alto; i++) {
    const fila = (i + B) * W + B;
    for (let j = 0; j < ancho; j++) {
      const p = fila + j;
      if (!src[i * ancho + j]) {
        tmp[p] = 0;
        if (et) et[p] = etiquetasIniciales[i * ancho + j];
        continue;
      }
      let t0 = inicial;
      let l0 = 0;
      for (let v = 0; v < 8; v++) {
        const q = p + offA[v];
        const t = flotante ? Math.fround(tmp[q] + pesos[v]) : tmp[q] + pesos[v];
        if (t0 > t) { t0 = t; if (et) l0 = et[q]; }
      }
      tmp[p] = t0;
      if (et) et[p] = l0;
    }
  }
  // Pasada hacia atrás
  const dist = new Float32Array(ancho * alto);
  const etiquetas = et ? new Int32Array(ancho * alto) : null;
  for (let i = alto - 1; i >= 0; i--) {
    const fila = (i + B) * W + B;
    for (let j = ancho - 1; j >= 0; j--) {
      const p = fila + j;
      let t0 = tmp[p];
      let l0 = et ? et[p] : 0;
      if (t0 > umbralHV) {
        for (let v = 0; v < 8; v++) {
          const q = p + offB[v];
          const t = flotante ? Math.fround(tmp[q] + pesos[v]) : tmp[q] + pesos[v];
          if (t0 > t) { t0 = t; if (et) l0 = et[q]; }
        }
        tmp[p] = t0;
        if (et) et[p] = l0;
      }
      dist[i * ancho + j] = flotante ? Math.fround(t0) : Math.fround(t0) * ESCALA; // (float)(t0 * scale)
      if (etiquetas) etiquetas[i * ancho + j] = l0;
    }
  }
  return { dist, etiquetas };
}

// ---------------------------------------------------------------------------------------
/**
 * Componentes 8-conexas de los píxeles != 0, como cv2.connectedComponentsWithStats: el
 * algoritmo de OpenCV recorre bloques de 2x2, así que el orden de las etiquetas es el del
 * primer bloque de cada componente (filas de bloques y, dentro, de izquierda a derecha).
 * Devuelve n (incluye el fondo, 0), etiquetas y stats[k] = {x, y, w, h, area}.
 */
export function componentes(bin, ancho, alto) {
  const padre = [0];
  const raiz = (a) => {
    while (padre[a] !== a) { padre[a] = padre[padre[a]]; a = padre[a]; }
    return a;
  };
  const unir = (a, b) => {
    a = raiz(a); b = raiz(b);
    if (a !== b) { if (a < b) padre[b] = a; else padre[a] = b; }
    return Math.min(a, b);
  };
  const prov = new Int32Array(ancho * alto);
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      const i = y * ancho + x;
      if (!bin[i]) continue;
      let l = 0;
      const mira = (q) => {
        const lq = prov[q];
        if (lq) l = l ? unir(l, lq) : raiz(lq);
      };
      if (x > 0) mira(i - 1);
      if (y > 0) {
        mira(i - ancho);
        if (x > 0) mira(i - ancho - 1);
        if (x < ancho - 1) mira(i - ancho + 1);
      }
      if (!l) { l = padre.length; padre.push(l); }
      prov[i] = l;
    }
  }
  // Orden final: primer bloque 2x2 de cada componente
  const bloque = new Map(); // raíz -> índice del primer bloque
  const anchoBloques = Math.ceil(ancho / 2);
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      const l = prov[y * ancho + x];
      if (!l) continue;
      const r = raiz(l);
      const b = (y >> 1) * anchoBloques + (x >> 1);
      const previo = bloque.get(r);
      if (previo === undefined || b < previo) bloque.set(r, b);
    }
  }
  const orden = [...bloque.entries()].sort((a, b) => a[1] - b[1]);
  const final = new Map(orden.map(([r], k) => [r, k + 1]));
  const etiquetas = new Int32Array(ancho * alto);
  const stats = [null];
  for (let k = 0; k < orden.length; k++) stats.push({ x0: Infinity, y0: Infinity, x1: -1, y1: -1, area: 0 });
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      const i = y * ancho + x;
      if (!prov[i]) continue;
      const k = final.get(raiz(prov[i]));
      etiquetas[i] = k;
      const s = stats[k];
      s.area++;
      if (x < s.x0) s.x0 = x;
      if (x > s.x1) s.x1 = x;
      if (y < s.y0) s.y0 = y;
      if (y > s.y1) s.y1 = y;
    }
  }
  for (let k = 1; k < stats.length; k++) {
    const s = stats[k];
    stats[k] = { x: s.x0, y: s.y0, w: s.x1 - s.x0 + 1, h: s.y1 - s.y0 + 1, area: s.area };
  }
  return { n: stats.length, etiquetas, stats };
}

// ---------------------------------------------------------------------------------------
/** predecir._renumerar: quita trozos chicos frente a la hoja más grande y numera de izquierda a derecha. */
export function renumerar(inst, ancho, areaMin = AREA_MIN) {
  let k = 0;
  for (let i = 0; i < inst.length; i++) if (inst[i] > k) k = inst[i];
  if (!k) return inst;
  const areas = new Float64Array(k + 1);
  const sumaX = new Float64Array(k + 1);
  for (let i = 0; i < inst.length; i++) {
    const j = inst[i];
    areas[j]++;
    sumaX[j] += i % ancho;
  }
  let maxArea = 0;
  for (let j = 1; j <= k; j++) if (areas[j] > maxArea) maxArea = areas[j];
  const quedan = [];
  for (let j = 1; j <= k; j++) if (areas[j] && areas[j] >= areaMin * maxArea) quedan.push(j);
  quedan.sort((a, b) => sumaX[a] / areas[a] - sumaX[b] / areas[b]); // sort de JS es estable
  const tabla = new Int32Array(k + 1);
  quedan.forEach((j, n) => { tabla[j] = n + 1; });
  const salida = new Int32Array(inst.length);
  for (let i = 0; i < inst.length; i++) salida[i] = tabla[inst[i]];
  return salida;
}

/** predecir.separar_hojas: máscara de clases -> instancias (0 sin hoja, 1..N de izquierda a derecha). */
export function separarHojas(mascara, ancho, alto, umbralSemilla = UMBRAL_SEMILLA, areaMin = AREA_MIN) {
  const n = ancho * alto;
  const fg = new Uint8Array(n);
  for (let i = 0; i < n; i++) fg[i] = mascara[i] >= 1 ? 1 : 0;
  const inst = new Int32Array(n);
  const cc = componentes(fg, ancho, alto);
  if (cc.n <= 1) return inst;
  // distanceTransform(fg): distancia de cada píxel de hoja al fondo
  const fondoEsCero = fg;
  const { dist } = distancia(fondoEsCero, ancho, alto);
  let areaMax = 0;
  for (let i = 1; i < cc.n; i++) areaMax = Math.max(areaMax, cc.stats[i].area);
  const umbral32 = Math.fround(umbralSemilla);
  let k = 0;
  for (let i = 1; i < cc.n; i++) {
    const { x, y, w, h, area } = cc.stats[i];
    if (area < areaMin * areaMax) continue;
    const nb = w * h;
    const zona = new Uint8Array(nb);
    const d = new Float32Array(nb);
    let dmax = 0;
    for (let yy = 0; yy < h; yy++) {
      for (let xx = 0; xx < w; xx++) {
        const g = (y + yy) * ancho + x + xx;
        if (cc.etiquetas[g] === i) {
          zona[yy * w + xx] = 1;
          d[yy * w + xx] = dist[g];
          if (dist[g] > dmax) dmax = dist[g];
        }
      }
    }
    const umbral = Math.fround(umbral32 * dmax); // numpy: float32 * float de Python -> float32
    const sem = new Uint8Array(nb);
    for (let p = 0; p < nb; p++) sem[p] = d[p] > umbral ? 1 : 0;
    const semillas = componentes(sem, w, h);
    let ids = [];
    for (let j = 1; j < semillas.n; j++) ids.push(j);
    let asignacion;
    for (;;) {
      if (ids.length <= 1) {
        asignacion = new Int32Array(nb).fill(1);
        break;
      }
      const dists = ids.map((j) => {
        const noSemilla = new Uint8Array(nb);
        for (let p = 0; p < nb; p++) noSemilla[p] = semillas.etiquetas[p] !== j ? 1 : 0;
        return distancia(noSemilla, w, h).dist;
      });
      asignacion = new Int32Array(nb);
      for (let p = 0; p < nb; p++) {
        let mejor = 0;
        for (let q = 1; q < dists.length; q++) if (dists[q][p] < dists[mejor][p]) mejor = q;
        asignacion[p] = mejor + 1;
      }
      const conteo = new Float64Array(ids.length + 1);
      for (let p = 0; p < nb; p++) if (zona[p]) conteo[asignacion[p]]++;
      const chicas = ids.map((_, q) => conteo[q + 1] < areaMin * area);
      if (!chicas.some(Boolean)) break;
      ids = ids.filter((_, q) => !chicas[q]);
    }
    let maxAsig = 0;
    for (let p = 0; p < nb; p++) {
      if (!zona[p]) continue;
      const yy = Math.floor(p / w);
      inst[(y + yy) * ancho + x + (p - yy * w)] = asignacion[p] + k;
      if (asignacion[p] > maxAsig) maxAsig = asignacion[p];
    }
    k += maxAsig;
  }
  return renumerar(inst, ancho, areaMin);
}

// ---------------------------------------------------------------------------------------
function caja(inst, ancho, alto, j) {
  let y0 = Infinity; let y1 = -1; let x0 = Infinity; let x1 = -1;
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      if (inst[y * ancho + x] !== j) continue;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
    }
  }
  return [y0, y1 + 1, x0, x1 + 1];
}

/**
 * Una pasada del modelo sobre un recorte de la fuente -> probabilidades (C, alto, ancho).
 * fuente = {rgba, ancho, alto}; recorte = [x0, y0, w, h] en píxeles de la fuente.
 */
async function pasada(inferir, fuente, recorte, ancho, alto) {
  const entrada = redimensionarCv2(fuente.rgba, fuente.ancho, fuente.alto, S, recorte);
  const { prob, logits } = await inferir(entrada);
  return { prob, p: probabilidades(logits, C, S, ancho, alto) };
}

/**
 * predecir._pasada_recorte en modo "promedio": la caja [y0, y1, x0, x1) de una zona (a resolución
 * de trabajo) con margen, recortada de la fuente a resolución completa, pasa por el modelo y se
 * promedia con la primera pasada -> {y0, y1, x0, x1, bw, bh, m2 (clases de la caja)}.
 */
async function pasadaRecorte(inferir, fuente, esc, p1, caja, ancho, alto) {
  const n = ancho * alto;
  let [y0, y1, x0, x1] = caja;
  const my = redondear(MARGEN_RECORTE * (y1 - y0));
  const mx = redondear(MARGEN_RECORTE * (x1 - x0));
  y0 = Math.max(0, y0 - my); y1 = Math.min(alto, y1 + my);
  x0 = Math.max(0, x0 - mx); x1 = Math.min(ancho, x1 + mx);
  // imagen[int(y0 / esc):int(ceil(y1 / esc)), int(x0 / esc):int(ceil(x1 / esc))]
  const fy0 = Math.trunc(y0 / esc);
  const fy1 = Math.min(fuente.alto, Math.ceil(y1 / esc));
  const fx0 = Math.trunc(x0 / esc);
  const fx1 = Math.min(fuente.ancho, Math.ceil(x1 / esc));
  const bh = y1 - y0;
  const bw = x1 - x0;
  const nb = bh * bw;
  const { p: p2 } = await pasada(inferir, fuente, [fx0, fy0, fx1 - fx0, fy1 - fy0], bw, bh);
  // promedio: ((p1[:, caja] + p2) / 2).argmax(0), en float32
  const m2 = new Uint8Array(nb);
  for (let yy = 0; yy < bh; yy++) {
    for (let xx = 0; xx < bw; xx++) {
      const b = yy * bw + xx;
      const g = (y0 + yy) * ancho + x0 + xx;
      let mejor = 0;
      let max = -Infinity;
      for (let c = 0; c < C; c++) {
        const v = Math.fround(p1[c * n + g] + p2[c * nb + b]);
        if (v > max) { max = v; mejor = c; }
      }
      m2[b] = mejor;
    }
  }
  return { y0, y1, x0, x1, bw, bh, m2 };
}

/**
 * predecir._refinar_por_hoja en modo "promedio": cada hoja se recorta (con margen) de la
 * fuente a resolución completa, se vuelve a segmentar y se promedia con la primera pasada.
 */
async function refinarPorHoja(inferir, fuente, esc, p1, inst, ancho, alto, progreso) {
  const n = ancho * alto;
  // Celdas de Voronoi de las hojas: distanceTransformWithLabels(inst == 0), etiqueta = hoja
  const libre = new Uint8Array(n);
  for (let i = 0; i < n; i++) libre[i] = inst[i] === 0 ? 1 : 0;
  const { etiquetas: celda } = distancia(libre, ancho, alto, inst);

  const nueva = new Uint8Array(n);
  const nuevasInst = new Int32Array(n);
  let k = 0;
  let maxInst = 0;
  for (let i = 0; i < n; i++) if (inst[i] > maxInst) maxInst = inst[i];
  for (let j = 1; j <= maxInst; j++) {
    progreso(`segunda pasada, hoja ${j} de ${maxInst}`);
    const { y0, x0, bw, bh, m2 } = await pasadaRecorte(inferir, fuente, esc, p1, caja(inst, ancho, alto, j), ancho, alto);
    const nb = bw * bh;
    const binaria = new Uint8Array(nb);
    for (let yy = 0; yy < bh; yy++) {
      for (let xx = 0; xx < bw; xx++) {
        const b = yy * bw + xx;
        binaria[b] = celda[(y0 + yy) * ancho + x0 + xx] === j && m2[b] >= 1 ? 1 : 0;
      }
    }
    const cc = componentes(binaria, bw, bh);
    const tocaNucleo = new Uint8Array(cc.n);
    for (let yy = 0; yy < bh; yy++) {
      for (let xx = 0; xx < bw; xx++) {
        const c = cc.etiquetas[yy * bw + xx];
        if (c && inst[(y0 + yy) * ancho + x0 + xx] === j) tocaNucleo[c] = 1;
      }
    }
    const nuevo = new Int32Array(cc.n);
    for (let c = 1; c < cc.n; c++) if (tocaNucleo[c]) nuevo[c] = ++k;
    for (let yy = 0; yy < bh; yy++) {
      for (let xx = 0; xx < bw; xx++) {
        const b = yy * bw + xx;
        const c = cc.etiquetas[b];
        if (c && nuevo[c]) {
          const g = (y0 + yy) * ancho + x0 + xx;
          nuevasInst[g] = nuevo[c];
          nueva[g] = m2[b];
        }
      }
    }
  }
  return { mascara: nueva, instancias: renumerar(nuevasInst, ancho) };
}

// ---------------------------------------------------------------------------------------
// SAM: predecir.hojas_sam (método del sistema: SAM + "promedio" + rescate)
export const SAM_AREA_MIN = 0.01; // predecir.SAM_AREA_MIN
export const SAM_FRACCION_HOJA = 0.5; // predecir.SAM_FRACCION_HOJA
export const SAM_CUBIERTA_MIN = 0.5; // predecir.SAM_CUBIERTA_MIN

/**
 * scipy.ndimage.binary_fill_holes (estructura en cruz, 4-conexa) dentro de una caja: el fondo
 * que no llega al borde de la caja es hueco. Equivale a hacerlo en la imagen entera cuando la
 * caja contiene toda la máscara (todo lo de afuera es fondo conectado con el borde).
 * bin: Uint8Array (h x w). Devuelve una máscara nueva con los huecos rellenos.
 */
export function rellenarHuecos(bin, w, h) {
  const n = w * h;
  const afuera = new Uint8Array(n);
  const pila = [];
  const sembrar = (p) => {
    if (!bin[p] && !afuera[p]) { afuera[p] = 1; pila.push(p); }
  };
  for (let x = 0; x < w; x++) { sembrar(x); sembrar((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { sembrar(y * w); sembrar(y * w + w - 1); }
  while (pila.length) {
    const p = pila.pop();
    const x = p % w;
    if (x > 0) sembrar(p - 1);
    if (x < w - 1) sembrar(p + 1);
    if (p >= w) sembrar(p - w);
    if (p < n - w) sembrar(p + w);
  }
  const salida = new Uint8Array(n);
  for (let p = 0; p < n; p++) salida[p] = afuera[p] ? 0 : 1;
  return salida;
}

/** Zona completa (Uint8Array ancho x alto) -> {x0, y0, w, h, bits} recortada a su caja (null si vacía). */
function recortarZona(zona, ancho, alto) {
  let x0 = ancho; let y0 = alto; let x1 = -1; let y1 = -1;
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      if (!zona[y * ancho + x]) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      y1 = y;
    }
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1;
  const h = y1 - y0 + 1;
  const bits = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) bits[y * w + x] = zona[(y0 + y) * ancho + x0 + x];
  return { x0, y0, w, h, bits };
}

/**
 * predecir.hojas_sam. candidatas: las de sam.generarMascaras (orden del NMS), cada una con su
 * caja [x0, y0, x1, y1] inclusiva y `bits` recortados a la caja.
 * - Candidatas >= SAM_AREA_MIN de la foto, de mayor a menor área; fuera las que caen más del 70 %
 *   dentro de las ya aceptadas. Cada una pasa por el modelo (recorte + "promedio"): es hoja si
 *   al menos SAM_FRACCION_HOJA de sus píxeles sale hoja o lesión; si más de la mitad de eso es
 *   lesión, es una pieza de lesión y se une después a la hoja vecina (dilatación 7x7).
 * - Rescate: las hojas del método normal que SAM cubre en menos de SAM_CUBIERTA_MIN se agregan.
 * - Relleno de huecos y renumeración de izquierda a derecha.
 */
async function hojasSam(inferir, fuente, esc, p1, candidatas, ancho, alto, progreso) {
  const n = ancho * alto;
  const ocupado = new Uint8Array(n);
  const hojas = []; // {x0, y0, w, h, bits, clases(g) -> clase}
  const piezas = [];
  const orden = candidatas.map((c, i) => i).sort((a, b) => candidatas[b].area - candidatas[a].area);
  let vistas = 0;
  for (const i of orden) {
    const c = candidatas[i];
    const area = c.area;
    if (area < SAM_AREA_MIN * n) continue;
    const [x0, y0, x1, y1] = c.caja;
    const w = x1 - x0 + 1;
    const h = y1 - y0 + 1;
    let solapa = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) if (c.bits[y * w + x] && ocupado[(y0 + y) * ancho + x0 + x]) solapa++;
    }
    if (solapa > 0.7 * area) continue;
    vistas++;
    progreso(`SAM: revisar la candidata ${vistas}`);
    const r = await pasadaRecorte(inferir, fuente, esc, p1, [y0, y1 + 1, x0, x1 + 1], ancho, alto);
    let hoja = 0;
    let lesion = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (!c.bits[y * w + x]) continue;
        const v = r.m2[(y0 + y - r.y0) * r.bw + (x0 + x - r.x0)];
        if (v >= 1) hoja++;
        if (v >= CLASES_LESION[0]) lesion++;
      }
    }
    if (hoja < SAM_FRACCION_HOJA * area) continue;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) if (c.bits[y * w + x]) ocupado[(y0 + y) * ancho + x0 + x] = 1;
    }
    // clases = zeros; clases[caja del recorte] = max(m2, 1)
    const clases = (g) => {
      const yy = Math.floor(g / ancho) - r.y0;
      const xx = (g % ancho) - r.x0;
      if (yy < 0 || xx < 0 || yy >= r.bh || xx >= r.bw) return 0;
      return Math.max(r.m2[yy * r.bw + xx], 1);
    };
    (lesion > 0.5 * hoja ? piezas : hojas).push({ x0, y0, w, h, bits: c.bits, clases });
  }

  // Rescate con el método normal (separación por distancia + segunda pasada "promedio")
  const cubierto = new Uint8Array(n);
  for (const s of hojas) {
    for (let y = 0; y < s.h; y++) {
      for (let x = 0; x < s.w; x++) if (s.bits[y * s.w + x]) cubierto[(s.y0 + y) * ancho + s.x0 + x] = 1;
    }
  }
  let mascaraN = argmaxCanales(p1, C, n);
  let instN = separarHojas(mascaraN, ancho, alto);
  let maxN = 0;
  for (let i = 0; i < n; i++) if (instN[i] > maxN) maxN = instN[i];
  if (maxN) {
    ({ mascara: mascaraN, instancias: instN } = await refinarPorHoja(inferir, fuente, esc, p1, instN, ancho, alto, progreso));
    maxN = 0;
    for (let i = 0; i < n; i++) if (instN[i] > maxN) maxN = instN[i];
  }
  const tamZona = new Float64Array(maxN + 1);
  const tapada = new Float64Array(maxN + 1);
  for (let i = 0; i < n; i++) {
    const j = instN[i];
    if (!j) continue;
    tamZona[j]++;
    if (cubierto[i]) tapada[j]++;
  }
  const mN = mascaraN;
  const rescatadas = [];
  for (let j = 1; j <= maxN; j++) {
    if (!(tapada[j] < SAM_CUBIERTA_MIN * tamZona[j])) continue;
    const zona = new Uint8Array(n);
    for (let i = 0; i < n; i++) zona[i] = instN[i] === j ? 1 : 0;
    const r = recortarZona(zona, ancho, alto);
    if (r) hojas.push({ ...r, clases: (g) => Math.max(mN[g], 1) });
    rescatadas.push(j);
  }

  const instancias = new Int32Array(n);
  const mascara = new Uint8Array(n);
  hojas.forEach((s, k) => {
    const lleno = rellenarHuecos(s.bits, s.w, s.h);
    for (let y = 0; y < s.h; y++) {
      for (let x = 0; x < s.w; x++) {
        const g = (s.y0 + y) * ancho + s.x0 + x;
        if (lleno[y * s.w + x] && !instancias[g]) {
          instancias[g] = k + 1;
          mascara[g] = s.clases(g);
        }
      }
    }
  });
  for (const s of piezas) {
    // cv2.dilate(seg, ones(7, 7)): vecinas = instancias dentro de la pieza dilatada 3 px
    const votos = new Map();
    const ya0 = Math.max(0, s.y0 - 3);
    const ya1 = Math.min(alto - 1, s.y0 + s.h - 1 + 3);
    const xa0 = Math.max(0, s.x0 - 3);
    const xa1 = Math.min(ancho - 1, s.x0 + s.w - 1 + 3);
    for (let y = ya0; y <= ya1; y++) {
      for (let x = xa0; x <= xa1; x++) {
        const v = instancias[y * ancho + x];
        if (!v) continue;
        let dentro = false;
        for (let dy = -3; dy <= 3 && !dentro; dy++) {
          const yy = y + dy - s.y0;
          if (yy < 0 || yy >= s.h) continue;
          for (let dx = -3; dx <= 3; dx++) {
            const xx = x + dx - s.x0;
            if (xx >= 0 && xx < s.w && s.bits[yy * s.w + xx]) { dentro = true; break; }
          }
        }
        if (dentro) votos.set(v, (votos.get(v) ?? 0) + 1);
      }
    }
    if (!votos.size) continue;
    let elegida = 0;
    let max = -1;
    for (const [v, cuenta] of votos) if (cuenta > max || (cuenta === max && v < elegida)) { max = cuenta; elegida = v; }
    for (let y = 0; y < s.h; y++) {
      for (let x = 0; x < s.w; x++) {
        const g = (s.y0 + y) * ancho + s.x0 + x;
        if (s.bits[y * s.w + x] && !instancias[g]) {
          instancias[g] = elegida;
          mascara[g] = s.clases(g);
        }
      }
    }
  }
  for (let k = 1; k <= hojas.length; k++) {
    const zona = new Uint8Array(n);
    for (let i = 0; i < n; i++) zona[i] = instancias[i] === k ? 1 : 0;
    const r = recortarZona(zona, ancho, alto);
    if (!r) continue;
    const lleno = rellenarHuecos(r.bits, r.w, r.h);
    for (let y = 0; y < r.h; y++) {
      for (let x = 0; x < r.w; x++) {
        const g = (r.y0 + y) * ancho + r.x0 + x;
        if (lleno[y * r.w + x] && !instancias[g]) {
          instancias[g] = k;
          mascara[g] = 1;
        }
      }
    }
  }
  return {
    mascara,
    instancias: renumerar(instancias, ancho),
    conteo: { candidatasRevisadas: vistas, hojasSam: hojas.length - rescatadas.length, piezasLesion: piezas.length, rescatadas: rescatadas.length },
  };
}

function severidadHoja(conteo) {
  let total = 0;
  for (let c = 1; c < C; c++) total += conteo[c];
  const lesiones = {};
  let lesion = 0;
  for (const c of CLASES_LESION) {
    lesiones[CLASES_MASCARA[c]] = total ? (100 * conteo[c]) / total : 0;
    lesion += conteo[c];
  }
  return { severidad: total ? (100 * lesion) / total : 0, lesiones };
}

/**
 * predecir.predecir(modelo, imagen, segunda_pasada="promedio" | None, sam=None | generador).
 * inferir(Float32Array 3xSxS) -> Promise<{prob, logits}> (salidas del ONNX).
 * fuente = {rgba, ancho, alto}: la foto (si se redujo antes, `factor` = fuente / original).
 * sam (opcional): async ({rgb, ancho, alto}) -> {candidatas, ...} (sam.generarMascaras sobre la
 * imagen de trabajo, que se arma aquí con INTER_AREA como en predecir.hojas_sam). Con SAM, las
 * hojas las propone SAM (modo "en la planta"); sin SAM, separación por distancia (fondo controlado).
 * Devuelve la clase de la imagen, las hojas, y mascara e instancias a resolución de trabajo.
 */
export async function predecirHojas(inferir, fuente, anchoOriginal, altoOriginal,
  { segundaPasada = true, factor = 1, progreso = () => {}, sam = null } = {}) {
  const esc = Math.min(1, LADO_TRABAJO / Math.max(altoOriginal, anchoOriginal));
  const alto = redondear(altoOriginal * esc);
  const ancho = redondear(anchoOriginal * esc);
  const n = ancho * alto;
  const escFuente = esc / factor; // con factor = 1 es exactamente el esc de Python
  const tiempos = {};
  let t0 = Date.now();
  progreso("primera pasada");
  const { prob, p: p1 } = await pasada(inferir, fuente, null, ancho, alto);
  tiempos.primeraPasadaMs = Date.now() - t0;
  t0 = Date.now();
  let mascara;
  let instancias;
  let nHojas = 0;
  let infoSam = null;
  if (sam) {
    progreso("SAM: imagen de trabajo");
    const rgb = esc < 1 && (fuente.ancho !== ancho || fuente.alto !== alto)
      ? reducirArea(fuente.rgba, fuente.ancho, fuente.alto, ancho, alto)
      : rgbDeRgba(fuente.rgba, ancho, alto);
    tiempos.trabajoMs = Date.now() - t0;
    t0 = Date.now();
    const generado = await sam({ rgb, ancho, alto });
    tiempos.samMs = Date.now() - t0;
    t0 = Date.now();
    const r = await hojasSam(inferir, fuente, escFuente, p1, generado.candidatas, ancho, alto, progreso);
    tiempos.hojasSamMs = Date.now() - t0;
    ({ mascara, instancias } = r);
    for (let i = 0; i < n; i++) if (!instancias[i]) mascara[i] = 0;
    infoSam = { ...r.conteo, ...(generado.conteo ?? {}), tiempos: generado.tiempos };
  } else {
  progreso("separar hojas");
  mascara = argmaxCanales(p1, C, n);
  instancias = separarHojas(mascara, ancho, alto);
  tiempos.separarMs = Date.now() - t0;
  for (let i = 0; i < n; i++) if (instancias[i] > nHojas) nHojas = instancias[i];
  if (segundaPasada && nHojas) {
    t0 = Date.now();
    ({ mascara, instancias } = await refinarPorHoja(inferir, fuente, escFuente, p1, instancias, ancho, alto, progreso));
    for (let i = 0; i < n; i++) if (!instancias[i]) mascara[i] = 0;
    tiempos.segundaPasadaMs = Date.now() - t0;
  }
  }
  nHojas = 0;
  for (let i = 0; i < n; i++) if (instancias[i] > nHojas) nHojas = instancias[i];

  const conteos = Array.from({ length: nHojas + 1 }, () => new Float64Array(C));
  const cajas = Array.from({ length: nHojas + 1 }, () => [Infinity, -1, Infinity, -1]);
  const areas = new Float64Array(nHojas + 1);
  for (let y = 0; y < alto; y++) {
    for (let x = 0; x < ancho; x++) {
      const i = y * ancho + x;
      const j = instancias[i];
      if (!j) continue;
      conteos[j][mascara[i]]++;
      areas[j]++;
      const b = cajas[j];
      if (x < b[0]) b[0] = x;
      if (x > b[1]) b[1] = x;
      if (y < b[2]) b[2] = y;
      if (y > b[3]) b[3] = y;
    }
  }
  const hojas = [];
  for (let j = 1; j <= nHojas; j++) {
    const { severidad, lesiones } = severidadHoja(conteos[j]);
    let clase = "Healthy";
    let confianza = 1 - severidad / 100;
    if (severidad > UMBRAL_SANA) {
      clase = Object.keys(lesiones).reduce((a, b) => (lesiones[b] > lesiones[a] ? b : a));
      confianza = lesiones[clase] / severidad;
    }
    const [x0, x1, y0, y1] = cajas[j];
    hojas.push({ hoja: j, clase, confianza, severidad, lesiones, caja: [x0, y0, x1 + 1, y1 + 1], areaPct: (100 * areas[j]) / n });
  }
  let k = 0;
  for (let i = 1; i < prob.length; i++) if (prob[i] > prob[k]) k = i;
  return { claseImagen: k, confianzaImagen: prob[k], prob, hojas, mascara, instancias, ancho, alto, tiempos, sam: infoSam };
}
