// SAM 2.1 en el navegador: el generador automático de máscaras de sam2==1.1.0
// (SAM2AutomaticMaskGenerator con los parámetros de src/predecir.cargar_sam) sobre los dos ONNX de
// scripts/exportar_sam_onnx.py. Sin dependencias del navegador: corre igual en un Web Worker y en
// Node (scripts/verificar_sam_js.py lo compara con Python).
//
// Pasos, como en Python:
// 1. imagen de trabajo (predecir.hojas_sam): cv2.resize(INTER_AREA) a lado mayor <= 1024;
// 2. entrada del codificador (SAM2Transforms): ToTensor + Resize((1024, 1024)) bilineal;
// 3. rejilla de 24x24 puntos (build_point_grid) -> transform_coords -> decodificador por lotes;
// 4. por cada máscara (3 por punto): IoU predicho > 0,8; ampliación bilineal de los logits de
//    256x256 al tamaño de trabajo (postprocess_masks); estabilidad >= 0,9; binaria > 0; caja;
// 5. NMS de cajas (torchvision.ops.nms, umbral 0,7) con el IoU predicho como puntaje.
// Cada candidata se guarda recortada a su caja (memoria) y se devuelve como generate() las
// entrega: en el orden del NMS (puntaje de mayor a menor).

export const SAM_PUNTOS = 24; // predecir.SAM_PUNTOS
export const SAM_LADO = 1024; // image_size de SAM 2.1
const PRED_IOU = Math.fround(0.8); // pred_iou_thresh (comparado en float32, como torch)
const ESTABILIDAD = Math.fround(0.9); // stability_score_thresh
const OFFSET = 1; // stability_score_offset; mask_threshold = 0
const NMS = 0.7; // box_nms_thresh (torchvision compara el IoU float32 con el umbral double)
const f32 = Math.fround;

// ---------------------------------------------------------------------------------------
/** cvRound / saturate_cast<uchar>(float): redondeo con las mitades al par y recorte a 0..255. */
function aByte(x) {
  const piso = Math.floor(x);
  const resto = x - piso;
  let r = resto > 0.5 ? piso + 1 : resto < 0.5 ? piso : piso % 2 === 0 ? piso : piso + 1;
  if (r < 0) r = 0; else if (r > 255) r = 255;
  return r;
}

/** computeResizeAreaTab de OpenCV (resize.cpp): pesos de cada píxel de origen por píxel de destino. */
function tablaArea(origen, destino, escala) {
  const di = [];
  const si = [];
  const alfa = [];
  for (let dx = 0; dx < destino; dx++) {
    const fsx1 = dx * escala;
    const fsx2 = fsx1 + escala;
    const celda = Math.min(escala, origen - fsx1);
    let sx1 = Math.ceil(fsx1);
    let sx2 = Math.floor(fsx2);
    sx2 = Math.min(sx2, origen - 1);
    sx1 = Math.min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) { di.push(dx); si.push(sx1 - 1); alfa.push(f32((sx1 - fsx1) / celda)); }
    for (let sx = sx1; sx < sx2; sx++) { di.push(dx); si.push(sx); alfa.push(f32(1 / celda)); }
    if (fsx2 - sx2 > 1e-3) {
      di.push(dx); si.push(sx2); alfa.push(f32(Math.min(Math.min(fsx2 - sx2, 1), celda) / celda));
    }
  }
  return { di: Int32Array.from(di), si: Int32Array.from(si), alfa: Float32Array.from(alfa) };
}

/**
 * cv2.resize(imagen, (ancho, alto), interpolation=cv2.INTER_AREA) para reducir una imagen RGBA a
 * RGB (alto x ancho x 3). Escala entera: promedio de bloques (resizeAreaFast; con escala 2, la
 * fórmula SIMD (a+b+c+d+2)>>2). Si no: resizeArea_<uchar, float> con sus tablas de pesos.
 */
export function reducirArea(rgba, anchoO, altoO, ancho, alto) {
  const salida = new Uint8Array(ancho * alto * 3);
  const escX = 1 / (ancho / anchoO); // scale_x = 1. / inv_scale_x, en double como OpenCV
  const escY = 1 / (alto / altoO);
  const iescX = Math.round(escX);
  const iescY = Math.round(escY);
  if (Math.abs(escX - iescX) < Number.EPSILON && Math.abs(escY - iescY) < Number.EPSILON) {
    const area = iescX * iescY;
    const esc = f32(1 / area);
    for (let dy = 0; dy < alto; dy++) {
      for (let dx = 0; dx < ancho; dx++) {
        for (let c = 0; c < 3; c++) {
          let suma = 0;
          for (let sy = 0; sy < iescY; sy++) {
            const fila = ((dy * iescY + sy) * anchoO + dx * iescX) * 4 + c;
            for (let sx = 0; sx < iescX; sx++) suma += rgba[fila + sx * 4];
          }
          salida[(dy * ancho + dx) * 3 + c] = area === 4 && iescX === 2 ? (suma + 2) >> 2 : aByte(f32(suma * esc));
        }
      }
    }
    return salida;
  }
  const tx = tablaArea(anchoO, ancho, escX);
  const ty = tablaArea(altoO, alto, escY);
  const w3 = ancho * 3;
  const buf = new Float32Array(w3);
  const suma = new Float32Array(w3);
  let previo = ty.di[0];
  for (let j = 0; j < ty.di.length; j++) {
    const beta = ty.alfa[j];
    const dy = ty.di[j];
    const base = ty.si[j] * anchoO * 4;
    buf.fill(0);
    for (let k = 0; k < tx.di.length; k++) {
      const s = base + tx.si[k] * 4;
      const d = tx.di[k] * 3;
      const a = tx.alfa[k];
      buf[d] = f32(buf[d] + f32(rgba[s] * a));
      buf[d + 1] = f32(buf[d + 1] + f32(rgba[s + 1] * a));
      buf[d + 2] = f32(buf[d + 2] + f32(rgba[s + 2] * a));
    }
    if (dy !== previo) {
      const o = previo * w3;
      for (let x = 0; x < w3; x++) {
        salida[o + x] = aByte(suma[x]);
        suma[x] = f32(beta * buf[x]);
      }
      previo = dy;
    } else {
      for (let x = 0; x < w3; x++) suma[x] = f32(suma[x] + f32(beta * buf[x]));
    }
  }
  const o = previo * w3;
  for (let x = 0; x < w3; x++) salida[o + x] = aByte(suma[x]);
  return salida;
}

/** RGBA -> RGB sin cambiar el tamaño (la imagen de trabajo cuando la foto ya cabe en 1024). */
export function rgbDeRgba(rgba, ancho, alto) {
  const n = ancho * alto;
  const rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    rgb[3 * i] = rgba[4 * i];
    rgb[3 * i + 1] = rgba[4 * i + 1];
    rgb[3 * i + 2] = rgba[4 * i + 2];
  }
  return rgb;
}

// ---------------------------------------------------------------------------------------
/**
 * Pesos de torch.nn.functional.interpolate(bilinear, antialias=True) para un eje
 * (_compute_weights_aa). Al ampliar (o con el mismo tamaño) son los de la bilineal normal; la
 * imagen de trabajo nunca supera 1024, así que siempre es este caso.
 */
function pesosAA(entrada, salida) {
  // Mismas operaciones y tipos que ATen (_compute_weights_aa con scalar_t = float)
  const escala = f32(entrada / salida);
  const soporte = escala >= 1 ? escala : 1;
  const inv = escala >= 1 ? f32(1 / escala) : 1;
  const min = new Int32Array(salida);
  const pesos = [];
  for (let i = 0; i < salida; i++) {
    const centro = f32(escala * (i + 0.5));
    const xmin = Math.max(Math.trunc(centro - soporte + 0.5), 0);
    const xmax = Math.min(Math.trunc(centro + soporte + 0.5), entrada);
    const w = [];
    let total = 0;
    for (let j = 0; j < xmax - xmin; j++) {
      let x = f32(f32(f32(j + xmin) - centro) + 0.5) * inv;
      x = f32(x);
      if (x < 0) x = -x;
      const v = x < 1 ? f32(1 - x) : 0;
      w.push(v);
      total = f32(total + v);
    }
    min[i] = xmin;
    pesos.push(Float32Array.from(w.map((v) => (total ? f32(v / total) : v))));
  }
  return { min, pesos };
}

/**
 * Imagen de trabajo RGB uint8 -> entrada del codificador: Float32Array (3, 1024, 1024) en [0, 1]
 * (ToTensor + Resize((1024, 1024)) de SAM2Transforms; primero el eje horizontal, como torch).
 * La suma `t += src * w` de ATen se compila como FMA (un solo redondeo): t = f32(t + a * b).
 * Comprobado contra torch en 9 imágenes (ampliación y mismo tamaño): 0 valores distintos.
 */
export function entradaSam(rgb, ancho, alto, lado = SAM_LADO) {
  const px = pesosAA(ancho, lado);
  const py = pesosAA(alto, lado);
  const plano = lado * lado;
  const salida = new Float32Array(3 * plano);
  const horizontal = new Float32Array(alto * lado);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < alto; y++) {
      for (let x = 0; x < lado; x++) {
        const w = px.pesos[x];
        const s0 = (y * ancho + px.min[x]) * 3 + c;
        let t = f32(f32(rgb[s0] / 255) * w[0]);
        for (let j = 1; j < w.length; j++) t = f32(t + f32(rgb[s0 + 3 * j] / 255) * w[j]);
        horizontal[y * lado + x] = ancho === lado ? f32(rgb[(y * ancho + x) * 3 + c] / 255) : t;
      }
    }
    for (let y = 0; y < lado; y++) {
      const w = py.pesos[y];
      const f0 = py.min[y];
      for (let x = 0; x < lado; x++) {
        let t;
        if (alto === lado) t = horizontal[y * lado + x];
        else {
          t = f32(horizontal[f0 * lado + x] * w[0]);
          for (let j = 1; j < w.length; j++) t = f32(t + horizontal[(f0 + j) * lado + x] * w[j]);
        }
        salida[c * plano + y * lado + x] = t;
      }
    }
  }
  return salida;
}

/**
 * Rejilla de puntos de SAM (build_point_grid) en píxeles de la imagen de trabajo (float64, como
 * numpy) y en la entrada de 1024 (Float32Array (n, 1, 2): transform_coords con normalize=True).
 */
export function rejillaSam(ancho, alto, n = SAM_PUNTOS, lado = SAM_LADO) {
  const offset = 1 / (2 * n);
  const paso = (1 - offset - offset) / (n - 1); // np.linspace(offset, 1 - offset, n)
  const lin = Array.from({ length: n }, (_, i) => (i === n - 1 ? 1 - offset : offset + i * paso));
  const pixeles = [];
  const entrada = new Float32Array(n * n * 2);
  for (let fy = 0; fy < n; fy++) {
    for (let fx = 0; fx < n; fx++) {
      const px = lin[fx] * ancho;
      const py = lin[fy] * alto;
      const k = pixeles.length;
      pixeles.push([px, py]);
      entrada[2 * k] = f32(f32(f32(px) / ancho) * lado);
      entrada[2 * k + 1] = f32(f32(f32(py) / alto) * lado);
    }
  }
  return { pixeles, entrada };
}

// ---------------------------------------------------------------------------------------
/** Índices y pesos de F.interpolate(bilinear, align_corners=False) de `s` a `m` (float32). */
function ejeBilineal(s, m) {
  const i0 = new Int32Array(m);
  const i1 = new Int32Array(m);
  const w0 = new Float32Array(m);
  const w1 = new Float32Array(m);
  const esc = f32(s / m);
  for (let d = 0; d < m; d++) {
    let x = f32(f32(esc * f32(d + 0.5)) - 0.5);
    if (x < 0) x = 0;
    const i = Math.min(Math.floor(x), s - 1);
    const l = Math.min(Math.max(f32(x - i), 0), 1);
    i0[d] = i;
    i1[d] = i < s - 1 ? i + 1 : i;
    w1[d] = l;
    w0[d] = f32(1 - l);
  }
  return { i0, i1, w0, w1 };
}

/**
 * Prepara el posproceso de las máscaras para una imagen de trabajo de ancho x alto: la
 * ampliación de los logits de 256x256 (postprocess_masks), la estabilidad, la binarización y la
 * caja. Devuelve procesar(logits256, desplazamiento) -> candidata recortada o null.
 */
export function crearPosproceso(ancho, alto, s = 256) {
  const ex = ejeBilineal(s, ancho);
  const ey = ejeBilineal(s, alto);
  const horizontal = new Float32Array(s * ancho);
  const binaria = new Uint8Array(ancho * alto);
  return (logits, base) => {
    for (let y = 0; y < s; y++) {
      const r = base + y * s;
      const o = y * ancho;
      for (let x = 0; x < ancho; x++) {
        horizontal[o + x] = f32(f32(logits[r + ex.i0[x]] * ex.w0[x]) + f32(logits[r + ex.i1[x]] * ex.w1[x]));
      }
    }
    let inter = 0;
    let union = 0;
    let x0 = ancho; let y0 = alto; let x1 = -1; let y1 = -1;
    for (let y = 0; y < alto; y++) {
      const a = ey.i0[y] * ancho;
      const b = ey.i1[y] * ancho;
      const h0 = ey.w0[y];
      const h1 = ey.w1[y];
      const o = y * ancho;
      let fila = false;
      for (let x = 0; x < ancho; x++) {
        const v = f32(f32(horizontal[a + x] * h0) + f32(horizontal[b + x] * h1));
        if (v > -OFFSET) {
          union++;
          if (v > OFFSET) inter++;
        }
        if (v > 0) {
          binaria[o + x] = 1;
          fila = true;
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
        } else binaria[o + x] = 0;
      }
      if (fila) {
        if (y < y0) y0 = y;
        y1 = y;
      }
    }
    const estabilidad = union ? f32(inter / union) : NaN;
    if (!(estabilidad >= ESTABILIDAD)) return null;
    if (x1 < 0) return { caja: [0, 0, 0, 0], area: 0, estabilidad, bits: new Uint8Array(0) };
    const w = x1 - x0 + 1;
    const h = y1 - y0 + 1;
    const bits = new Uint8Array(w * h);
    let area = 0;
    for (let y = 0; y < h; y++) {
      const o = (y0 + y) * ancho + x0;
      for (let x = 0; x < w; x++) {
        const v = binaria[o + x];
        bits[y * w + x] = v;
        area += v;
      }
    }
    return { caja: [x0, y0, x1, y1], area, estabilidad, bits };
  };
}

/** torchvision.ops.nms (cajas xyxy, puntaje descendente con orden estable) -> índices que quedan. */
export function nms(cajas, puntajes, umbral = NMS) {
  const orden = puntajes.map((_, i) => i).sort((a, b) => puntajes[b] - puntajes[a]);
  const areas = cajas.map(([x0, y0, x1, y1]) => f32(f32(x1 - x0) * f32(y1 - y0)));
  const suprimida = new Uint8Array(cajas.length);
  const quedan = [];
  for (let a = 0; a < orden.length; a++) {
    const i = orden[a];
    if (suprimida[i]) continue;
    quedan.push(i);
    const [ix0, iy0, ix1, iy1] = cajas[i];
    for (let b = a + 1; b < orden.length; b++) {
      const j = orden[b];
      if (suprimida[j]) continue;
      const [jx0, jy0, jx1, jy1] = cajas[j];
      const w = Math.max(0, f32(Math.min(ix1, jx1) - Math.max(ix0, jx0)));
      const h = Math.max(0, f32(Math.min(iy1, jy1) - Math.max(iy0, jy0)));
      const inter = f32(w * h);
      const ovr = f32(inter / f32(f32(areas[i] + areas[j]) - inter));
      if (ovr > umbral) suprimida[j] = 1;
    }
  }
  return quedan;
}

/**
 * Generador automático completo sobre los ONNX.
 * - codificar(Float32Array 3x1024x1024) -> Promise<{image_embed, high_res_feats_0, high_res_feats_1}>
 *   (tensores del runtime, que se pasan tal cual al decodificador);
 * - decodificar(caracteristicas, Float32Array (b,1,2), b) -> Promise<{low: Float32Array (b,3,256,256), iou: Float32Array (b,3)}>;
 * - rgb: imagen de trabajo (alto x ancho x 3).
 * Devuelve {candidatas, tiempos, puntos}; cada candidata: {caja [x0,y0,x1,y1] inclusiva, area,
 * iou, estabilidad, punto, bits (recorte de la caja, 1 = máscara)}.
 */
export async function generarMascaras(codificar, decodificar, rgb, ancho, alto,
  { lote = 8, progreso = () => {}, liberarCodificador = null } = {}) {
  const tiempos = {};
  let t0 = Date.now();
  progreso("SAM: preparar la imagen");
  const entrada = entradaSam(rgb, ancho, alto);
  tiempos.entradaMs = Date.now() - t0;
  t0 = Date.now();
  progreso("SAM: codificar la imagen");
  const feats = await codificar(entrada);
  tiempos.codificadorMs = Date.now() - t0;
  if (liberarCodificador) await liberarCodificador();

  const { pixeles, entrada: puntos } = rejillaSam(ancho, alto);
  const n = pixeles.length;
  const posproceso = crearPosproceso(ancho, alto);
  const lista = [];
  let msDecodificador = 0;
  let msPosproceso = 0;
  let pasanIou = 0;
  for (let i = 0; i < n; i += lote) {
    const b = Math.min(lote, n - i);
    progreso(`SAM: puntos ${i + 1}-${i + b} de ${n}`);
    let t = Date.now();
    const { low, iou } = await decodificar(feats, puntos.slice(2 * i, 2 * (i + b)), b);
    msDecodificador += Date.now() - t;
    t = Date.now();
    for (let p = 0; p < b; p++) {
      for (let k = 0; k < 3; k++) {
        const q = iou[3 * p + k];
        if (!(q > PRED_IOU)) continue;
        pasanIou++;
        const c = posproceso(low, (3 * p + k) * 256 * 256);
        if (c) lista.push({ ...c, iou: q, punto: pixeles[i + p] });
      }
    }
    msPosproceso += Date.now() - t;
  }
  tiempos.decodificadorMs = msDecodificador;
  tiempos.posprocesoMs = msPosproceso;
  t0 = Date.now();
  const quedan = lista.length ? nms(lista.map((c) => c.caja), lista.map((c) => c.iou)) : [];
  tiempos.nmsMs = Date.now() - t0;
  return {
    candidatas: quedan.map((i) => lista[i]),
    tiempos,
    conteo: { puntos: n, mascaras: 3 * n, pasanIou, pasanEstabilidad: lista.length, despuesNms: quedan.length },
  };
}

/** Candidata recortada -> máscara completa (Uint8Array ancho x alto). */
export function mascaraCompleta(c, ancho, alto) {
  const m = new Uint8Array(ancho * alto);
  if (!c.area) return m;
  const [x0, y0, x1] = c.caja;
  const w = x1 - x0 + 1;
  const h = c.bits.length / w;
  for (let y = 0; y < h; y++) m.set(c.bits.subarray(y * w, (y + 1) * w), (y0 + y) * ancho + x0);
  return m;
}
