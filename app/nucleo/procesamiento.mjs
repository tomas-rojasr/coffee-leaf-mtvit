// Pre y posproceso del modelo, sin dependencias del navegador (se prueba con Node:
// scripts/verificar_procesamiento_js.py). Reproduce src/predecir.py, modo "una pasada".

export const S = 384; // img_size del checkpoint
export const LADO_TRABAJO = 1024; // predecir.LADO_TRABAJO
export const UMBRAL_SANA = 0.05; // predecir.UMBRAL_SANA (% de lesión)
export const CLASES = ["Cercospora", "Healthy", "Miner", "Phoma", "Rust"];
export const CLASES_MASCARA = ["fondo", "hoja", "Cercospora", "Miner", "Phoma", "Rust"];
export const CLASES_LESION = [2, 3, 4, 5];

/** round() de Python: las mitades van al par (round(2.5) = 2), a diferencia de Math.round. */
export function redondear(x) {
  const piso = Math.floor(x);
  const resto = x - piso;
  if (resto > 0.5) return piso + 1;
  if (resto < 0.5) return piso;
  return piso % 2 === 0 ? piso : piso + 1;
}

/** cvRound: redondeo a entero con las mitades al par (lrint). */
function cvRound(x) {
  return redondear(x);
}

/**
 * RGBA (ancho x alto) -> Float32Array (3, S, S), RGB 0-255, igual que cv2.resize(INTER_LINEAR)
 * de A.Resize en datos.transformaciones, bit a bit: coeficientes en punto fijo de 11 bits
 * (INTER_RESIZE_COEF_SCALE = 2048) calculados en float32, pasada horizontal entera y pasada
 * vertical con la fórmula de la versión SIMD de OpenCV (VResizeLinearVec_32s8u):
 * (((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16) + 2) >> 2.
 * La normalización va dentro del ONNX. Con [x0, y0, w, h] redimensiona solo ese recorte
 * (la segunda pasada de predecir.py).
 */
export function redimensionarCv2(rgba, ancho, alto, s = S, recorte = null) {
  const [ox, oy, rw, rh] = recorte ?? [0, 0, ancho, alto];
  const ejes = (n, m) => {
    const i0 = new Int32Array(m);
    const i1 = new Int32Array(m);
    const a0 = new Int32Array(m);
    const a1 = new Int32Array(m);
    const esc = 1 / (m / n); // scale = 1 / inv_scale, en double como OpenCV
    for (let d = 0; d < m; d++) {
      let f = Math.fround((d + 0.5) * esc - 0.5);
      let i = Math.floor(f);
      f = Math.fround(f - i);
      if (i < 0) { i = 0; f = 0; }
      if (i >= n - 1) { i = n - 1; f = 0; }
      i0[d] = i;
      i1[d] = Math.min(i + 1, n - 1);
      a0[d] = cvRound(Math.fround(1 - f) * 2048);
      a1[d] = cvRound(f * 2048);
    }
    return [i0, i1, a0, a1];
  };
  const [x0, x1, ax0, ax1] = ejes(rw, s);
  const [y0, y1, by0, by1] = ejes(rh, s);
  const plano = s * s;
  const salida = new Float32Array(3 * plano);
  // Pasada horizontal de cada fila de origen que se use (enteros: píxel * coeficiente)
  const filaH = (y) => {
    const h = new Int32Array(3 * s);
    const base = ((oy + y) * ancho + ox) * 4;
    for (let dx = 0; dx < s; dx++) {
      const a = base + x0[dx] * 4;
      const b = base + x1[dx] * 4;
      for (let c = 0; c < 3; c++) h[3 * dx + c] = rgba[a + c] * ax0[dx] + rgba[b + c] * ax1[dx];
    }
    return h;
  };
  const cache = new Map();
  const obtener = (y) => {
    let h = cache.get(y);
    if (!h) {
      h = filaH(y);
      cache.set(y, h);
      if (cache.size > 4) cache.delete(cache.keys().next().value);
    }
    return h;
  };
  for (let dy = 0; dy < s; dy++) {
    const h0 = obtener(y0[dy]);
    const h1 = obtener(y1[dy]);
    const b0 = by0[dy];
    const b1 = by1[dy];
    for (let dx = 0; dx < s; dx++) {
      const o = dy * s + dx;
      for (let c = 0; c < 3; c++) {
        const k = 3 * dx + c;
        let v = (((b0 * (h0[k] >> 4)) >> 16) + ((b1 * (h1[k] >> 4)) >> 16) + 2) >> 2;
        if (v < 0) v = 0; else if (v > 255) v = 255;
        salida[c * plano + o] = v;
      }
    }
  }
  return salida;
}

/** Tamaño de trabajo de predecir(): lado mayor <= LADO_TRABAJO, con round() como Python. */
export function tamanoTrabajo(ancho, alto) {
  const esc = Math.min(1, LADO_TRABAJO / Math.max(ancho, alto));
  return [redondear(ancho * esc), redondear(alto * esc)];
}

/**
 * Logits (C, s, s) -> máscara de clases (alto x ancho) como
 * F.interpolate(bilinear, align_corners=False) + argmax. El softmax no cambia el argmax.
 */
export function mascaraDeLogits(logits, c, s, ancho, alto) {
  const ejes = (m) => {
    const i0 = new Int32Array(m);
    const i1 = new Int32Array(m);
    const f = new Float32Array(m);
    const esc = s / m;
    for (let d = 0; d < m; d++) {
      const x = Math.max((d + 0.5) * esc - 0.5, 0);
      const i = Math.min(Math.floor(x), s - 1);
      i0[d] = i;
      i1[d] = Math.min(i + 1, s - 1);
      f[d] = x - i;
    }
    return [i0, i1, f];
  };
  const [x0, x1, fx] = ejes(ancho);
  const [y0, y1, fy] = ejes(alto);
  const plano = s * s;
  const mascara = new Uint8Array(ancho * alto);
  for (let dy = 0; dy < alto; dy++) {
    const ra = y0[dy] * s;
    const rb = y1[dy] * s;
    const wy = fy[dy];
    for (let dx = 0; dx < ancho; dx++) {
      const a = x0[dx];
      const b = x1[dx];
      const wx = fx[dx];
      let mejor = 0;
      let max = -Infinity;
      for (let k = 0; k < c; k++) {
        const p = k * plano;
        const v = (logits[p + ra + a] * (1 - wx) + logits[p + ra + b] * wx) * (1 - wy)
          + (logits[p + rb + a] * (1 - wx) + logits[p + rb + b] * wx) * wy;
        if (v > max) { max = v; mejor = k; }
      }
      mascara[dy * ancho + dx] = mejor;
    }
  }
  return mascara;
}

/**
 * Logits (C, s, s) -> probabilidades (C, alto, ancho) en float32, como en predecir._pasada:
 * F.interpolate(bilinear, align_corners=False) y después softmax por píxel.
 */
export function probabilidades(logits, c, s, ancho, alto) {
  const ejes = (m) => {
    const i0 = new Int32Array(m);
    const i1 = new Int32Array(m);
    const f = new Float32Array(m);
    const esc = s / m;
    for (let d = 0; d < m; d++) {
      const x = Math.max((d + 0.5) * esc - 0.5, 0);
      const i = Math.min(Math.floor(x), s - 1);
      i0[d] = i;
      i1[d] = Math.min(i + 1, s - 1);
      f[d] = x - i;
    }
    return [i0, i1, f];
  };
  const [x0, x1, fx] = ejes(ancho);
  const [y0, y1, fy] = ejes(alto);
  const plano = s * s;
  const n = ancho * alto;
  const salida = new Float32Array(c * n);
  const v = new Float64Array(c);
  for (let dy = 0; dy < alto; dy++) {
    const ra = y0[dy] * s;
    const rb = y1[dy] * s;
    const wy = fy[dy];
    for (let dx = 0; dx < ancho; dx++) {
      const a = x0[dx];
      const b = x1[dx];
      const wx = fx[dx];
      let max = -Infinity;
      for (let k = 0; k < c; k++) {
        const p = k * plano;
        v[k] = Math.fround((logits[p + ra + a] * (1 - wx) + logits[p + ra + b] * wx) * (1 - wy)
          + (logits[p + rb + a] * (1 - wx) + logits[p + rb + b] * wx) * wy);
        if (v[k] > max) max = v[k];
      }
      let suma = 0;
      for (let k = 0; k < c; k++) {
        v[k] = Math.exp(v[k] - max);
        suma += v[k];
      }
      const o = dy * ancho + dx;
      for (let k = 0; k < c; k++) salida[k * n + o] = v[k] / suma;
    }
  }
  return salida;
}

/** Probabilidades (C, n) -> clase por píxel (argmax; ante un empate, la primera, como torch). */
export function argmaxCanales(prob, c, n) {
  const m = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let mejor = 0;
    let max = prob[i];
    for (let k = 1; k < c; k++) {
      const v = prob[k * n + i];
      if (v > max) { max = v; mejor = k; }
    }
    m[i] = mejor;
  }
  return m;
}

/**
 * Máscara -> severidad (%) = lesión / (hoja + lesión), % por tipo de lesión y enfermedad por
 * lesión dominante (Healthy si la severidad <= UMBRAL_SANA), como predecir._severidad.
 * En esta prueba la máscara entera cuenta como una hoja (todavía sin separar hojas).
 */
export function severidad(mascara) {
  const conteo = new Float64Array(CLASES_MASCARA.length);
  for (let i = 0; i < mascara.length; i++) conteo[mascara[i]]++;
  let total = 0;
  for (let k = 1; k < conteo.length; k++) total += conteo[k];
  const lesiones = {};
  let lesion = 0;
  for (const k of CLASES_LESION) {
    lesiones[CLASES_MASCARA[k]] = total ? (100 * conteo[k]) / total : 0;
    lesion += conteo[k];
  }
  const sev = total ? (100 * lesion) / total : 0;
  let clase = "Healthy";
  let confianza = 1 - sev / 100;
  if (sev > UMBRAL_SANA) {
    clase = Object.keys(lesiones).reduce((a, b) => (lesiones[b] > lesiones[a] ? b : a));
    confianza = lesiones[clase] / sev;
  }
  return { severidad: sev, lesiones, clase, confianza, pixelesHoja: total };
}
