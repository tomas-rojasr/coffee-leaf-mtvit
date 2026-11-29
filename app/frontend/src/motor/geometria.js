// Contorno y centro de cada hoja para el visor, como _contornos y _centro de app/backend/main.py.
// Solo sirven para dibujar (no cambian clase ni severidad): no buscan ser idénticos a OpenCV.
import { distancia } from '@nucleo/hojas.mjs'

/** Recorte de la hoja j dentro de su caja [x0, y0, x1, y1) con un borde de 1 px en 0. */
function recorte(instancias, ancho, j, caja) {
  const [x0, y0, x1, y1] = caja
  const w = x1 - x0 + 2
  const h = y1 - y0 + 2
  const zona = new Uint8Array(w * h)
  for (let y = y0; y < y1; y++) {
    const fila = y * ancho
    const destino = (y - y0 + 1) * w + 1
    for (let x = x0; x < x1; x++) if (instancias[fila + x] === j) zona[destino + x - x0] = 1
  }
  return { zona, w, h, x0, y0 }
}

/**
 * Bordes de la hoja como polígonos cerrados (en esquinas de píxel). Cada píxel de la hoja aporta
 * los lados que dan afuera, orientados en el sentido de las agujas del reloj; al encadenarlos
 * salen los contornos externos (área positiva) y los huecos (negativa), que se descartan.
 */
function lazos(zona, w, h) {
  const V = w + 1
  const desde = []
  const hasta = []
  const salidas = new Map() // vértice -> índices de los lados que salen de él (1 o 2)
  const agregar = (a, b) => {
    const i = desde.length
    desde.push(a)
    hasta.push(b)
    const s = salidas.get(a)
    if (s) s.push(i)
    else salidas.set(a, [i])
  }
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      if (!zona[i]) continue
      const v = y * V + x // esquina superior izquierda
      if (!zona[i - w]) agregar(v, v + 1)
      if (!zona[i + 1]) agregar(v + 1, v + V + 1)
      if (!zona[i + w]) agregar(v + V + 1, v + V)
      if (!zona[i - 1]) agregar(v + V, v)
    }
  }
  const usado = new Uint8Array(desde.length)
  const resultado = []
  for (let e = 0; e < desde.length; e++) {
    if (usado[e]) continue
    const puntos = []
    let actual = e
    while (actual !== undefined) {
      usado[actual] = 1
      puntos.push(desde[actual])
      actual = salidas.get(hasta[actual]).find((k) => !usado[k])
    }
    // Solo las esquinas donde cambia la dirección
    const esquinas = []
    for (let k = 0; k < puntos.length; k++) {
      const a = puntos[(k - 1 + puntos.length) % puntos.length]
      const b = puntos[k]
      const c = puntos[(k + 1) % puntos.length]
      if (b - a !== c - b) esquinas.push([b % V, Math.floor(b / V)])
    }
    resultado.push(esquinas)
  }
  return resultado
}

function area(p) {
  let s = 0
  for (let i = 0; i < p.length; i++) {
    const [xa, ya] = p[i]
    const [xb, yb] = p[(i + 1) % p.length]
    s += xa * yb - xb * ya
  }
  return s / 2
}

// Douglas-Peucker sobre una polilínea abierta (tramo de a a b, ambos incluidos)
function simplificarTramo(p, a, b, tol, marcados) {
  const [xa, ya] = p[a]
  const [xb, yb] = p[b]
  const dx = xb - xa
  const dy = yb - ya
  const largo = Math.hypot(dx, dy) || 1
  let peor = -1
  let dmax = tol
  for (let i = a + 1; i < b; i++) {
    const d = Math.abs(dy * (p[i][0] - xa) - dx * (p[i][1] - ya)) / largo
    if (d > dmax) {
      dmax = d
      peor = i
    }
  }
  if (peor < 0) return
  marcados[peor] = 1
  simplificarTramo(p, a, peor, tol, marcados)
  simplificarTramo(p, peor, b, tol, marcados)
}

/** Polígono cerrado simplificado (como cv2.approxPolyDP con closed=True). */
function simplificar(p, tol) {
  if (p.length <= 4) return p
  let lejos = 0
  let dmax = -1
  for (let i = 1; i < p.length; i++) {
    const d = (p[i][0] - p[0][0]) ** 2 + (p[i][1] - p[0][1]) ** 2
    if (d > dmax) {
      dmax = d
      lejos = i
    }
  }
  const cerrado = [...p, p[0]]
  const marcados = new Uint8Array(cerrado.length)
  marcados[0] = marcados[lejos] = 1
  simplificarTramo(cerrado, 0, lejos, tol, marcados)
  simplificarTramo(cerrado, lejos, cerrado.length - 1, tol, marcados)
  return p.filter((_, i) => marcados[i])
}

/**
 * Contornos externos de la hoja j en coordenadas de la imagen de trabajo ([[x, y], ...] por
 * contorno) y su punto más interior (máximo de la transformada de distancia), donde va la etiqueta.
 */
export function contornoYCentro(instancias, ancho, alto, j, caja) {
  const { zona, w, h, x0, y0 } = recorte(instancias, ancho, j, caja)
  const tol = Math.max(1, Math.max(ancho, alto) / 500)
  const minimo = 0.001 * ancho * alto
  const contornos = lazos(zona, w, h)
    .filter((p) => area(p) > minimo)
    .map((p) => simplificar(p, tol).map(([x, y]) => [x - 1 + x0, y - 1 + y0]))

  const { dist } = distancia(zona, w, h)
  let mejor = 0
  for (let i = 1; i < dist.length; i++) if (dist[i] > dist[mejor]) mejor = i
  const centro = [(mejor % w) - 1 + x0, Math.floor(mejor / w) - 1 + y0]
  return { contornos, centro }
}
