// Valores que en el motor "servidor" entrega app/backend/main.py (/api/estado). El motor local
// los necesita sin servidor: si cambian allá, cambiarlos aquí también.
import { CLASES, CLASES_MASCARA } from '@nucleo/procesamiento.mjs'

export { CLASES }

// Niveles de severidad (% de lesión en la hoja), validados por el usuario (2026-11-03): agrupan los
// rangos de Esgario et al., 2020 (main.NIVELES)
export const NIVELES = [
  { hasta: 5, nivel: 'leve' },
  { hasta: 15, nivel: 'moderada' },
  { hasta: null, nivel: 'alta' },
]

export function nivel(clase, severidad) {
  if (clase === 'Healthy') return 'sana'
  return NIVELES.find((n) => n.hasta === null || severidad < n.hasta).nivel
}

// Métricas en test del modelo que usa la app: solo la semilla 43 (main.METRICAS)
export const METRICAS = {
  modelo: 'PVTv2-B2 (384 px, semilla 43)',
  accuracy: 0.9733,
  f1: 0.9733,
  miou_lesiones: 0.7508,
  mae_severidad_pp: 0.47,
  score: 0.8621,
  imagenes_test: 750,
}

// Colores por índice de la máscara (src/predecir.py, COLORES)
export const COLORES_INDICE = { 1: [60, 220, 60], 2: [255, 140, 0], 3: [255, 230, 0], 4: [170, 70, 255], 5: [230, 30, 30] }
// Por nombre de clase, como /api/estado
export const COLORES = Object.fromEntries(Object.entries(COLORES_INDICE).map(([i, c]) => [CLASES_MASCARA[i], c]))
