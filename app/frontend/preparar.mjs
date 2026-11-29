// Copia a public/ lo que la app necesita para analizar dentro del navegador y no se versiona:
// - ort/: el runtime de ONNX Runtime Web (solo WebAssembly: la app usa la CPU en todos los equipos);
// - modelo/: PVTv2-B2 y SAM 2.1 en ONNX (outputs/movil, scripts/exportar_onnx.py y exportar_sam_onnx.py).
// (La copia de verificacion/ para "Verificar SAM" se quitó con el modo técnico: ver app/respaldo_modo_tecnico/.)
// Uso: npm run preparar (después de npm install).
import { copyFileSync, existsSync, mkdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const aqui = dirname(fileURLToPath(import.meta.url))
const publico = join(aqui, 'public')
const ort = join(aqui, 'node_modules', 'onnxruntime-web', 'dist')
const salidas = join(aqui, '..', '..', 'outputs', 'movil')

function copiar(origen, destino, archivos, ayuda) {
  const faltan = archivos.filter((a) => !existsSync(join(origen, a)))
  if (faltan.length) {
    console.error(`Falta ${faltan.map((a) => join(origen, a)).join(', ')}\n${ayuda}`)
    process.exit(1)
  }
  mkdirSync(destino, { recursive: true })
  for (const a of archivos) {
    copyFileSync(join(origen, a), join(destino, a))
    console.log(`${a} -> ${destino}`)
  }
}

copiar(ort, join(publico, 'ort'), ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'], 'Correr primero: npm install')
copiar(
  salidas,
  join(publico, 'modelo'),
  [
    'pvtv2_384_s43.onnx',
    'pvtv2_384_s43.json',
    'sam2.1_hiera_small_codificador.onnx',
    'sam2.1_hiera_small_decodificador.onnx',
  ],
  'Correr primero: .venv-train/bin/python scripts/exportar_onnx.py y scripts/exportar_sam_onnx.py',
)
