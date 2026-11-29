import { createHash } from 'node:crypto'
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Lista de archivos que la app necesita para abrir y analizar sin internet (todo dist/ menos los
// modelos, que la app guarda en su propia caché, la verificación y el sw.js). Se escribe en
// dist/precache.json y su huella pasa a ser la versión del service worker: así el service worker
// guarda la app completa y de una vez al instalarse, y cada compilación con cambios lo actualiza.
// Motivo (2026-11-18): con el guardado "sobre la marcha", la app a veces abría en blanco en modo
// avión (el código de la primera apertura o el de una versión nueva no quedaba guardado).
function precacheApp() {
  let dist
  return {
    name: 'precache-app',
    apply: 'build',
    configResolved(c) {
      dist = c.build.outDir.startsWith('/') ? c.build.outDir : join(c.root, c.build.outDir)
    },
    closeBundle() {
      const fuera = (r) =>
        r === 'sw.js' ||
        r === 'precache.json' ||
        r.startsWith('modelo/') ||
        r.startsWith('verificacion/') ||
        // Vite emite una copia del runtime de ONNX en assets/ que no se usa (se carga de ort/)
        (r.startsWith('assets/') && r.endsWith('.wasm'))
      const archivos = []
      const recorrer = (dir) => {
        for (const e of readdirSync(dir, { withFileTypes: true })) {
          const ruta = join(dir, e.name)
          if (e.isDirectory()) recorrer(ruta)
          else {
            const r = relative(dist, ruta).split(sep).join('/')
            if (!fuera(r)) archivos.push(r)
          }
        }
      }
      recorrer(dist)
      archivos.sort()
      const huella = createHash('sha256')
      for (const r of archivos) huella.update(r).update(readFileSync(join(dist, r)))
      const version = huella.digest('hex').slice(0, 12)
      // index.html se guarda con la clave de la raíz (así la pide la app al abrir)
      const lista = archivos.map((r) => (r === 'index.html' ? './' : r)).concat('precache.json')
      writeFileSync(join(dist, 'precache.json'), JSON.stringify({ version, archivos: lista }, null, 1))
      const sw = join(dist, 'sw.js')
      const texto = readFileSync(sw, 'utf8')
      if (!texto.includes('__VERSION_PRECACHE__')) throw new Error('sw.js sin __VERSION_PRECACHE__')
      writeFileSync(sw, texto.replaceAll('__VERSION_PRECACHE__', version))
      console.log(`precache: ${lista.length} archivos, versión ${version}`)
    },
  }
}

// Módulos del análisis dentro del navegador (pre y posproceso, hojas, SAM): son los de
// app/nucleo, verificados contra Python con scripts/verificar_*_js.py. Se importan de ahí,
// sin copiarlos, para que la app corra exactamente el código verificado.
const nucleo = fileURLToPath(new URL('../nucleo', import.meta.url))

// COOP/COEP: el navegador queda aislado entre orígenes y ONNX Runtime Web puede usar varios hilos
const aislamiento = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

// En desarrollo, /api va al backend FastAPI (uvicorn en el puerto 8000)
export default defineConfig({
  plugins: [react(), precacheApp()],
  resolve: { alias: { '@nucleo': nucleo } },
  // ONNX Runtime Web carga su .mjs y su .wasm desde public/ort (env.wasm.wasmPaths): no se preempaqueta
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  worker: { format: 'es' },
  server: {
    host: true,
    headers: aislamiento,
    fs: { allow: ['.', nucleo] },
    proxy: { '/api': 'http://localhost:8000' },
  },
  preview: { headers: aislamiento },
})
