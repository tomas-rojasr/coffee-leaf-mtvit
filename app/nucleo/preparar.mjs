// Copia junto a la página lo que no se versiona: el runtime de ONNX Runtime Web
// (node_modules -> vendor/) y el modelo exportado (outputs/movil -> modelo/).
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const aqui = dirname(fileURLToPath(import.meta.url));
const ort = join(aqui, "node_modules", "onnxruntime-web", "dist");
const salidas = join(aqui, "..", "..", "outputs", "movil");

const runtime = [
  "ort.wasm.min.mjs", // solo WebAssembly (CPU)
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
  "ort.webgpu.min.mjs", // WebGPU, con WebAssembly de respaldo
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
];
const modelo = [
  "pvtv2_384_s43.onnx", "pvtv2_384_s43.json", "pvtv2_384_s43_fp16.onnx", "pvtv2_384_s43_fp16.json",
  // SAM 2.1 para las fotos en la planta (scripts/exportar_sam_onnx.py)
  "sam2.1_hiera_small_codificador.onnx", "sam2.1_hiera_small_codificador.json",
  "sam2.1_hiera_small_decodificador.onnx", "sam2.1_hiera_small_decodificador.json",
];

function copiar(origen, destino, archivos, ayuda) {
  mkdirSync(destino, { recursive: true });
  for (const a of archivos) {
    const ruta = join(origen, a);
    if (!existsSync(ruta)) {
      console.error(`Falta ${ruta}\n${ayuda}`);
      process.exit(1);
    }
    copyFileSync(ruta, join(destino, a));
    console.log(`${a} -> ${destino}`);
  }
}

copiar(ort, join(aqui, "vendor"), runtime, "Correr primero: npm install");
copiar(salidas, join(aqui, "modelo"), modelo,
  "Correr primero: .venv-train/bin/python scripts/exportar_onnx.py, convertir_fp16.py y exportar_sam_onnx.py");
