"""
Compara el modo "en la planta" de la app móvil (SAM 2.1 en JavaScript: app/nucleo/sam.mjs y
hojasSam en hojas.mjs, ejecutados con Node y onnxruntime-node) con el método del sistema en Python:
src/predecir.predecir(modelo, imagen, "promedio", sam=cargar_sam()) — SAM + promedio + rescate.
Solo lee las fotos y Datasets/.

- PVTv2: los dos lados usan el mismo ONNX en CPU (ya comparado con PyTorch en verificar_onnx.py).
- SAM: Python usa PyTorch (sam2==1.1.0, la referencia); JavaScript, los ONNX de
  scripts/exportar_sam_onnx.py (ya comparados en verificar_sam_onnx.py) y el generador automático
  portado (imagen de trabajo, ampliación a 1024, rejilla, filtros, cajas y NMS).

Se compara por etapas: las candidatas de SAM (cuántas, y cada una con su pareja de mayor IoU) y
el resultado final (número de hojas, clase, caja y severidad por hoja, píxeles distintos).

Conjuntos: fotos de campo (Fotos_hojas_finca/, Fotos_finca_zuluaga/, fotos_hojas_web/),
composiciones sintéticas de dos hojas y fotos de test (como verificar_hojas_js.py).

Escribe outputs/movil/verificacion_sam_js.{csv,json}.

Uso (requiere `npm install` en app/nucleo y scripts/exportar_sam_onnx.py):
    .venv-train/bin/python scripts/verificar_sam_js.py [--campo 12] [--n-sinteticas 4] [--n-test 2] [--lote 8]
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from datos import CLASES, cargar_registros, por_split  # noqa: E402
from evaluar_hojas import FRACCION_MAX_BASE, cargar, componer, hoja_principal  # noqa: E402
from predecir import CHECKPOINT, EXTENSIONES, SAM_MODELO, cargar_sam, predecir  # noqa: E402
from verificar_onnx import ModeloOnnx  # noqa: E402

MOVIL = RAIZ / "app" / "nucleo"
CARPETAS_CAMPO = ["Fotos_hojas_finca", "Fotos_finca_zuluaga", "fotos_hojas_web"]
NODE = r"""
const ort = await import("onnxruntime-node");
const H = await import(process.argv[1]);
const S = await import(process.argv[2]);
const fs = await import("node:fs");
const [, , , pvtv2, codificador, decodificador, dir, lote] = process.argv;
const opciones = { executionProviders: ["cpu"], graphOptimizationLevel: "all" };
const sesion = await ort.InferenceSession.create(pvtv2, opciones);
const cod = await ort.InferenceSession.create(codificador, opciones);
const dec = await ort.InferenceSession.create(decodificador, opciones);
const inferir = async (x) => {
  const o = await sesion.run({ imagen: new ort.Tensor("float32", x, [1, 3, 384, 384]) });
  return { prob: o.prob_clase.data, logits: o.logits_seg.data };
};
let candidatas;
const sam = async ({ rgb, ancho, alto }) => {
  const r = await S.generarMascaras(
    async (x) => cod.run({ imagen: new ort.Tensor("float32", x, [1, 3, 1024, 1024]) }),
    async (feats, puntos, b) => {
      const o = await dec.run({ ...feats, puntos: new ort.Tensor("float32", puntos, [b, 1, 2]) });
      return { low: o.low_res_masks.data, iou: o.iou_predictions.data };
    },
    rgb, ancho, alto, { lote: Number(lote) });
  candidatas = r.candidatas;
  return r;
};
const casos = JSON.parse(fs.readFileSync(`${dir}/casos.json`, "utf8"));
for (const c of casos) {
  const rgba = new Uint8Array(fs.readFileSync(`${dir}/${c.id}.rgba`));
  const t0 = Date.now();
  const r = await H.predecirHojas(inferir, { rgba, ancho: c.ancho, alto: c.alto }, c.ancho, c.alto, { sam });
  c.ms = Date.now() - t0;
  c.tiempos = r.tiempos;
  c.sam = r.sam;
  c.trabajo = [r.ancho, r.alto];
  c.claseImagen = r.claseImagen;
  c.hojas = r.hojas;
  c.candidatas = candidatas.map((k) => ({ caja: k.caja, area: k.area, iou: k.iou, estabilidad: k.estabilidad }));
  const bits = Buffer.concat(candidatas.map((k) => Buffer.from(k.bits.buffer, k.bits.byteOffset, k.bits.length)));
  fs.writeFileSync(`${dir}/${c.id}.cand`, bits);
  fs.writeFileSync(`${dir}/${c.id}.mascara`, Buffer.from(r.mascara.buffer));
  fs.writeFileSync(`${dir}/${c.id}.inst`, Buffer.from(Uint8Array.from(r.instancias).buffer));
  console.log(`node ${c.id + 1}/${casos.length}: ${c.ms} ms, ${r.hojas.length} hojas, ${candidatas.length} candidatas`);
}
fs.writeFileSync(`${dir}/resultado.json`, JSON.stringify(casos));
"""


class Capturar:
    """Envuelve el generador de SAM para guardar las candidatas que entrega a hojas_sam."""

    def __init__(self, generador):
        self.generador = generador
        self.ultimas = None
        self.segundos = 0.0

    def generate(self, imagen):
        t0 = time.perf_counter()
        self.ultimas = self.generador.generate(imagen)
        self.segundos = time.perf_counter() - t0
        return self.ultimas


def candidatas_js(caso, ruta_bits, ancho, alto):
    datos = np.fromfile(ruta_bits, np.uint8)
    mascaras, o = [], 0
    for c in caso["candidatas"]:
        x0, y0, x1, y1 = c["caja"]
        m = np.zeros((alto, ancho), bool)
        if c["area"]:
            w, h = x1 - x0 + 1, y1 - y0 + 1
            m[y0:y1 + 1, x0:x1 + 1] = datos[o:o + w * h].reshape(h, w).astype(bool)
            o += w * h
        mascaras.append(m)
    return mascaras


def parejas(a, b):
    """IoU de cada máscara de `a` con su pareja de mayor IoU en `b`, y píxeles distintos con ella."""
    if not a or not b:
        return np.zeros(len(a)), np.zeros(len(a), int)
    A = np.stack([m.ravel() for m in a]).astype(np.float32)
    B = np.stack([m.ravel() for m in b]).astype(np.float32)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None] - inter
    iou = inter / np.maximum(union, 1)
    j = iou.argmax(1)
    return iou.max(1), (union - inter)[np.arange(len(a)), j].astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=RAIZ / "outputs" / "movil" / "pvtv2_384_s43.onnx")
    ap.add_argument("--sam", default=SAM_MODELO)
    ap.add_argument("--campo", type=int, default=12, help="fotos de campo, repartidas entre las carpetas")
    ap.add_argument("--n-sinteticas", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    cfg = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["config"]
    modelo = ModeloOnnx(args.onnx, cfg["img_size"])
    sam = Capturar(cargar_sam(args.sam, "cpu"))
    nombre_sam = args.sam.split("/")[-1].replace("-", "_")
    dir_onnx = RAIZ / "outputs" / "movil"

    imagenes = []  # (conjunto, nombre, imagen RGB uint8)
    por_carpeta = max(1, args.campo // len(CARPETAS_CAMPO))
    for carpeta in CARPETAS_CAMPO:
        fotos = sorted(p for p in (RAIZ / carpeta).iterdir() if p.suffix.lower() in EXTENSIONES)
        for i in np.linspace(0, len(fotos) - 1, min(por_carpeta, len(fotos))).round().astype(int):
            with Image.open(fotos[i]) as im:
                imagenes.append(("campo", f"{carpeta}/{fotos[i].name}", np.asarray(ImageOps.exif_transpose(im).convert("RGB"))))
    if args.n_sinteticas or args.n_test:
        test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")
        por_clase = sorted(test, key=lambda r: r["archivo"])
        for i in np.linspace(0, len(por_clase) - 1, args.n_test).round().astype(int) if args.n_test else []:
            with Image.open(por_clase[i]["ruta"]) as im:
                imagenes.append(("test", por_clase[i]["archivo"], np.asarray(ImageOps.exif_transpose(im).convert("RGB"))))
        datos = {r["archivo"]: cargar(r) for r in test}
        rng = random.Random(args.semilla)
        bases = [r for r in test if (z := hoja_principal(datos[r["archivo"]][1])) is not None
                 and z.mean() <= FRACCION_MAX_BASE]
        n = intentos = 0
        while n < args.n_sinteticas and intentos < 5 * args.n_sinteticas:
            intentos += 1
            a, b = rng.choice(bases), rng.choice(test)
            if a is b:
                continue
            comp = componer(datos[a["archivo"]], datos[b["archivo"]], rng)
            if comp:
                img, _, _, banda = comp
                imagenes.append((f"sintetico {banda}", f"{a['archivo']}+{b['archivo']}", img))
                n += 1

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        casos, ref = [], {}
        for i, (conjunto, nombre, img) in enumerate(imagenes):
            alto, ancho = img.shape[:2]
            np.dstack([img, np.full((alto, ancho), 255, np.uint8)]).tofile(d / f"{i}.rgba")
            casos.append({"id": i, "ancho": ancho, "alto": alto})
            t0 = time.perf_counter()
            r = predecir(modelo, img, "promedio", sam)
            ref[i] = (r, [m["segmentation"] for m in sam.ultimas], time.perf_counter() - t0, sam.segundos)
            print(f"python {i + 1}/{len(imagenes)} ({nombre}): {len(r['hojas'])} hojas, "
                  f"{len(sam.ultimas)} candidatas, {ref[i][2]:.0f} s", flush=True)
        (d / "casos.json").write_text(json.dumps(casos))
        subprocess.run(["node", "--input-type=module", "-e", NODE, (MOVIL / "hojas.mjs").as_uri(),
                        (MOVIL / "sam.mjs").as_uri(), str(args.onnx), str(dir_onnx / f"{nombre_sam}_codificador.onnx"),
                        str(dir_onnx / f"{nombre_sam}_decodificador.onnx"), str(d), str(args.lote)],
                       check=True, cwd=MOVIL)
        res = {c["id"]: c for c in json.loads((d / "resultado.json").read_text())}

        filas = []
        for i, (conjunto, nombre, img) in enumerate(imagenes):
            (r, cand_py, s_py, s_sam_py), j = ref[i], res[i]
            alto, ancho = r["mascara"].shape
            cand_js = candidatas_js(j, d / f"{i}.cand", ancho, alto)
            iou_py, dif_py = parejas(cand_py, cand_js)
            iou_js, _ = parejas(cand_js, cand_py)
            m_js = np.fromfile(d / f"{i}.mascara", np.uint8).reshape(alto, ancho)
            inst_js = np.fromfile(d / f"{i}.inst", np.uint8).reshape(alto, ancho)
            h_py, h_js = r["hojas"], j["hojas"]
            mismas = len(h_py) == len(h_js)
            pares = list(zip(h_py, h_js)) if mismas else []
            filas.append({
                "conjunto": conjunto,
                "archivo": nombre,
                "trabajo": f"{ancho}x{alto}",
                "candidatas_py": len(cand_py),
                "candidatas_js": len(cand_js),
                "candidatas_py_con_pareja_0.99": int((iou_py >= 0.99).sum()),
                "candidatas_js_con_pareja_0.99": int((iou_js >= 0.99).sum()),
                "iou_pareja_min": round(float(min(iou_py.min(initial=1), iou_js.min(initial=1))), 5),
                "pix_candidatas_distintos": int(dif_py.sum()),
                "hojas_py": len(h_py),
                "hojas_js": len(h_js),
                "clase_imagen_igual": CLASES.index(r["clase_imagen"]) == j["claseImagen"],
                "clases_hojas_iguales": mismas and all(a["clase"] == b["clase"] for a, b in pares),
                "cajas_iguales": mismas and all(list(a["caja"]) == b["caja"] for a, b in pares),
                "dif_sev_max": max((abs(a["severidad"] - b["severidad"]) for a, b in pares), default=0.0),
                "pix_mascara_distintos": int((m_js != r["mascara"]).sum()),
                "pix_instancias_distintos": int((inst_js != r["instancias"]).sum()),
                "pixeles": alto * ancho,
                "s_python_total": round(s_py, 1),
                "s_python_sam": round(s_sam_py, 1),
                "s_js_total_node": round(j["ms"] / 1000, 1),
                "s_js_sam_node": round(j["tiempos"]["samMs"] / 1000, 1),
                "js_sam": j["sam"],
            })
            print(json.dumps({k: v for k, v in filas[-1].items() if k != "js_sam"}, ensure_ascii=False), flush=True)

    salida = RAIZ / "outputs" / "movil" / "verificacion_sam_js"
    with salida.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in filas[0] if k != "js_sam"], extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)

    def resumir(fs):
        return {
            "imagenes": len(fs),
            "hojas_py": sum(f["hojas_py"] for f in fs),
            "mismo_numero_de_hojas": sum(f["hojas_py"] == f["hojas_js"] for f in fs),
            "misma_clase_en_todas_las_hojas": sum(f["clases_hojas_iguales"] for f in fs),
            "mismas_cajas": sum(f["cajas_iguales"] for f in fs),
            "dif_severidad_hoja_max": max(f["dif_sev_max"] for f in fs),
            "candidatas_py": sum(f["candidatas_py"] for f in fs),
            "candidatas_js": sum(f["candidatas_js"] for f in fs),
            "candidatas_py_con_pareja_0.99": sum(f["candidatas_py_con_pareja_0.99"] for f in fs),
            "iou_pareja_min": min(f["iou_pareja_min"] for f in fs),
            "fraccion_pix_mascara_distintos": sum(f["pix_mascara_distintos"] for f in fs) / sum(f["pixeles"] for f in fs),
            "imagenes_con_pix_mascara_distintos": sum(f["pix_mascara_distintos"] > 0 for f in fs),
            "s_js_sam_node_mediana": float(np.median([f["s_js_sam_node"] for f in fs])),
            "s_python_sam_mediana": float(np.median([f["s_python_sam"] for f in fs])),
        }

    conjuntos = sorted({f["conjunto"] for f in filas})
    resumen = {"pvtv2_onnx": args.onnx.name, "sam": args.sam, "modo": "SAM + promedio + rescate", "lote": args.lote,
               **{c: resumir([f for f in filas if f["conjunto"] == c]) for c in conjuntos}, "todo": resumir(filas),
               "filas": filas}
    salida.with_suffix(".json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k != "filas"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
