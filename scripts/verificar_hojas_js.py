"""
Compara la inferencia por hoja en JavaScript de la app móvil (app/nucleo/hojas.mjs,
ejecutada con Node y onnxruntime-node) con src/predecir.predecir (segunda pasada "promedio",
sin SAM: el modo "fondo controlado" de la app). Solo lee Datasets/.

Los dos lados usan el mismo ONNX en CPU (el ONNX ya se comparó con PyTorch en
scripts/verificar_onnx.py): la diferencia medida es solo la del código portado
(redimensionado, softmax, separación de hojas, segunda pasada y severidad).

Conjuntos (del split de test):
- test: imágenes reales repartidas por clase (casi siempre una hoja);
- sintético: composiciones de dos hojas a 1-60 px (src/evaluar_hojas.componer, semilla 0),
  el caso que más exige la separación de hojas.

Escribe outputs/movil/verificacion_hojas_js.{csv,json}.

Uso (requiere `npm install` en app/nucleo, que trae onnxruntime-node):
    .venv-train/bin/python scripts/verificar_hojas_js.py [--n-test 150] [--n-sinteticas 100]
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from datos import CLASES, cargar_registros, por_split  # noqa: E402
from evaluar_hojas import FRACCION_MAX_BASE, cargar, componer, hoja_principal  # noqa: E402
from predecir import CHECKPOINT, predecir  # noqa: E402
from verificar_onnx import ModeloOnnx  # noqa: E402

MOVIL = RAIZ / "app" / "nucleo"
NODE = r"""
const ort = await import("onnxruntime-node");
const H = await import(process.argv[1]);
const fs = await import("node:fs");
const [, , onnx, dir] = process.argv;
const sesion = await ort.InferenceSession.create(onnx, { executionProviders: ["cpu"] });
const inferir = async (x) => {
  const o = await sesion.run({ imagen: new ort.Tensor("float32", x, [1, 3, 384, 384]) });
  return { prob: o.prob_clase.data, logits: o.logits_seg.data };
};
const casos = JSON.parse(fs.readFileSync(`${dir}/casos.json`, "utf8"));
for (const c of casos) {
  const rgba = new Uint8Array(fs.readFileSync(`${dir}/${c.id}.rgba`));
  const t0 = Date.now();
  const r = await H.predecirHojas(inferir, { rgba, ancho: c.ancho, alto: c.alto }, c.ancho, c.alto);
  c.ms = Date.now() - t0;
  c.tiempos = r.tiempos;
  c.trabajo = [r.ancho, r.alto];
  c.claseImagen = r.claseImagen;
  c.hojas = r.hojas;
  fs.writeFileSync(`${dir}/${c.id}.mascara`, Buffer.from(r.mascara.buffer));
  fs.writeFileSync(`${dir}/${c.id}.inst`, Buffer.from(Uint8Array.from(r.instancias).buffer));
  if (c.id % 25 === 0) console.log(`node ${c.id + 1}/${casos.length}`);
}
fs.writeFileSync(`${dir}/resultado.json`, JSON.stringify(casos));
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=RAIZ / "outputs" / "movil" / "pvtv2_384_s43.onnx")
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--n-sinteticas", type=int, default=100)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    cfg = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["config"]
    modelo = ModeloOnnx(args.onnx, cfg["img_size"])
    test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")

    imagenes = []  # (conjunto, nombre, imagen RGB uint8)
    por_clase = max(1, args.n_test // len(CLASES))
    for c in range(len(CLASES)):
        de_clase = sorted((r for r in test if r["clase"] == c), key=lambda r: r["archivo"])
        for i in np.linspace(0, len(de_clase) - 1, por_clase).round().astype(int):
            with Image.open(de_clase[i]["ruta"]) as im:
                imagenes.append(("test", de_clase[i]["archivo"], np.asarray(ImageOps.exif_transpose(im).convert("RGB"))))

    if args.n_sinteticas:
        # Mismo generador y semilla que src/evaluar_hojas.py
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
            ref[i] = predecir(modelo, img, "promedio")
            if i % 25 == 0:
                print(f"python {i + 1}/{len(imagenes)}", flush=True)
        (d / "casos.json").write_text(json.dumps(casos))
        subprocess.run(["node", "--input-type=module", "-e", NODE, (MOVIL / "hojas.mjs").as_uri(), str(args.onnx), str(d)],
                       check=True, cwd=MOVIL)
        res = {c["id"]: c for c in json.loads((d / "resultado.json").read_text())}

        filas = []
        for i, (conjunto, nombre, img) in enumerate(imagenes):
            r, j = ref[i], res[i]
            alto, ancho = r["mascara"].shape
            m_js = np.fromfile(d / f"{i}.mascara", np.uint8).reshape(alto, ancho)
            inst_js = np.fromfile(d / f"{i}.inst", np.uint8).reshape(alto, ancho)
            h_py, h_js = r["hojas"], j["hojas"]
            mismas = len(h_py) == len(h_js)
            pares = list(zip(h_py, h_js)) if mismas else []
            filas.append({
                "conjunto": conjunto,
                "archivo": nombre,
                "hojas_py": len(h_py),
                "hojas_js": len(h_js),
                "clase_imagen_igual": CLASES.index(r["clase_imagen"]) == j["claseImagen"],
                "clases_hojas_iguales": mismas and all(a["clase"] == b["clase"] for a, b in pares),
                "cajas_iguales": mismas and all(list(a["caja"]) == b["caja"] for a, b in pares),
                "dif_sev_max": max((abs(a["severidad"] - b["severidad"]) for a, b in pares), default=0.0),
                "dif_area_pct_max": max((abs(a["area_pct"] - b["areaPct"]) for a, b in pares), default=0.0),
                "pix_mascara_distintos": int((m_js != r["mascara"]).sum()),
                "pix_instancias_distintos": int((inst_js != r["instancias"]).sum()),
                "pixeles": alto * ancho,
                "ms_js": j["ms"],
            })

    salida = args.onnx.parent / "verificacion_hojas_js"
    with salida.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    def resumir(fs):
        n = len(fs)
        return {
            "imagenes": n,
            "hojas_py": sum(f["hojas_py"] for f in fs),
            "mismo_numero_de_hojas": sum(f["hojas_py"] == f["hojas_js"] for f in fs),
            "misma_clase_imagen": sum(f["clase_imagen_igual"] for f in fs),
            "misma_clase_en_todas_las_hojas": sum(f["clases_hojas_iguales"] for f in fs),
            "mismas_cajas": sum(f["cajas_iguales"] for f in fs),
            "dif_severidad_hoja_max": max(f["dif_sev_max"] for f in fs),
            "dif_severidad_hoja_media": float(np.mean([f["dif_sev_max"] for f in fs])),
            "dif_area_pct_max": max(f["dif_area_pct_max"] for f in fs),
            "fraccion_pix_mascara_distintos": sum(f["pix_mascara_distintos"] for f in fs) / sum(f["pixeles"] for f in fs),
            "imagenes_con_pix_mascara_distintos": sum(f["pix_mascara_distintos"] > 0 for f in fs),
            "fraccion_pix_instancias_distintos": sum(f["pix_instancias_distintos"] for f in fs) / sum(f["pixeles"] for f in fs),
            "ms_js_mediana_node_cpu": float(np.median([f["ms_js"] for f in fs])),
        }

    conjuntos = sorted({f["conjunto"] for f in filas})
    resumen = {"onnx": args.onnx.name, "modo": "promedio, sin SAM",
               **{c: resumir([f for f in filas if f["conjunto"] == c]) for c in conjuntos},
               "todo": resumir(filas)}
    salida.with_suffix(".json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
