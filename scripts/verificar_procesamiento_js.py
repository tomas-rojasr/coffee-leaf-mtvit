"""
Compara el pre y posproceso en JavaScript de la app móvil (app/nucleo/procesamiento.mjs,
ejecutado con Node) con el de Python sobre imágenes de test. Solo lee Datasets/.

- Redimensionado a 384: redimensionarCv2 (JS) frente a A.Resize (cv2 INTER_LINEAR).
- Máscara: mascaraDeLogits (JS) frente a F.interpolate(bilinear) + argmax, con los mismos
  logits del ONNX, al tamaño de trabajo de predecir (lado mayor <= 1024).
- Severidad de la imagen (JS) frente a la de la máscara de Python.
- Extremo a extremo: logits del ONNX con la entrada de JS frente a la entrada de Python.

Uso:
    .venv-train/bin/python scripts/verificar_procesamiento_js.py [--n 40]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import albumentations as A
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from datos import CLASES_LESION, cargar_registros, por_split  # noqa: E402
from predecir import CHECKPOINT, LADO_TRABAJO  # noqa: E402

PROC = RAIZ / "app" / "nucleo" / "procesamiento.mjs"
NODE = r"""
import { readFileSync, writeFileSync } from "node:fs";
const P = await import(process.argv[1]);
const dir = process.argv[2];
const casos = JSON.parse(readFileSync(`${dir}/casos.json`, "utf8"));
for (const c of casos) {
  const rgba = new Uint8Array(readFileSync(`${dir}/${c.id}.rgba`));
  const entrada = P.redimensionarCv2(rgba, c.ancho, c.alto, P.S);
  writeFileSync(`${dir}/${c.id}.entrada`, Buffer.from(entrada.buffer));
  const b = readFileSync(`${dir}/${c.id}.logits`);
  const logits = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const [aw, ah] = P.tamanoTrabajo(c.ancho, c.alto);
  const mascara = P.mascaraDeLogits(logits, 6, P.S, aw, ah);
  writeFileSync(`${dir}/${c.id}.mascara`, Buffer.from(mascara.buffer));
  c.trabajo = [aw, ah];
  c.js = P.severidad(mascara);
}
writeFileSync(`${dir}/resultado.json`, JSON.stringify(casos));
"""


def severidad(m):
    lesion = (m >= CLASES_LESION[0]).sum()
    total = (m >= 1).sum()
    return 100 * lesion / total if total else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=RAIZ / "outputs" / "movil" / "pvtv2_384_s43.onnx")
    ap.add_argument("--n", type=int, default=40, help="imágenes de test, repartidas por todo el split")
    args = ap.parse_args()

    cfg = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["config"]
    s = cfg["img_size"]
    test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")
    test = [test[i] for i in np.linspace(0, len(test) - 1, args.n).round().astype(int)]
    sesion = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    redim = A.Resize(s, s)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        casos, py = [], {}
        for i, r in enumerate(test):
            with Image.open(r["ruta"]) as im:
                imagen = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            alto, ancho = imagen.shape[:2]
            entrada = redim(image=imagen)["image"].transpose(2, 0, 1)[None].astype(np.float32)
            _, logits = sesion.run(None, {"imagen": entrada})
            esc = min(1.0, LADO_TRABAJO / max(alto, ancho))
            tam = (round(alto * esc), round(ancho * esc))
            mascara = F.interpolate(torch.from_numpy(logits), size=tam, mode="bilinear", align_corners=False)[0].argmax(0).numpy()
            np.dstack([imagen, np.full((alto, ancho), 255, np.uint8)]).tofile(d / f"{i}.rgba")
            logits.astype(np.float32).tofile(d / f"{i}.logits")
            casos.append({"id": i, "archivo": r["archivo"], "ancho": ancho, "alto": alto})
            py[i] = (entrada, logits, mascara)
        (d / "casos.json").write_text(json.dumps(casos))
        subprocess.run(["node", "--input-type=module", "-e", NODE, PROC.as_uri(), str(d)], check=True)
        res = json.loads((d / "resultado.json").read_text())

        filas = []
        for c in res:
            entrada, logits, mascara = py[c["id"]]
            ent_js = np.fromfile(d / f"{c['id']}.entrada", np.float32).reshape(entrada.shape)
            m_js = np.fromfile(d / f"{c['id']}.mascara", np.uint8).reshape(mascara.shape)
            _, logits_js = sesion.run(None, {"imagen": ent_js})
            m_e2e = F.interpolate(torch.from_numpy(logits_js), size=mascara.shape, mode="bilinear",
                                  align_corners=False)[0].argmax(0).numpy()
            filas.append({
                "tamano": f"{c['ancho']}x{c['alto']}",
                "entrada_dif_max": float(np.abs(ent_js - entrada).max()),
                "entrada_valores_distintos": float((ent_js != entrada).mean()),
                "mascara_pix_distintos": float((m_js != mascara).mean()),
                "sev_dif": abs(c["js"]["severidad"] - severidad(mascara)),
                "e2e_pix_distintos": float((m_e2e != mascara).mean()),
                "e2e_sev_dif": abs(severidad(m_e2e) - severidad(mascara)),
            })

    resumen = {
        "imagenes": len(filas),
        "tamanos": sorted({f["tamano"] for f in filas}),
        "redimensionado_dif_max_niveles": max(f["entrada_dif_max"] for f in filas),
        "redimensionado_fraccion_valores_distintos_media": float(np.mean([f["entrada_valores_distintos"] for f in filas])),
        "mascara_fraccion_pixeles_distintos_max": max(f["mascara_pix_distintos"] for f in filas),
        "severidad_dif_max": max(f["sev_dif"] for f in filas),
        "extremo_a_extremo_fraccion_pixeles_distintos_max": max(f["e2e_pix_distintos"] for f in filas),
        "extremo_a_extremo_severidad_dif_max": max(f["e2e_sev_dif"] for f in filas),
        "extremo_a_extremo_severidad_dif_media": float(np.mean([f["e2e_sev_dif"] for f in filas])),
    }
    salida = args.onnx.parent / "verificacion_procesamiento_js.json"
    salida.write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
