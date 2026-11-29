"""
Comprueba que el modelo ONNX (scripts/exportar_onnx.py) da lo mismo que el PyTorch
congelado sobre las 750 imagenes de test. Solo lee Datasets/.

Dos niveles, con el mismo redimensionado (A.Resize, cv2 bilineal) para los dos modelos,
asi la diferencia medida es solo la del modelo exportado:

1. Salida del modelo a 384 px: diferencia maxima de probabilidades y logits, clase de la
   imagen, coincidencia de pixeles de la mascara y severidad de la imagen (como metricas.py).
2. Resultado completo de src/predecir.predecir (segunda pasada "promedio", sin SAM: el modo
   "fondo controlado" de la app): numero de hojas, enfermedad y severidad de cada hoja.

El redimensionado del navegador (canvas) es otro paso y se verifica aparte, en la app.

Escribe outputs/movil/verificacion_<nombre>.csv (una fila por imagen) y
verificacion_<nombre>.json (resumen).

Uso:
    .venv-train/bin/python scripts/verificar_onnx.py [--onnx outputs/movil/pvtv2_384_s43.onnx] [--limite N]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import albumentations as A
import numpy as np
import onnxruntime as ort
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from torch import nn

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from datos import CLASES, CLASES_LESION, cargar_registros, por_split  # noqa: E402
from predecir import CHECKPOINT, cargar_modelo, predecir  # noqa: E402


class ModeloOnnx(nn.Module):
    """Misma interfaz que el modelo de predecir.py, pero ejecuta el ONNX con ONNX Runtime."""

    def __init__(self, ruta: Path, img_size: int):
        super().__init__()
        self._param = nn.Parameter(torch.zeros(1), requires_grad=False)  # predecir lee el dispositivo de aqui
        self.sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        self.img_size = img_size
        self.transform = A.Compose([A.Resize(img_size, img_size), ToTensorV2()])  # sin normalizar: va en el grafo

    def forward(self, x):
        prob, logits = self.sesion.run(None, {"imagen": x.float().numpy()})
        # predecir aplica softmax a la clasificacion: se le entregan log-probabilidades
        return torch.from_numpy(np.log(np.clip(prob, 1e-30, None))), torch.from_numpy(logits)


def severidad(mascara: np.ndarray) -> float:
    lesion = (mascara >= CLASES_LESION[0]).sum()
    hoja = (mascara == 1).sum() + lesion
    return float(100 * lesion / hoja) if hoja else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=RAIZ / "outputs" / "movil" / "pvtv2_384_s43.onnx")
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--limite", type=int, default=None, help="solo las primeras N imagenes (prueba rapida)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    m_pt = cargar_modelo(args.checkpoint, torch.device("cpu"))
    s = m_pt.img_size
    m_ox = ModeloOnnx(args.onnx, s)
    redimensionar = A.Resize(s, s)
    cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
    test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")
    test = test[:args.limite] if args.limite else test

    filas, t_pt, t_ox = [], 0.0, 0.0
    for i, r in enumerate(test, 1):
        with Image.open(r["ruta"]) as im:
            imagen = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        chico = redimensionar(image=imagen)["image"]

        # 1. Salida del modelo
        t0 = time.perf_counter()
        clf_pt, seg_pt = m_pt(m_pt.transform(image=imagen)["image"].unsqueeze(0))
        t1 = time.perf_counter()
        prob_ox, seg_ox = m_ox.sesion.run(None, {"imagen": chico.transpose(2, 0, 1)[None].astype(np.float32)})
        t2 = time.perf_counter()
        t_pt, t_ox = t_pt + t1 - t0, t_ox + t2 - t1
        prob_pt, seg_pt = clf_pt.softmax(1).numpy(), seg_pt.numpy()
        masc_pt, masc_ox = seg_pt[0].argmax(0), seg_ox[0].argmax(0)

        # 2. Resultado completo por hoja (segunda pasada "promedio", sin SAM)
        r_pt, r_ox = predecir(m_pt, imagen, "promedio"), predecir(m_ox, imagen, "promedio")
        h_pt, h_ox = r_pt["hojas"], r_ox["hojas"]
        mismas_hojas = len(h_pt) == len(h_ox)
        d_sev_hoja = max((abs(a["severidad"] - b["severidad"]) for a, b in zip(h_pt, h_ox)), default=0.0)

        filas.append({
            "archivo": r["archivo"],
            "clase_real": CLASES[r["clase"]],
            "clase_pt": CLASES[int(prob_pt.argmax())],
            "clase_onnx": CLASES[int(prob_ox.argmax())],
            "dif_prob_max": float(np.abs(prob_pt - prob_ox).max()),
            "dif_logit_seg_max": float(np.abs(seg_pt - seg_ox).max()),
            "pixeles_distintos": int((masc_pt != masc_ox).sum()),
            "sev_pt": severidad(masc_pt),
            "sev_onnx": severidad(masc_ox),
            "hojas_pt": len(h_pt),
            "hojas_onnx": len(h_ox),
            "clases_hojas_iguales": mismas_hojas and all(a["clase"] == b["clase"] for a, b in zip(h_pt, h_ox)),
            "dif_sev_hoja_max": d_sev_hoja,
            "pixeles_distintos_predecir": int((r_pt["mascara"] != r_ox["mascara"]).sum()) if mismas_hojas else -1,
        })
        if i % 50 == 0 or i == len(test):
            print(f"{i}/{len(test)}", flush=True)

    nombre = args.onnx.stem
    salida = args.onnx.parent
    with (salida / f"verificacion_{nombre}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    n = len(filas)
    pix_total = n * s * s
    resumen = {
        "onnx": str(args.onnx.relative_to(RAIZ)) if args.onnx.is_relative_to(RAIZ) else str(args.onnx),
        "imagenes": n,
        "modelo_384": {
            "clase_igual": sum(f["clase_pt"] == f["clase_onnx"] for f in filas),
            "accuracy_pt": sum(f["clase_pt"] == f["clase_real"] for f in filas) / n,
            "accuracy_onnx": sum(f["clase_onnx"] == f["clase_real"] for f in filas) / n,
            "dif_prob_max": max(f["dif_prob_max"] for f in filas),
            "dif_logit_seg_max": max(f["dif_logit_seg_max"] for f in filas),
            "pixeles_distintos": sum(f["pixeles_distintos"] for f in filas),
            "fraccion_pixeles_distintos": sum(f["pixeles_distintos"] for f in filas) / pix_total,
            "imagenes_con_pixeles_distintos": sum(f["pixeles_distintos"] > 0 for f in filas),
            "dif_severidad_max": max(abs(f["sev_pt"] - f["sev_onnx"]) for f in filas),
            "segundos_por_imagen_pt_cpu": t_pt / n,
            "segundos_por_imagen_onnx_cpu": t_ox / n,
        },
        "predecir_promedio": {
            "mismo_numero_de_hojas": sum(f["hojas_pt"] == f["hojas_onnx"] for f in filas),
            "misma_clase_en_todas_las_hojas": sum(f["clases_hojas_iguales"] for f in filas),
            "dif_severidad_hoja_max": max(f["dif_sev_hoja_max"] for f in filas),
            "dif_severidad_hoja_media": float(np.mean([f["dif_sev_hoja_max"] for f in filas])),
        },
    }
    (salida / f"verificacion_{nombre}.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
