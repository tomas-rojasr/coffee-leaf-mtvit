"""
Fase 4: evalua en el split de TEST los modelos finales del random search
(outputs/busqueda/<backbone>_<img_size>/final/*/mejor.pt). El test solo se usa
aqui, una vez elegidos los hiperparametros con validacion.

Por cada modelo (backbone x semilla) guarda en outputs/evaluacion/<backbone>_<img_size>/<corrida>/:
metricas.json, matriz_confusion_clasificacion.csv, matriz_confusion_segmentacion.csv
(pixeles) y severidad_por_imagen.csv (real vs predicha). Al final escribe
outputs/evaluacion/tabla_comparativa.csv con media +- desviacion por backbone.

Uso:
    python src/evaluar.py [--img-size 224] [--backbones vit deit swin pvtv2]
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datos import CLASES, CLASES_MASCARA, HojasCafe, cargar_registros, por_split, transformaciones
from entrenar import RAIZ
from metricas import Acumulador
from modelo import ModeloMultitarea

METRICAS_TABLA = ["accuracy", "f1_macro", "miou_lesiones", "mdice_lesiones", "miou_sin_fondo",
                  "miou_3clases", "iou_lesion_3clases", "mae_severidad", "pearson_severidad", "score"]


def guardar_matriz(ruta, matriz, etiquetas):
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["real \\ predicha"] + etiquetas)
        for etiqueta, fila in zip(etiquetas, matriz):
            w.writerow([etiqueta] + list(fila))


def evaluar_checkpoint(ruta_ckpt: Path, dir_salida: Path, dispositivo):
    ckpt = torch.load(ruta_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    modelo = ModeloMultitarea(cfg["backbone"], len(CLASES), len(CLASES_MASCARA), cfg["img_size"], preentrenado=False)
    modelo.load_state_dict(ckpt["modelo"])
    modelo.to(dispositivo)

    test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")
    loader = DataLoader(HojasCafe(test, transformaciones(cfg["img_size"], False, modelo.media, modelo.desviacion), cfg["img_size"]),
                        batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    amp = bool(cfg["amp"]) and dispositivo.type == "cuda"

    # Mismo bucle que validacion, pero conservando el acumulador para guardar el detalle
    modelo.eval()
    acc = Acumulador()
    with torch.no_grad():
        for x, m, c in loader:
            x, m, c = x.to(dispositivo), m.to(dispositivo), c.to(dispositivo)
            with torch.autocast(dispositivo.type, dtype=torch.float16, enabled=amp):
                logits_clf, logits_seg = modelo(x)
            acc.agregar(logits_clf.float(), logits_seg.float(), m, c)
    r = acc.resultados()

    dir_salida.mkdir(parents=True, exist_ok=True)
    (dir_salida / "metricas.json").write_text(json.dumps({"checkpoint": str(ruta_ckpt.relative_to(RAIZ)),
                                                          "epoca": ckpt["epoca"], **r}, indent=2), encoding="utf-8")
    guardar_matriz(dir_salida / "matriz_confusion_clasificacion.csv", acc.conf_clf, CLASES)
    guardar_matriz(dir_salida / "matriz_confusion_segmentacion.csv", acc.conf_seg, CLASES_MASCARA)
    with (dir_salida / "severidad_por_imagen.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "clase", "severidad_real", "severidad_predicha", "error_abs"])
        for reg, real, pred in zip(test, acc.sev_real, acc.sev_pred):
            w.writerow([reg["archivo"], CLASES[reg["clase"]], round(real, 3), round(pred, 3), round(abs(real - pred), 3)])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--backbones", nargs="*", default=["vit", "deit", "swin", "pvtv2"])
    args = ap.parse_args()
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tabla = []
    for b in args.backbones:
        ckpts = sorted((RAIZ / "outputs" / "busqueda" / f"{b}_{args.img_size}" / "final").glob("*/mejor.pt"))
        if not ckpts:
            print(f"[{b}] sin modelos finales, se omite")
            continue
        resultados = []
        for ckpt in ckpts:
            r = evaluar_checkpoint(ckpt, RAIZ / "outputs" / "evaluacion" / f"{b}_{args.img_size}" / ckpt.parent.name, dispositivo)
            print(f"[{b}] {ckpt.parent.name}: score {r['score']:.4f} F1 {r['f1_macro']:.4f} "
                  f"mIoU-les {r['miou_lesiones']:.4f} MAE-sev {r['mae_severidad']:.2f}")
            resultados.append(r)
        fila = {"backbone": b, "modelos": len(resultados)}
        for k in METRICAS_TABLA:
            valores = [r[k] for r in resultados]
            fila[k] = round(statistics.mean(valores), 4)
            fila[f"{k}_std"] = round(statistics.stdev(valores), 4) if len(valores) > 1 else 0.0
        tabla.append(fila)

    if tabla:
        salida = RAIZ / "outputs" / "evaluacion" / f"tabla_comparativa_{args.img_size}.csv"
        with salida.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tabla[0]))
            w.writeheader()
            w.writerows(tabla)
        print(f"\nTabla comparativa: {salida}")


if __name__ == "__main__":
    main()
