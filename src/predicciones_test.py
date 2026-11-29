"""
Predicciones POR IMAGEN del split de test, para el analisis de la seccion 7.4 del documento:
prueba pareada entre backbones y desempeno por tipo de fondo. src/evaluar.py solo guarda
matrices acumuladas y severidad por imagen; aqui se guarda tambien, por imagen, la clase
predicha, sus probabilidades y la matriz de confusion de pixeles.

Usa el mismo modelo, datos y metricas que src/evaluar.py, y por cada corrida compara lo acumulado
con el metricas.json de esa evaluacion (hecha en GPU con precision mixta). Solo lee Datasets/.

Por cada modelo escribe en outputs/evaluacion/<backbone>_<img_size>/<corrida>/:
- predicciones_por_imagen.csv: archivo, grupo_hoja, clase, clase_pred, p_<clase>, severidades.
- conf_seg_por_imagen.npy: (imagenes, 6, 6), pixeles real x predicho de cada imagen.
Con --mascaras <corrida>, ademas mascaras_test.npz (real y predicha) de esa corrida.
Al final, outputs/evaluacion/verificacion_predicciones_<img_size>.csv.

Uso:
    python src/predicciones_test.py --img-size 384 --mascaras exp20_semilla43
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datos import CLASES, CLASES_MASCARA, HojasCafe, cargar_registros, por_split, transformaciones
from entrenar import RAIZ
from metricas import Acumulador, severidad
from modelo import ModeloMultitarea

COMPARAR = ["accuracy", "f1_macro", "miou_lesiones", "mdice_lesiones", "miou_3clases", "mae_severidad", "score"]


@torch.no_grad()
def predecir_corrida(ruta_ckpt, dir_salida, dispositivo, num_workers, guardar_mascaras):
    ckpt = torch.load(ruta_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    modelo = ModeloMultitarea(cfg["backbone"], len(CLASES), len(CLASES_MASCARA), cfg["img_size"], preentrenado=False)
    modelo.load_state_dict(ckpt["modelo"])
    modelo.to(dispositivo).eval()

    test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")
    loader = DataLoader(HojasCafe(test, transformaciones(cfg["img_size"], False, modelo.media, modelo.desviacion), cfg["img_size"]),
                        batch_size=cfg["batch_size"], shuffle=False, num_workers=num_workers)
    m_clases = len(CLASES_MASCARA)
    acc = Acumulador()
    probs, confs, reales, predichas = [], [], [], []
    for x, m, c in loader:
        x, m, c = x.to(dispositivo), m.to(dispositivo), c.to(dispositivo)
        logits_clf, logits_seg = modelo(x)
        acc.agregar(logits_clf, logits_seg, m, c)
        pred = logits_seg.argmax(1)
        probs.append(logits_clf.softmax(1).cpu().numpy())
        for mi, pi in zip(m, pred):
            confs.append(torch.bincount((mi * m_clases + pi).flatten(), minlength=m_clases ** 2).reshape(m_clases, m_clases).cpu().numpy())
        if guardar_mascaras:
            reales.append(m.cpu().numpy().astype(np.uint8))
            predichas.append(pred.cpu().numpy().astype(np.uint8))
    probs = np.concatenate(probs)

    dir_salida.mkdir(parents=True, exist_ok=True)
    np.save(dir_salida / "conf_seg_por_imagen.npy", np.stack(confs).astype(np.int32))
    with (dir_salida / "predicciones_por_imagen.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "grupo_hoja", "clase", "clase_pred", *[f"p_{c}" for c in CLASES], "severidad_real", "severidad_predicha", "ruta_imagen"])
        for reg, p, real, pred in zip(test, probs, acc.sev_real, acc.sev_pred):
            w.writerow([reg["archivo"], reg["grupo_hoja"], CLASES[reg["clase"]], CLASES[int(p.argmax())], *[round(float(v), 5) for v in p],
                        round(real, 4), round(pred, 4), reg["ruta"].relative_to(RAIZ)])
    if guardar_mascaras:
        np.savez_compressed(dir_salida / "mascaras_test.npz", real=np.concatenate(reales), predicha=np.concatenate(predichas))
    return acc.resultados()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--backbones", nargs="*", default=["vit", "deit", "swin", "pvtv2"])
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--mascaras", default=None, help="corrida de la que se guardan las mascaras (p. ej. exp20_semilla43)")
    args = ap.parse_args()
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    filas = []
    for b in args.backbones:
        for ckpt in sorted((RAIZ / "outputs" / "busqueda" / f"{b}_{args.img_size}" / "final").glob("*/mejor.pt")):
            salida = RAIZ / "outputs" / "evaluacion" / f"{b}_{args.img_size}" / ckpt.parent.name
            t = time.time()
            r = predecir_corrida(ckpt, salida, dispositivo, args.num_workers, ckpt.parent.name == args.mascaras)
            guardado = json.loads((salida / "metricas.json").read_text(encoding="utf-8"))
            dif = {k: abs(r[k] - guardado[k]) for k in COMPARAR}
            filas.append({"backbone": b, "corrida": ckpt.parent.name, "segundos": round(time.time() - t),
                          "dif_max": max(dif.values()), **{f"dif_{k}": dif[k] for k in COMPARAR}})
            print(f"[{b}] {ckpt.parent.name}: {filas[-1]['segundos']} s | score {r['score']:.4f} (guardado {guardado['score']:.4f}) "
                  f"| dif. maxima {filas[-1]['dif_max']:.5f}", flush=True)

    with (RAIZ / "outputs" / "evaluacion" / f"verificacion_predicciones_{args.img_size}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


if __name__ == "__main__":
    main()
