"""
Evaluacion por hoja de src/predecir.py (separacion de hojas + severidad), en dos
conjuntos del split de TEST:

1. test normal (750): la hoja mas grande anotada contra la hoja predicha que mas
   se solapa. Sirve para verificar que un metodo nuevo no empeora el caso de
   siempre (una hoja por foto).
2. test sintetico de varias hojas: a cada imagen base (hoja chica respecto de la
   foto) se le pega la hoja anotada de otra imagen de test, a una distancia
   controlada de su hoja ("tocando" 1-3 px, "cerca" 4-20 px, "separadas" 25-60 px,
   a resolucion de trabajo). Como las dos hojas estan anotadas, hay ground truth
   por hoja (mascara, severidad, enfermedad). Las composiciones se generan con
   semilla fija: son las mismas para todos los metodos. No se escribe nada en Datasets/.

Metricas por hoja anotada (emparejada con la hoja predicha de mayor IoU):
IoU de la hoja (hoja + lesion), error absoluto de severidad (pp), enfermedad
correcta y deteccion (IoU >= 0.5). Por imagen: numero de hojas correcto.

Uso:
    python src/evaluar_hojas.py [--metodos una_pasada reemplazo promedio hibrido sam sam_promedio sam_reemplazo] [--n-sinteticas 300]
    (sam = hojas propuestas por SAM 2 + modo hibrido; sam_<modo> = SAM + ese modo. Lento en CPU: usar GPU)
Salida: outputs/evaluacion/hojas/resumen.csv y detalle_<metodo>.csv
"""
import argparse
import csv
import random
import statistics
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.signal import fftconvolve

from datos import CLASES, CLASES_LESION, cargar_registros, por_split, rasterizar_mascara
from entrenar import RAIZ
from predecir import LADO_TRABAJO, cargar_modelo, cargar_sam, predecir

BANDAS = {"tocando": (1, 3), "cerca": (4, 20), "separadas": (25, 60)}
FRACCION_MAX_BASE = 0.35  # la hoja de la imagen base ocupa a lo sumo esta fraccion de la foto


def cargar(r):
    """Imagen + mascara de clases a resolucion de trabajo (igual que predecir)."""
    with Image.open(r["ruta"]) as im:
        img = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    m = rasterizar_mascara(r["anotaciones"], r["alto"], r["ancho"])
    if m.shape != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    esc = min(1.0, LADO_TRABAJO / max(img.shape[:2]))
    if esc < 1:
        tam = (round(img.shape[1] * esc), round(img.shape[0] * esc))
        img = cv2.resize(img, tam, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, tam, interpolation=cv2.INTER_NEAREST)
    return img, m


def hoja_principal(m):
    """Mascara bool de la componente de hoja+lesion mas grande."""
    n, comp, stats, _ = cv2.connectedComponentsWithStats((m >= 1).astype(np.uint8))
    if n <= 1:
        return None
    return comp == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()


def severidad(m, zona):
    v = m[zona]
    total = (v >= 1).sum()
    return 100 * (v >= CLASES_LESION[0]).sum() / total if total else 0.0


def componer(base, donante, rng):
    """Pega la hoja del donante en el fondo de la base a una distancia de una banda al azar.
    Devuelve (imagen, mascara, instancias, banda) o None si no hay lugar."""
    img_a, m_a = base
    img_b, m_b = donante
    zona_a, zona_b = hoja_principal(m_a), hoja_principal(m_b)
    if zona_a is None or zona_b is None:
        return None
    banda = rng.choice(list(BANDAS))
    gap = rng.randint(*BANDAS[banda])
    f, c = np.nonzero(zona_b)
    rec_img = img_b[f.min():f.max() + 1, c.min():c.max() + 1]
    rec_m = np.where(zona_b, m_b, 0)[f.min():f.max() + 1, c.min():c.max() + 1]
    k = rng.randint(0, 3)
    rec_img, rec_m = np.rot90(rec_img, k), np.rot90(rec_m, k)
    if rng.random() < 0.5:
        rec_img, rec_m = rec_img[:, ::-1], rec_m[:, ::-1]
    # Escala: area de la hoja pegada entre 0.5 y 1.1 veces la de la base
    escala = np.sqrt(rng.uniform(0.5, 1.1) * zona_a.sum() / (rec_m >= 1).sum())

    distancia = cv2.distanceTransform((~zona_a).astype(np.uint8), cv2.DIST_L2, 5)
    H, W = m_a.shape
    for _ in range(6):
        h, w = max(1, round(rec_m.shape[0] * escala)), max(1, round(rec_m.shape[1] * escala))
        if h < H and w < W:
            mb = cv2.resize(np.ascontiguousarray(rec_m), (w, h), interpolation=cv2.INTER_NEAREST)
            forma = (mb >= 1).astype(np.float32)
            # Posiciones validas: toda la hoja a >= gap de la base, y tocando la banda [gap, gap+3]
            fuera = fftconvolve((distancia < gap).astype(np.float32), forma[::-1, ::-1], mode="valid")
            cerca = fftconvolve((distancia < gap + 3).astype(np.float32), forma[::-1, ::-1], mode="valid")
            ok = np.argwhere((fuera < 0.5) & (cerca > 0.5))
            if len(ok):
                y, x = ok[rng.randrange(len(ok))]
                ib = cv2.resize(np.ascontiguousarray(rec_img), (w, h), interpolation=cv2.INTER_AREA)
                alfa = cv2.GaussianBlur(forma, (3, 3), 0)[..., None]
                img = img_a.astype(np.float32).copy()
                img[y:y + h, x:x + w] = alfa * ib + (1 - alfa) * img[y:y + h, x:x + w]
                m = np.where(zona_a, m_a, 0).astype(np.uint8)
                inst = zona_a.astype(np.int32)
                pegada = forma > 0
                m[y:y + h, x:x + w][pegada] = mb[pegada]
                inst[y:y + h, x:x + w][pegada] = 2
                return img.astype(np.uint8), m, inst, banda
        escala *= 0.85
    return None


def evaluar_imagen(r_pred, m_real, inst_real, clases_reales):
    """Una fila por hoja anotada: IoU, severidad real/predicha, enfermedad."""
    filas = []
    inst_pred = r_pred["instancias"]
    for j, clase in clases_reales.items():
        zona = inst_real == j
        mejor, iou = 0, 0.0
        for h in range(1, int(inst_pred.max()) + 1):
            zp = inst_pred == h
            inter = (zona & zp).sum()
            if inter:
                v = inter / (zona | zp).sum()
                if v > iou:
                    mejor, iou = h, v
        hoja = r_pred["hojas"][mejor - 1] if mejor else None
        filas.append({
            "iou_hoja": float(iou),
            "detectada": bool(iou >= 0.5),
            "sev_real": float(severidad(m_real, zona)),
            "sev_pred": hoja["severidad"] if hoja else 0.0,
            "clase_real": clase,
            "clase_pred": hoja["clase"] if hoja else "",
        })
    return filas


def resumir(filas, n_ok=None, n_img=None):
    err = [abs(f["sev_real"] - f["sev_pred"]) for f in filas]
    r = {
        "hojas": len(filas),
        "iou_hoja": statistics.mean(f["iou_hoja"] for f in filas),
        "detectadas_pct": 100 * statistics.mean(f["detectada"] for f in filas),
        "mae_severidad": statistics.mean(err),
        "enfermedad_ok_pct": 100 * statistics.mean(f["clase_real"] == f["clase_pred"] for f in filas),
    }
    if n_img:
        r["n_hojas_ok_pct"] = 100 * n_ok / n_img
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metodos", nargs="*", default=["una_pasada", "reemplazo", "promedio", "hibrido"])
    ap.add_argument("--n-sinteticas", type=int, default=300)
    ap.add_argument("--max-test", type=int, default=None, help="limitar el test normal (pruebas rapidas)")
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    modelo = cargar_modelo()
    test = por_split(cargar_registros(RAIZ, "Datasets/RoboflowExport_v2", "data/pool_final.csv",
                                      "data/parches_roboflow_v2"), "test")
    datos = {r["archivo"]: cargar(r) for r in test}

    # Composiciones sinteticas (mismas para todos los metodos)
    rng = random.Random(args.semilla)
    bases = [r for r in test if (z := hoja_principal(datos[r["archivo"]][1])) is not None
             and z.mean() <= FRACCION_MAX_BASE]
    sinteticas = []
    intentos = 0
    while len(sinteticas) < args.n_sinteticas and intentos < 5 * args.n_sinteticas:
        intentos += 1
        a, b = rng.choice(bases), rng.choice(test)
        if a is b:
            continue
        comp = componer(datos[a["archivo"]], datos[b["archivo"]], rng)
        if comp:
            sinteticas.append((a, b, *comp))
    print(f"bases posibles {len(bases)} | sinteticas {len(sinteticas)} "
          f"({', '.join(f'{k} {sum(s[-1] == k for s in sinteticas)}' for k in BANDAS)})")

    salida = RAIZ / "outputs" / "evaluacion" / "hojas"
    salida.mkdir(parents=True, exist_ok=True)
    resumen = []
    generador_sam = None
    for metodo in args.metodos:
        # sam = SAM + hibrido; sam_<modo> = SAM + ese modo de segunda pasada
        if metodo.startswith("sam"):
            modo = metodo.partition("_")[2] or "hibrido"
            generador_sam = generador_sam or cargar_sam()
            sam = generador_sam
        else:
            modo, sam = (None if metodo == "una_pasada" else metodo), None
        detalle = []
        for r in test[:args.max_test]:
            img, m = datos[r["archivo"]]
            zona = hoja_principal(m)
            if zona is None:
                continue
            r_pred = predecir(modelo, img, modo, sam)
            for f in evaluar_imagen(r_pred, m, zona.astype(np.int32), {1: CLASES[r["clase"]]}):
                detalle.append({"conjunto": "test", "banda": "", "archivo": r["archivo"], **f,
                                "n_hojas_pred": len(r_pred["hojas"])})
        resumen.append({"metodo": metodo, "conjunto": "test (1 hoja)", **resumir(detalle)})

        sint = []
        n_ok = {k: 0 for k in BANDAS}
        for a, b, img, m, inst, banda in sinteticas:
            r_pred = predecir(modelo, img, modo, sam)
            n_ok[banda] += len(r_pred["hojas"]) == 2
            for f in evaluar_imagen(r_pred, m, inst, {1: CLASES[a["clase"]], 2: CLASES[b["clase"]]}):
                sint.append({"conjunto": "sintetico", "banda": banda, "archivo": f"{a['archivo']}+{b['archivo']}", **f,
                             "n_hojas_pred": len(r_pred["hojas"])})
        for banda in BANDAS:
            filas = [f for f in sint if f["banda"] == banda]
            if not filas:
                continue
            n_img = sum(s[-1] == banda for s in sinteticas)
            resumen.append({"metodo": metodo, "conjunto": f"sintetico {banda}", **resumir(filas, n_ok[banda], n_img)})
        detalle += sint
        with (salida / f"detalle_{metodo}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(detalle[0]))
            w.writeheader()
            w.writerows(detalle)
        for fila in (f for f in resumen if f["metodo"] == metodo):
            print(fila)

    campos = max((list(f) for f in resumen), key=len)
    nombre = "resumen.csv" if args.max_test is None else f"resumen_{'_'.join(args.metodos)}_parcial.csv"
    with (salida / nombre).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(resumen)
    print(f"\n-> {salida / nombre}")


if __name__ == "__main__":
    main()
