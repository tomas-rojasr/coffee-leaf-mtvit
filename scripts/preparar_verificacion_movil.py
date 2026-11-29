"""
Prepara el modo de verificación de la app móvil (app/nucleo/, botón "Verificar"):
N imágenes de test con la respuesta del modelo PyTorch congelado como referencia, para
comprobar EN EL TELÉFONO que cada motor (WebGPU, WebAssembly) da los mismos números.

Para medir solo el motor, el teléfono recibe la misma entrada que el modelo en Python: la
imagen ya redimensionada a SxS con A.Resize (uint8), no el JPEG (el decodificador de Safari
puede diferir en un nivel). El redimensionado en JS ya se comparó aparte
(scripts/verificar_procesamiento_js.py).

Escribe en app/nucleo/verificacion/ (no se versiona: son copias del dataset):
- entradas.bin: N x S x S x 3 uint8 (RGB, fila por fila)
- mascaras.bin: N x S x S uint8, argmax de la segmentación de PyTorch a SxS
- referencia.json: por imagen, archivo, clase real, probabilidades, clase y severidad de PyTorch
- hojas.bin + referencia.json["hojas"]: casos para verificar en el teléfono la inferencia por
  hoja completa (app/nucleo/hojas.mjs) contra predecir(modelo, imagen, "promedio"):
  composiciones sintéticas de dos hojas (src/evaluar_hojas.componer) y fotos de test de lado
  <= 1024 (RGB uint8, fila por fila, una tras otra), con las hojas, clase, severidad, área y caja

- sam.json + sam.bin (con --sam N, aparte del resto): N fotos en la planta para el botón
  "Verificar SAM", con el resultado del método del sistema, predecir(modelo, imagen, "promedio",
  sam=cargar_sam()) en PyTorch: hojas, clase, severidad y caja, y el número de candidatas de SAM.
  Tarda 1-2 min por foto en la CPU del PC.

Uso:
    .venv-train/bin/python scripts/preparar_verificacion_movil.py [--por-clase 6] [--sinteticas 4] [--reales 2]
    .venv-train/bin/python scripts/preparar_verificacion_movil.py --sam 3     # solo los casos de SAM
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from datos import CLASES, CLASES_LESION, CLASES_MASCARA, cargar_registros, por_split  # noqa: E402
from evaluar_hojas import FRACCION_MAX_BASE, cargar, componer, hoja_principal  # noqa: E402
from predecir import CHECKPOINT, EXTENSIONES, cargar_modelo, cargar_sam, predecir  # noqa: E402

SALIDA = RAIZ / "app" / "nucleo" / "verificacion"
FOTOS_SAM = [RAIZ / "Fotos_hojas_finca", RAIZ / "fotos_hojas_web"]


def preparar_sam(modelo, n: int):
    """Casos del botón "Verificar SAM": fotos en la planta y el resultado de predecir(..., sam)."""
    fotos = []
    for k, carpeta in enumerate(FOTOS_SAM):
        lista = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES)
        # n repartido entre las carpetas; el resto, a las primeras (3 -> 2 de la finca y 1 de la web)
        cuantas = n // len(FOTOS_SAM) + (k < n % len(FOTOS_SAM))
        if cuantas:
            fotos += [lista[i] for i in np.linspace(0, len(lista) - 1, cuantas).round().astype(int)]
    generador = cargar_sam(dispositivo="cpu")
    capturadas = {}
    generar = generador.generate
    generador.generate = lambda img: capturadas.setdefault("ultimas", generar(img))
    casos, bloques, offset = [], [], 0
    for ruta in fotos:
        with Image.open(ruta) as im:
            img = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        capturadas.clear()
        r = predecir(modelo, img, "promedio", generador)
        alto, ancho = img.shape[:2]
        casos.append({
            "archivo": f"{ruta.parent.name}/{ruta.name}", "ancho": ancho, "alto": alto, "offset": offset,
            "candidatas": len(capturadas["ultimas"]), "clase_imagen": r["clase_imagen"],
            "hojas": [{"clase": h["clase"], "severidad": h["severidad"], "area_pct": h["area_pct"], "caja": list(h["caja"])}
                      for h in r["hojas"]],
        })
        bloques.append(np.ascontiguousarray(img, np.uint8).ravel())
        offset += img.size
        print(f"  SAM {ruta.name}: {ancho}x{alto}, {len(capturadas['ultimas'])} candidatas, {len(r['hojas'])} hoja(s): "
              + ", ".join(f"{h['clase']} {h['severidad']:.2f} %" for h in r["hojas"]), flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.concatenate(bloques).tofile(SALIDA / "sam.bin")
    (SALIDA / "sam.json").write_text(json.dumps({
        "fuente": "PyTorch CPU: modelo congelado + SAM 2.1 Hiera Small (sam2 1.1.0), SAM + promedio + rescate",
        "casos": casos}, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(casos)} fotos para verificar SAM en {SALIDA}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-clase", type=int, default=6)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--sinteticas", type=int, default=4, help="composiciones de dos hojas")
    ap.add_argument("--reales", type=int, default=2, help="fotos de test de lado <= 1024")
    ap.add_argument("--sam", type=int, default=0, help="solo prepara N fotos en la planta para verificar SAM")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    modelo = cargar_modelo(args.checkpoint, torch.device("cpu"))
    if args.sam:
        preparar_sam(modelo, args.sam)
        return
    s = modelo.img_size
    cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
    test = por_split(cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"]), "test")
    elegidas = []
    for c in range(len(CLASES)):
        de_clase = sorted((r for r in test if r["clase"] == c), key=lambda r: r["archivo"])
        idx = np.linspace(0, len(de_clase) - 1, args.por_clase).round().astype(int)
        elegidas += [de_clase[i] for i in idx]

    redim = A.Resize(s, s)
    norm = A.Normalize(mean=modelo.media, std=modelo.desviacion)
    entradas, mascaras, filas = [], [], []
    for r in elegidas:
        with Image.open(r["ruta"]) as im:
            imagen = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        chico = redim(image=imagen)["image"]  # uint8 (S, S, 3)
        x = torch.from_numpy(norm(image=chico)["image"].transpose(2, 0, 1)).unsqueeze(0)
        logits_clf, logits_seg = modelo(x)
        prob = logits_clf.softmax(1)[0].numpy()
        mascara = logits_seg[0].argmax(0).numpy().astype(np.uint8)
        conteo = np.bincount(mascara.ravel(), minlength=len(CLASES_MASCARA))
        total = conteo[1:].sum()
        sev = float(100 * conteo[CLASES_LESION].sum() / total) if total else 0.0
        entradas.append(chico)
        mascaras.append(mascara)
        filas.append({
            "archivo": r["archivo"],
            "clase_real": CLASES[r["clase"]],
            "prob": [float(p) for p in prob],
            "clase": CLASES[int(prob.argmax())],
            "severidad": sev,
        })

    # Casos por hoja: la imagen entera (como la recibe la app) y el resultado de predecir()
    casos = []
    if args.sinteticas:
        datos = {r["archivo"]: cargar(r) for r in test}
        rng = random.Random(1)
        bases = [r for r in test if (z := hoja_principal(datos[r["archivo"]][1])) is not None
                 and z.mean() <= FRACCION_MAX_BASE]
        bandas = ["tocando", "cerca", "separadas", "cerca"][:args.sinteticas]
        intentos = 0
        while bandas and intentos < 500:
            intentos += 1
            a, b = rng.choice(bases), rng.choice(test)
            comp = None if a is b else componer(datos[a["archivo"]], datos[b["archivo"]], rng)
            if comp and comp[3] in bandas:
                bandas.remove(comp[3])
                casos.append((f"sintético {comp[3]}", f"{a['archivo']}+{b['archivo']}", comp[0]))
    chicas = [r for r in test if max(r["ancho"], r["alto"]) <= 1024]
    for i in np.linspace(0, len(chicas) - 1, args.reales).round().astype(int) if args.reales else []:
        with Image.open(chicas[i]["ruta"]) as im:
            casos.append(("test", chicas[i]["archivo"], np.asarray(ImageOps.exif_transpose(im).convert("RGB"))))
    ref_hojas, bloques, offset = [], [], 0
    for conjunto, nombre, img in casos:
        r = predecir(modelo, img, "promedio")
        alto, ancho = img.shape[:2]
        ref_hojas.append({
            "conjunto": conjunto, "archivo": nombre, "ancho": ancho, "alto": alto, "offset": offset,
            "clase_imagen": r["clase_imagen"],
            "hojas": [{"clase": h["clase"], "severidad": h["severidad"], "area_pct": h["area_pct"], "caja": list(h["caja"])}
                      for h in r["hojas"]],
        })
        bloques.append(np.ascontiguousarray(img, np.uint8).ravel())
        offset += img.size

    SALIDA.mkdir(parents=True, exist_ok=True)
    if bloques:
        np.concatenate(bloques).tofile(SALIDA / "hojas.bin")
    np.stack(entradas).tofile(SALIDA / "entradas.bin")
    np.stack(mascaras).tofile(SALIDA / "mascaras.bin")
    md5 = hashlib.md5(args.checkpoint.read_bytes()).hexdigest()
    ref = {
        "fuente": "PyTorch CPU, modelo congelado",
        "checkpoint_md5": md5,
        "img_size": s,
        "n": len(filas),
        "clases": CLASES,
        "imagenes": filas,
        "hojas": ref_hojas,
    }
    (SALIDA / "referencia.json").write_text(json.dumps(ref, ensure_ascii=False) + "\n", encoding="utf-8")
    mb = sum(p.stat().st_size for p in SALIDA.iterdir()) / 2**20
    acc = sum(f["clase"] == f["clase_real"] for f in filas) / len(filas)
    print(f"{len(filas)} imágenes ({args.por_clase} por clase), {mb:.1f} MB en {SALIDA}; accuracy de referencia {acc:.3f}")
    for c in ref_hojas:
        print(f"  {c['conjunto']}: {c['ancho']}x{c['alto']}, {len(c['hojas'])} hoja(s): "
              + ", ".join(f"{h['clase']} {h['severidad']:.2f} %" for h in c["hojas"]))


if __name__ == "__main__":
    main()
