"""
Pipeline de datos: cruza data/pool_final.csv (clase, split, grupo de hoja) con el
export COCO de Roboflow (imagenes + anotaciones) y entrega, por imagen:

- imagen normalizada (tensor 3xSxS)
- mascara de segmentacion (tensor SxS, long): 0 fondo, 1 hoja, 2 Cercospora,
  3 Miner, 4 Phoma, 5 Rust. Se pinta primero la hoja y encima las lesiones.
- clase de la imagen (indice en CLASES)

Las mascaras se rasterizan al vuelo desde el COCO (no se guardan en disco): la
unica fuente de verdad es el export + los parches de data/parches_roboflow_v<N>/.
Se usan las imagenes del export (no las de PoolFinal/): Roboflow aplico
auto-orient y las anotaciones corresponden a la imagen girada.
"""
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset

CLASES = ["Cercospora", "Healthy", "Miner", "Phoma", "Rust"]
CLASES_MASCARA = ["fondo", "hoja", "Cercospora", "Miner", "Phoma", "Rust"]
ID_MASCARA = {"leaf": 1, "cercospora": 2, "miner": 3, "phoma": 4, "rust": 5}
CLASES_LESION = [2, 3, 4, 5]


def clave_export(nombre: str) -> str:
    """Nombre de PoolFinal/ -> nombre que Roboflow guarda en images[].extra.name.

    Misma regla que project_context/scripts/validar_anotaciones_roboflow.py."""
    m = re.match(r"^(.*?)(?:_([a-z]+))?\.rf\.[A-Za-z0-9]+\.([a-z]+)$", nombre)
    if m:
        base, sub, ext = m.groups()
        nombre = f"{base}.{ext}" if sub == ext else f"{base}{'_' + sub if sub else ''}.{ext}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", nombre)


def cargar_registros(raiz: Path, export_dir: str, manifest: str, parches_dir: str | None = None):
    """Una entrada por imagen del pool con todo lo necesario para cargarla."""
    raiz = Path(raiz)
    export = raiz / export_dir
    if parches_dir and any((raiz / parches_dir).glob("*.coco.json")):
        if not any(export.glob("*/_annotations.coco.original.json")):
            raise RuntimeError(
                f"Hay parches en {parches_dir} sin aplicar a {export_dir}: "
                "correr project_context/scripts/parchear_export_roboflow.py"
            )

    with (raiz / manifest).open(newline="", encoding="utf-8") as f:
        filas = {clave_export(r["archivo"]): r for r in csv.DictReader(f)}

    registros = []
    for split_dir in sorted(d for d in export.iterdir() if d.is_dir()):
        coco = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
        categorias = {c["id"]: c["name"] for c in coco["categories"]}
        anns = defaultdict(list)
        for a in coco["annotations"]:
            nombre = categorias[a["category_id"]]
            if nombre in ID_MASCARA:
                anns[a["image_id"]].append((ID_MASCARA[nombre], a["segmentation"]))
        for img in coco["images"]:
            fila = filas.pop(img["extra"]["name"])
            registros.append({
                "archivo": fila["archivo"],
                "clase": CLASES.index(fila["clase"]),
                "split": fila["split"],
                "grupo_hoja": fila["grupo_hoja"],
                "ruta": split_dir / img["file_name"],
                "alto": img["height"],
                "ancho": img["width"],
                "anotaciones": anns[img["id"]],
            })
    if filas:
        raise RuntimeError(f"{len(filas)} imagenes del manifest no estan en {export_dir}")
    return registros


def rasterizar_mascara(anotaciones, alto, ancho):
    mascara = np.zeros((alto, ancho), np.uint8)
    # Hoja primero, lesiones encima (una lesion en el borde queda como lesion)
    for clase_id, seg in sorted(anotaciones, key=lambda a: a[0] != 1):
        if isinstance(seg, dict):
            counts = seg["counts"].encode() if isinstance(seg["counts"], str) else seg["counts"]
            rle = {"size": seg["size"], "counts": counts}
            if isinstance(counts, list):
                rle = mask_utils.frPyObjects(rle, alto, ancho)
        else:
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, alto, ancho))
        mascara[mask_utils.decode(rle).astype(bool)] = clase_id
    return mascara


def transformaciones(img_size: int, entrenamiento: bool, media, desviacion):
    """Mismas transformaciones geometricas para imagen y mascara (albumentations).

    Se redimensiona a SxS sin conservar la proporcion (igual que la tesis anterior):
    la severidad es un cociente de areas y no cambia con un estiramiento uniforme."""
    comunes = [A.Resize(img_size, img_size)]
    if entrenamiento:
        comunes += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.85, 1.15), rotate=(-20, 20), translate_percent=(-0.05, 0.05),
                     border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.7),
        ]
    return A.Compose(comunes + [A.Normalize(mean=media, std=desviacion), ToTensorV2()])


class HojasCafe(Dataset):
    def __init__(self, registros, transform, img_size: int):
        self.registros = registros
        self.transform = transform
        self.img_size = img_size

    def __len__(self):
        return len(self.registros)

    def __getitem__(self, i):
        r = self.registros[i]
        with Image.open(r["ruta"]) as im:
            # Decodificar el JPEG ya reducido (>= img_size por lado) ahorra mucho tiempo
            im.draft("RGB", (self.img_size, self.img_size))
            imagen = np.asarray(im.convert("RGB"))
        mascara = rasterizar_mascara(r["anotaciones"], r["alto"], r["ancho"])
        if mascara.shape != imagen.shape[:2]:
            mascara = cv2.resize(mascara, (imagen.shape[1], imagen.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = self.transform(image=imagen, mask=mascara)
        return out["image"], out["mask"].long(), torch.tensor(r["clase"])


def por_split(registros, split):
    return [r for r in registros if r["split"] == split]


def subconjunto_estratificado(registros, fraccion: float, semilla: int):
    """Muestra `fraccion` de cada clase (para el random search sobre un subconjunto del train)."""
    rng = random.Random(semilla)
    por_clase = defaultdict(list)
    for r in registros:
        por_clase[r["clase"]].append(r)
    salida = []
    for clase in sorted(por_clase):
        grupo = sorted(por_clase[clase], key=lambda r: r["archivo"])
        salida += rng.sample(grupo, max(1, round(len(grupo) * fraccion)))
    return salida
