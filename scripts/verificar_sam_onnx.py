"""
Compara SAM 2.1 en ONNX (scripts/exportar_sam_onnx.py) con PyTorch (sam2==1.1.0), en las mismas
condiciones de src/predecir.py (cargar_sam + hojas_sam):

1. Codificador: mismas entradas -> diferencia de image_embed y high_res_feats.
2. Decodificador: los 576 puntos de la rejilla (24x24) -> diferencia de low_res_masks e
   iou_predictions, con las características de PyTorch (aislado) y con las de ONNX (de punta a
   punta).
3. Generador automático: SAM2AutomaticMaskGenerator.generate() de PyTorch frente a
   `generar_onnx()`, una reimplementación en numpy sobre ONNX que es la referencia del port a
   JavaScript (misma rejilla, filtros por IoU > 0,8 y estabilidad >= 0,9, cajas y NMS 0,7).
   Se emparejan las máscaras y se informa cuántas coinciden y su IoU.
4. Tiempos en la CPU del PC (onnxruntime): codificador y decodificador por tamaño de lote.

El decodificador ONNX es DecodificadorCompartido (scripts/exportar_sam_onnx.py): el mismo cálculo
reordenado para no repetir la imagen por punto; "aislado" lo compara con PyTorch usando las
características de PyTorch.

Escribe outputs/movil/verificacion_sam_onnx.json.

Uso:
    .venv-train/bin/python scripts/verificar_sam_onnx.py [fotos o carpetas ...] [--modelo facebook/sam2.1-hiera-small]
                                                          [--onnx-sufijo ""|_fp16] [--sin-tiempos]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from predecir import EXTENSIONES, LADO_TRABAJO, SAM_MODELO, SAM_PUNTOS, cargar_sam  # noqa: E402

sys.path.insert(0, str(RAIZ / "scripts"))
from exportar_sam_onnx import capa1_imagen  # noqa: E402

NOMBRES_COD = ["image_embed", "high_res_feats_0", "high_res_feats_1", "capa1_k", "capa1_v", "capa1_q"]

FOTOS_DEFECTO = [RAIZ / "Fotos_hojas_finca"]
PRED_IOU, ESTABILIDAD, OFFSET, NMS = 0.8, 0.9, 1.0, 0.7  # cargar_sam + valores por defecto de la libreria


def imagen_trabajo(ruta: Path) -> np.ndarray:
    """La imagen que predecir.hojas_sam le pasa a SAM: lado mayor <= LADO_TRABAJO con INTER_AREA."""
    imagen = np.array(ImageOps.exif_transpose(Image.open(ruta)).convert("RGB"))
    alto, ancho = imagen.shape[:2]
    esc = min(1.0, LADO_TRABAJO / max(alto, ancho))
    tam = (round(alto * esc), round(ancho * esc))
    return cv2.resize(imagen, tam[::-1], interpolation=cv2.INTER_AREA) if esc < 1 else imagen


def rejilla(n: int = SAM_PUNTOS) -> np.ndarray:
    """sam2.utils.amg.build_point_grid."""
    offset = 1 / (2 * n)
    lado = np.linspace(offset, 1 - offset, n)
    return np.stack([np.tile(lado[None, :], (n, 1)), np.tile(lado[:, None], (1, n))], axis=-1).reshape(-1, 2)


def puntos_1024(trabajo: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """Puntos en píxeles de la imagen de trabajo (float64, como el generador) y en la entrada de 1024
    (float32, transform_coords con normalize=True)."""
    alto, ancho = trabajo.shape[:2]
    p = rejilla() * np.array([ancho, alto])[None]
    t = torch.as_tensor(p, dtype=torch.float32).clone()
    t[:, 0] = t[:, 0] / ancho
    t[:, 1] = t[:, 1] / alto
    return p, t * 1024


def entrada_1024(trabajo: np.ndarray) -> np.ndarray:
    """ToTensor + Resize((1024, 1024)) de SAM2Transforms, sin Normalize (va en el grafo)."""
    from torchvision.transforms import Resize, ToTensor
    return Resize((1024, 1024))(ToTensor()(trabajo))[None].numpy()


def generar_onnx(cod, dec, trabajo, lote=64):
    """SAM2AutomaticMaskGenerator.generate (crop_n_layers=0, sin m2m) sobre ONNX, en numpy:
    referencia del port a JavaScript. Devuelve una lista de dicts como generate()."""
    alto, ancho = trabajo.shape[:2]
    feats = dict(zip(NOMBRES_COD, cod.run(None, {"imagen": entrada_1024(trabajo)})))
    p_img, p_1024 = puntos_1024(trabajo)
    mascaras, ious, estab, cajas, puntos = [], [], [], [], []
    for i in range(0, len(p_img), lote):
        low, iou = dec.run(None, {**feats, "puntos": p_1024[i:i + lote, None].numpy()})
        for b in range(low.shape[0]):
            for k in range(3):
                if not iou[b, k] > PRED_IOU:
                    continue
                m = F.interpolate(torch.from_numpy(low[b, k][None, None]), (alto, ancho), mode="bilinear",
                                  align_corners=False)[0, 0]
                inter = int((m > OFFSET).sum())
                union = int((m > -OFFSET).sum())
                s = inter / union if union else 0.0
                if s < ESTABILIDAD:
                    continue
                binaria = (m > 0).numpy()
                filas, cols = np.nonzero(binaria)
                caja = [cols.min(), filas.min(), cols.max(), filas.max()] if len(filas) else [0, 0, 0, 0]
                mascaras.append(binaria)
                ious.append(float(iou[b, k]))
                estab.append(s)
                cajas.append(caja)
                puntos.append(p_img[i + b])
    if not mascaras:
        return []
    from torchvision.ops import nms
    quedan = nms(torch.tensor(cajas, dtype=torch.float32), torch.tensor(ious), NMS).tolist()
    return [{"segmentation": mascaras[j], "predicted_iou": ious[j], "stability_score": estab[j],
             "bbox": cajas[j], "point_coords": [list(puntos[j])]} for j in quedan]


def emparejar(a, b):
    """Cada máscara de `a` con la de `b` de mayor IoU -> (IoU, píxeles distintos con esa pareja)."""
    if not a or not b:
        return [], []
    A = np.stack([m["segmentation"].ravel() for m in a]).astype(np.float32)
    B = np.stack([m["segmentation"].ravel() for m in b]).astype(np.float32)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None] - inter
    iou = inter / np.maximum(union, 1)
    j = iou.argmax(1)
    return iou.max(1).tolist(), (union - inter)[np.arange(len(a)), j].astype(int).tolist()


def maxdif(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fotos", nargs="*", type=Path, default=FOTOS_DEFECTO)
    ap.add_argument("--modelo", default=SAM_MODELO)
    ap.add_argument("--onnx-sufijo", default="")
    ap.add_argument("--max-fotos", type=int, default=6)
    ap.add_argument("--sin-tiempos", action="store_true")
    args = ap.parse_args()

    nombre = args.modelo.split("/")[-1].replace("-", "_")
    dir_onnx = RAIZ / "outputs" / "movil"
    opciones = ort.SessionOptions()
    opciones.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cod = ort.InferenceSession(str(dir_onnx / f"{nombre}_codificador{args.onnx_sufijo}.onnx"), opciones)
    dec = ort.InferenceSession(str(dir_onnx / f"{nombre}_decodificador{args.onnx_sufijo}.onnx"), opciones)
    generador = cargar_sam(args.modelo, "cpu")
    pred = generador.predictor

    rutas = []
    for r in args.fotos:
        rutas += sorted(p for p in r.iterdir() if p.suffix.lower() in EXTENSIONES) if r.is_dir() else [r]
    rutas = rutas[:args.max_fotos]

    filas = []
    for ruta in rutas:
        trabajo = imagen_trabajo(ruta)
        fila = {"foto": str(ruta.relative_to(RAIZ)) if ruta.is_relative_to(RAIZ) else str(ruta),
                "trabajo": f"{trabajo.shape[1]}x{trabajo.shape[0]}"}
        # 1. Codificador
        pred.set_image(trabajo)
        with torch.no_grad():
            _, *capa1 = capa1_imagen(generador.predictor.model, pred._features["image_embed"])
        t_feats = dict(zip(NOMBRES_COD, [pred._features["image_embed"].numpy(),
                                         *(f.numpy() for f in pred._features["high_res_feats"]),
                                         *(c.numpy() for c in capa1)]))
        o_feats = dict(zip(NOMBRES_COD, cod.run(None, {"imagen": entrada_1024(trabajo)})))
        fila["codificador_maxdif"] = {k: maxdif(t_feats[k], o_feats[k]) for k in NOMBRES_COD}
        fila["codificador_escala"] = float(np.abs(t_feats["image_embed"]).max())
        # 2. Decodificador (lotes de 64, como el generador)
        _, p_1024 = puntos_1024(trabajo)
        dif = {"aislado_low": 0.0, "aislado_iou": 0.0, "punta_low": 0.0, "punta_iou": 0.0}
        for i in range(0, len(p_1024), 64):
            pts = p_1024[i:i + 64]
            with torch.no_grad():
                _, t_iou, t_low = pred._predict(pts[:, None], torch.ones(len(pts), 1, dtype=torch.int),
                                                multimask_output=True, return_logits=True)
            # _predict devuelve low_res con clamp(-32, 32); el ONNX sin clamp
            for clave, feats in {"aislado": t_feats, "punta": o_feats}.items():
                low, iou = dec.run(None, {**feats, "puntos": pts[:, None].numpy()})
                dif[f"{clave}_low"] = max(dif[f"{clave}_low"], maxdif(t_low.numpy(), np.clip(low, -32, 32)))
                dif[f"{clave}_iou"] = max(dif[f"{clave}_iou"], maxdif(t_iou.numpy(), iou))
        fila["decodificador_maxdif"] = dif
        # 3. Generador completo
        t0 = time.perf_counter()
        ref = generador.generate(trabajo)
        fila["torch_generate_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        nuevo = generar_onnx(cod, dec, trabajo)
        fila["onnx_generate_s"] = round(time.perf_counter() - t0, 2)
        ious, distintos = emparejar(ref, nuevo)
        ious_inv, _ = emparejar(nuevo, ref)
        fila["generador"] = {
            "mascaras_torch": len(ref), "mascaras_onnx": len(nuevo),
            "torch_con_pareja_iou_0.99": sum(i >= 0.99 for i in ious),
            "onnx_con_pareja_iou_0.99": sum(i >= 0.99 for i in ious_inv),
            "iou_min_pareja": round(min(ious), 5) if ious else None,
            "pixeles_distintos_parejas": int(sum(distintos)),
        }
        print(json.dumps(fila, ensure_ascii=False), flush=True)
        filas.append(fila)

    resultado = {"modelo": args.modelo, "onnx_sufijo": args.onnx_sufijo, "fotos": filas}
    if not args.sin_tiempos:
        trabajo = imagen_trabajo(rutas[0])
        x = entrada_1024(trabajo)
        tiempos = {}
        for hilos in (2, 4):
            o = ort.SessionOptions()
            o.intra_op_num_threads = hilos
            o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            c = ort.InferenceSession(str(dir_onnx / f"{nombre}_codificador{args.onnx_sufijo}.onnx"), o)
            d = ort.InferenceSession(str(dir_onnx / f"{nombre}_decodificador{args.onnx_sufijo}.onnx"), o)
            feats = dict(zip(NOMBRES_COD, c.run(None, {"imagen": x})))
            t0 = time.perf_counter()
            for _ in range(2):
                c.run(None, {"imagen": x})
            tiempos[f"codificador_{hilos}hilos_s"] = round((time.perf_counter() - t0) / 2, 2)
            _, p = puntos_1024(trabajo)
            for lote in (8, 16, 64):
                t0 = time.perf_counter()
                for i in range(0, 576, lote):
                    d.run(None, {**feats, "puntos": p[i:i + lote, None].numpy()})
                tiempos[f"decodificador_576_lote{lote}_{hilos}hilos_s"] = round(time.perf_counter() - t0, 2)
            print(tiempos, flush=True)
        resultado["tiempos_cpu_pc"] = tiempos
    salida = RAIZ / "outputs" / "movil" / f"verificacion_sam_onnx{args.onnx_sufijo}.json"
    salida.write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"-> {salida}")


if __name__ == "__main__":
    main()
