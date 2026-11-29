"""
Exporta el modelo congelado (PVTv2-B2, 384 px, semilla 43) a ONNX para ejecutarlo en el
navegador con ONNX Runtime Web (prueba de concepto PWA, DECISION_APLICACION_MOVIL.md).

No modifica el checkpoint ni src/: carga el modelo igual que src/predecir.py y lo envuelve
para que el grafo incluya lo que no depende del tamano de la foto:

- entrada "imagen": float32 (1, 3, S, S), RGB 0-255, ya redimensionada a SxS sin conservar
  la proporcion (lo mismo que A.Resize en datos.transformaciones);
- dentro del grafo: normalizacion con la media y la desviacion del preentrenamiento
  (A.Normalize con max_pixel_value=255);
- salidas: "prob_clase" (1, 5), softmax de la cabeza de clasificacion, y "logits_seg"
  (1, 6, S, S), logits de segmentacion SIN softmax: predecir.py primero los interpola al
  tamano de trabajo y despues aplica softmax, y el orden cambia el resultado.

Fuera del grafo quedan (en la app): el redimensionado de la foto, la interpolacion de los
logits al tamano de trabajo, la separacion de hojas y la severidad.

Escribe outputs/movil/<nombre>.onnx (un solo archivo, pesos incluidos) y <nombre>.json con
los metadatos (tambien guardados dentro del ONNX).

Uso:
    .venv-train/bin/python scripts/exportar_onnx.py [--checkpoint ruta/mejor.pt] [--salida dir] [--opset 18]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from datos import CLASES, CLASES_MASCARA  # noqa: E402
from predecir import CHECKPOINT, cargar_modelo  # noqa: E402


class ModeloExportable(nn.Module):
    """Normalizacion + modelo multitarea + softmax de la clasificacion."""

    def __init__(self, modelo):
        super().__init__()
        self.modelo = modelo
        self.register_buffer("media", 255 * torch.tensor(modelo.media).view(1, 3, 1, 1))
        self.register_buffer("desviacion", 255 * torch.tensor(modelo.desviacion).view(1, 3, 1, 1))

    def forward(self, imagen):
        logits_clf, logits_seg = self.modelo((imagen - self.media) / self.desviacion)
        return logits_clf.softmax(1), logits_seg


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "movil")
    ap.add_argument("--nombre", default="pvtv2_384_s43")
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()

    modelo = cargar_modelo(args.checkpoint, torch.device("cpu"))
    s = modelo.img_size
    envoltura = ModeloExportable(modelo).eval()
    x = torch.rand(1, 3, s, s) * 255

    args.salida.mkdir(parents=True, exist_ok=True)
    ruta = args.salida / f"{args.nombre}.onnx"
    with torch.no_grad():
        programa = torch.onnx.export(envoltura, (x,), dynamo=True, opset_version=args.opset,
                                     input_names=["imagen"], output_names=["prob_clase", "logits_seg"],
                                     external_data=False, optimize=True, verify=False)
    programa.save(str(ruta), external_data=False)

    try:
        ckpt_rel = str(args.checkpoint.resolve().relative_to(RAIZ))
    except ValueError:
        ckpt_rel = str(args.checkpoint)
    meta = {
        "modelo": "PVTv2-B2 multitarea (clasificacion + segmentacion)",
        "checkpoint": ckpt_rel,
        "checkpoint_md5": md5(args.checkpoint),
        "img_size": s,
        "entrada": f"imagen float32 (1,3,{s},{s}) RGB 0-255, redimensionada a {s}x{s} sin conservar proporcion",
        "normalizacion_en_grafo": {"media": list(modelo.media), "desviacion": list(modelo.desviacion)},
        "salidas": {"prob_clase": f"(1,{len(CLASES)}) softmax", "logits_seg": f"(1,{len(CLASES_MASCARA)},{s},{s}) logits"},
        "clases": CLASES,
        "clases_mascara": CLASES_MASCARA,
        "opset": args.opset,
        "torch": torch.__version__,
        "onnx": onnx.__version__,
    }
    m = onnx.load(str(ruta))
    onnx.checker.check_model(m)
    m.metadata_props.clear()
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
    onnx.save(m, str(ruta))
    meta["onnx_md5"] = md5(ruta)
    meta["onnx_mb"] = round(ruta.stat().st_size / 2**20, 1)
    (args.salida / f"{args.nombre}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ops = sorted({n.op_type for n in m.graph.node})
    print(f"{ruta} ({meta['onnx_mb']} MB, opset {args.opset})")
    print(f"operadores ({len(ops)}): {', '.join(ops)}")


if __name__ == "__main__":
    main()
