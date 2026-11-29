"""
Convierte el ONNX del modelo congelado (scripts/exportar_onnx.py) a media precisión (fp16)
para WebGPU en el teléfono: la mitad de tamaño y de memoria. No es reentrenar: son los mismos
pesos redondeados a 16 bits, y la diferencia se mide en el teléfono con el botón "Verificar"
de app/nucleo (frente a PyTorch fp32).

- Entrada y salidas siguen en float32 (keep_io_types): la app no cambia.
- Pesos y activaciones en fp16, salvo los operadores de la lista de bloqueo por defecto de
  onnxconverter-common (quedan en fp32 con Cast alrededor).

Escribe outputs/movil/<nombre>_fp16.onnx y su .json de metadatos.

Uso:
    .venv-train/bin/python scripts/convertir_fp16.py [--onnx outputs/movil/pvtv2_384_s43.onnx]
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import onnx
import onnxconverter_common
from onnxconverter_common import float16

RAIZ = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=RAIZ / "outputs" / "movil" / "pvtv2_384_s43.onnx")
    args = ap.parse_args()

    modelo = onnx.load(str(args.onnx))
    meta = {p.key: p.value for p in modelo.metadata_props}
    fp16 = float16.convert_float_to_float16(modelo, keep_io_types=True)
    # keep_io_types no alcanzó a todas las salidas (logits_seg quedaba en fp16): Cast final a float32
    for salida in fp16.graph.output:
        if salida.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            interno = f"{salida.name}_fp16"
            for nodo in fp16.graph.node:
                nodo.output[:] = [interno if o == salida.name else o for o in nodo.output]
                nodo.input[:] = [interno if i == salida.name else i for i in nodo.input]
            fp16.graph.node.append(onnx.helper.make_node("Cast", [interno], [salida.name], to=onnx.TensorProto.FLOAT,
                                                         name=f"cast_salida_{salida.name}"))
            salida.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    onnx.checker.check_model(fp16)
    fp16.metadata_props.clear()
    for k, v in {**meta, "precision": "fp16 (pesos y activaciones; entrada y salidas float32)",
                 "origen_fp32_md5": hashlib.md5(args.onnx.read_bytes()).hexdigest(),
                 "onnxconverter_common": onnxconverter_common.__version__}.items():
        fp16.metadata_props.add(key=k, value=v)
    ruta = args.onnx.with_name(f"{args.onnx.stem}_fp16.onnx")
    onnx.save(fp16, str(ruta))

    meta_json = json.loads(args.onnx.with_suffix(".json").read_text(encoding="utf-8"))
    meta_json.update({
        "precision": "fp16 (pesos y activaciones; entrada y salidas float32)",
        "origen_fp32": args.onnx.name,
        "onnx_md5": hashlib.md5(ruta.read_bytes()).hexdigest(),
        "onnx_mb": round(ruta.stat().st_size / 2**20, 1),
        "onnxconverter_common": onnxconverter_common.__version__,
    })
    ruta.with_suffix(".json").write_text(json.dumps(meta_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tipos = Counter(n.op_type for n in fp16.graph.node)
    print(f"{ruta} ({meta_json['onnx_mb']} MB); Cast agregados: {tipos['Cast']}")


if __name__ == "__main__":
    main()
