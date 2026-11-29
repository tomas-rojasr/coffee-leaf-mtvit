"""
Exporta SAM 2.1 (el mismo modelo que usa src/predecir.py con --sam) a ONNX para ejecutarlo en
el navegador del teléfono (project_context/PLAN_SAM_MOVIL.md). No cambia el método: separa en
dos grafos lo que hace SAM2ImagePredictor (sam2==1.1.0), que es lo que llama el generador
automático (SAM2AutomaticMaskGenerator):

1. <nombre>_codificador.onnx = set_image() sin el redimensionado:
   - entrada "imagen": float32 (1, 3, 1024, 1024), RGB en [0, 1], ya redimensionada a
     1024x1024 sin conservar la proporción (ToTensor + Resize de SAM2Transforms; como la
     imagen de trabajo tiene el lado mayor <= 1024, siempre es una ampliación bilineal, y la
     hace la app);
   - dentro del grafo: Normalize(media, desviación de ImageNet), forward_image,
     _prepare_backbone_features y la suma de no_mem_embed (directly_add_no_mem_embed);
   - salidas: "image_embed" (1, 256, 64, 64), "high_res_feats_0" (1, 32, 256, 256),
     "high_res_feats_1" (1, 64, 128, 128) y las tres proyecciones de la imagen de la primera
     capa del decodificador, que son iguales para todos los puntos: "capa1_k" y "capa1_v"
     (atención de los tokens a la imagen) y "capa1_q" (atención de la imagen a los tokens),
     cada una (1, 4096, 128).
2. <nombre>_decodificador.onnx = _predict() con un punto de primer plano por prompt y
   multimask_output=True, sin postprocess_masks:
   - entradas: las salidas del codificador y "puntos" float32 (B, 1, 2), en coordenadas de
     la entrada de 1024 (transform_coords ya aplicado). B es dinámico: cada punto es
     independiente, así que el lote solo cambia memoria y tiempo;
   - es el mismo cálculo de sam_mask_decoder (DecodificadorCompartido), reordenado para no
     repetir por cada punto lo que solo depende de la imagen: el original repite la imagen
     B veces (repeat_image) y vuelve a proyectarla en la primera capa; aquí esas
     proyecciones llegan hechas desde el codificador (unas 23 % menos operaciones por punto).
     Las diferencias son de redondeo y se miden en scripts/verificar_sam_onnx.py;
   - dentro del grafo: sam_prompt_encoder (etiqueta 1 y el punto de relleno de SAM) y
     sam_mask_decoder (repeat_image, high_res_features);
   - salidas: "low_res_masks" (B, 3, 256, 256), logits SIN recortar (postprocess_masks los
     amplía antes del clamp), y "iou_predictions" (B, 3).

Fuera de los grafos quedan (en la app): la imagen de trabajo (cv2 INTER_AREA), la ampliación
a 1024, la rejilla de puntos, la ampliación bilineal de cada máscara al tamaño de trabajo, los
filtros por IoU y estabilidad, las cajas y el NMS.

Uso:
    .venv-train/bin/python scripts/exportar_sam_onnx.py [--modelo facebook/sam2.1-hiera-small] [--opset 18]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import onnx
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from predecir import SAM_MODELO  # noqa: E402

MEDIA = (0.485, 0.456, 0.406)  # SAM2Transforms
DESVIACION = (0.229, 0.224, 0.225)
TAMANOS = [(256, 256), (128, 128), (64, 64)]  # SAM2ImagePredictor._bb_feat_sizes


def capa1_imagen(sam, image_embed):
    """Lo que la primera capa del decodificador calcula solo con la imagen (igual para todos los
    puntos): keys = image_embed + no_mask_embed (los dense_prompt_embeddings sin máscara) en
    forma (1, N, C), y sus proyecciones k y v (tokens -> imagen) y q (imagen -> tokens)."""
    pe = sam.sam_prompt_encoder
    capa = sam.sam_mask_decoder.transformer.layers[0]
    src = image_embed + pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
    keys = src.flatten(2).permute(0, 2, 1)
    key_pe = pe.get_dense_pe().flatten(2).permute(0, 2, 1)
    k = keys + key_pe
    return (keys, capa.cross_attn_token_to_image.k_proj(k), capa.cross_attn_token_to_image.v_proj(keys),
            capa.cross_attn_image_to_token.q_proj(k))


class Codificador(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam
        self.register_buffer("media", torch.tensor(MEDIA).view(1, 3, 1, 1))
        self.register_buffer("desviacion", torch.tensor(DESVIACION).view(1, 3, 1, 1))

    def forward(self, imagen):
        salida = self.sam.forward_image((imagen - self.media) / self.desviacion)
        _, vision_feats, _, _ = self.sam._prepare_backbone_features(salida)
        vision_feats[-1] = vision_feats[-1] + self.sam.no_mem_embed
        feats = [f.permute(1, 2, 0).reshape(1, -1, *t) for f, t in zip(vision_feats[::-1], TAMANOS[::-1])][::-1]
        _, k1, v1, q1 = capa1_imagen(self.sam, feats[-1])
        return feats[-1], feats[0], feats[1], k1, v1, q1


class Decodificador(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, image_embed, high_res_feats_0, high_res_feats_1, puntos):
        etiquetas = torch.ones(puntos.shape[:2], dtype=torch.int32, device=puntos.device)
        dispersos, densos = self.sam.sam_prompt_encoder(points=(puntos, etiquetas), boxes=None, masks=None)
        low_res, iou, _, _ = self.sam.sam_mask_decoder(
            image_embeddings=image_embed,
            image_pe=self.sam.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=dispersos,
            dense_prompt_embeddings=densos,
            multimask_output=True,
            repeat_image=True,
            high_res_features=[high_res_feats_0, high_res_feats_1],
        )
        return low_res, iou


def atencion(att, q, k, v):
    """Attention.forward de sam2 con las proyecciones ya hechas (q, k, v en dimensión interna):
    separar cabezas, atención y out_proj. q puede tener lote 1 y k, v lote B (o al revés)."""
    q, k, v = (att._separate_heads(x, att.num_heads) for x in (q, k, v))
    escala = 1 / math.sqrt(q.shape[-1])
    pesos = torch.softmax((q @ k.transpose(-2, -1)) * escala, dim=-1)
    return att.out_proj(att._recombine_heads(pesos @ v))


class DecodificadorCompartido(nn.Module):
    """sam_prompt_encoder + sam_mask_decoder (multimask) para B puntos, sin repetir la imagen:
    la primera capa usa las proyecciones de la imagen hechas una vez (capa1_imagen). El resto
    (desde la actualización de la imagen en la primera capa) es por punto, como el original."""

    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, image_embed, high_res_feats_0, high_res_feats_1, capa1_k, capa1_v, capa1_q, puntos):
        pe = self.sam.sam_prompt_encoder
        md = self.sam.sam_mask_decoder
        tr = md.transformer
        etiquetas = torch.ones(puntos.shape[:2], dtype=torch.int32, device=puntos.device)
        dispersos = pe._embed_points(puntos, etiquetas, pad=True)
        b = dispersos.shape[0]
        salida = torch.cat([md.obj_score_token.weight, md.iou_token.weight, md.mask_tokens.weight], dim=0)
        tokens = torch.cat((salida.unsqueeze(0).expand(b, -1, -1), dispersos), dim=1)
        src = image_embed + pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
        keys0 = src.flatten(2).permute(0, 2, 1)
        key_pe = pe.get_dense_pe().flatten(2).permute(0, 2, 1)

        # Primera capa (skip_first_layer_pe), con las proyecciones de la imagen ya hechas
        c0 = tr.layers[0]
        queries = c0.norm1(c0.self_attn(q=tokens, k=tokens, v=tokens))
        a = c0.cross_attn_token_to_image
        queries = c0.norm2(queries + atencion(a, a.q_proj(queries + tokens), capa1_k, capa1_v))
        queries = c0.norm3(queries + c0.mlp(queries))
        a = c0.cross_attn_image_to_token
        q = queries + tokens
        keys = c0.norm4(keys0 + atencion(a, capa1_q, a.k_proj(q), a.v_proj(queries)))
        # Resto del transformer, igual que TwoWayTransformer.forward
        for capa in tr.layers[1:]:
            queries, keys = capa(queries=queries, keys=keys, query_pe=tokens, key_pe=key_pe)
        attn_out = tr.final_attn_token_to_image(q=queries + tokens, k=keys + key_pe, v=keys)
        hs = tr.norm_final_attn(queries + attn_out)

        # Resto de MaskDecoder.predict_masks y forward (multimask: máscaras 1..3)
        iou_token_out = hs[:, 1, :]
        mask_tokens_out = hs[:, 2:2 + md.num_mask_tokens, :]
        src = keys.transpose(1, 2).reshape(b, -1, 64, 64)
        dc1, ln1, act1, dc2, act2 = md.output_upscaling
        up = act1(ln1(dc1(src) + high_res_feats_1))
        up = act2(dc2(up) + high_res_feats_0)
        hyper = torch.stack([md.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
                             for i in range(md.num_mask_tokens)], dim=1)
        _, c, h, w = up.shape
        masks = (hyper @ up.reshape(b, c, h * w)).reshape(b, -1, h, w)
        iou = md.iou_prediction_head(iou_token_out)
        return masks[:, 1:], iou[:, 1:]


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def guardar(modulo, args_ejemplo, ruta, entradas, salidas, dinamicos, opset, meta):
    with torch.no_grad():
        programa = torch.onnx.export(modulo, args_ejemplo, dynamo=True, opset_version=opset,
                                     input_names=entradas, output_names=salidas, dynamic_shapes=dinamicos,
                                     external_data=False, optimize=True, verify=False)
    programa.save(str(ruta), external_data=False)
    m = onnx.load(str(ruta))
    onnx.checker.check_model(m)
    m.metadata_props.clear()
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
    onnx.save(m, str(ruta))
    meta = {**meta, "onnx_md5": md5(ruta), "onnx_mb": round(ruta.stat().st_size / 2**20, 1)}
    ruta.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"{ruta} ({meta['onnx_mb']} MB, opset {opset}); operadores ({len(ops)}): {', '.join(ops)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=SAM_MODELO)
    ap.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "movil")
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()

    import sam2
    from sam2.build_sam import build_sam2_hf
    sam = build_sam2_hf(args.modelo, device="cpu").eval()
    nombre = args.modelo.split("/")[-1].replace("-", "_")  # sam2.1_hiera_small
    args.salida.mkdir(parents=True, exist_ok=True)
    comun = {"modelo": args.modelo, "sam2": getattr(sam2, "__version__", "1.1.0"), "opset": args.opset,
             "torch": torch.__version__, "onnx": onnx.__version__}

    cod = Codificador(sam).eval()
    imagen = torch.rand(1, 3, 1024, 1024)
    with torch.no_grad():
        salidas_cod = cod(imagen)
    nombres_cod = ["image_embed", "high_res_feats_0", "high_res_feats_1", "capa1_k", "capa1_v", "capa1_q"]
    guardar(cod, (imagen,), args.salida / f"{nombre}_codificador.onnx", ["imagen"], nombres_cod, None, args.opset, {
        **comun, "parte": "codificador de imagen (SAM2ImagePredictor.set_image sin Resize) + proyecciones de la imagen "
                          "de la primera capa del decodificador",
        "parametros_M": round(sum(p.numel() for p in sam.image_encoder.parameters()) / 1e6, 2),
        "entrada": "imagen float32 (1,3,1024,1024) RGB en [0,1], ampliada a 1024x1024 sin conservar proporcion",
        "normalizacion_en_grafo": {"media": MEDIA, "desviacion": DESVIACION},
        "salidas": {k: list(v.shape) for k, v in zip(nombres_cod, salidas_cod)}})

    dec = DecodificadorCompartido(sam).eval()
    puntos = torch.rand(4, 1, 2) * 1024
    lote = torch.export.Dim("lote", min=1, max=1024)
    guardar(dec, (*salidas_cod, puntos), args.salida / f"{nombre}_decodificador.onnx", [*nombres_cod, "puntos"],
            ["low_res_masks", "iou_predictions"], {**{k: None for k in nombres_cod}, "puntos": {0: lote}},
            args.opset, {
                **comun, "parte": "codificador de prompts + decodificador de mascaras (SAM2ImagePredictor._predict, "
                                  "multimask), sin repetir la imagen por punto (DecodificadorCompartido)",
                "parametros_M": round((sum(p.numel() for p in sam.sam_mask_decoder.parameters())
                                       + sum(p.numel() for p in sam.sam_prompt_encoder.parameters())) / 1e6, 2),
                "entrada": "salidas del codificador + puntos float32 (B,1,2) en coordenadas de la entrada de 1024 (etiqueta 1)",
                "salidas": {"low_res_masks": "(B,3,256,256) logits sin clamp", "iou_predictions": "(B,3)"}})

if __name__ == "__main__":
    main()
