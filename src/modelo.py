"""
Modelo multitarea: backbone Vision Transformer preentrenado (timm) compartido +
cabeza de clasificacion + cabeza de segmentacion. La arquitectura es la misma
para los 4 backbones; solo cambia el extractor de caracteristicas.

- Swin y PVTv2 son jerarquicos: entregan 4 niveles a 1/4, 1/8, 1/16 y 1/32.
- ViT y DeiT son planos (todo a 1/16): se toman las salidas de los bloques 3, 6,
  9 y 12 y un adaptador las lleva a esas mismas 4 escalas (estilo ViTDet/DPT),
  para que la cabeza de segmentacion reciba lo mismo en los 4 casos.
- Segmentacion: cabeza tipo SegFormer (proyeccion 1x1 de cada nivel, se
  reescalan a 1/4, se concatenan y fusionan) y se interpola al tamano de entrada.
- Clasificacion: promedio global del ultimo nivel + LayerNorm + lineal.
"""
import timm
import torch
import torch.nn.functional as F
from torch import nn

BACKBONES = {
    # nombre corto -> (modelo timm, indices de los niveles a extraer, es_plano)
    "vit": ("vit_small_patch16_224", (2, 5, 8, 11), True),
    "deit": ("deit_small_patch16_224", (2, 5, 8, 11), True),
    "swin": ("swin_tiny_patch4_window7_224", (0, 1, 2, 3), False),
    "pvtv2": ("pvt_v2_b2", (0, 1, 2, 3), False),
}


class AdaptadorPiramide(nn.Module):
    """Lleva 4 mapas a 1/16 (ViT plano) a escalas 1/4, 1/8, 1/16 y 1/32."""

    def __init__(self, dim: int):
        super().__init__()
        self.niveles = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(dim, dim // 2, 2, 2), nn.GELU(), nn.ConvTranspose2d(dim // 2, dim // 4, 2, 2)),
            nn.ConvTranspose2d(dim, dim // 2, 2, 2),
            nn.Identity(),
            nn.MaxPool2d(2),
        ])
        self.canales = [dim // 4, dim // 2, dim, dim]

    def forward(self, feats):
        return [nivel(f) for nivel, f in zip(self.niveles, feats)]


class CabezaSegmentacion(nn.Module):
    def __init__(self, canales_in, n_clases: int, dim: int = 256):
        super().__init__()
        self.proyecciones = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in canales_in])
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * len(canales_in), dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout2d(0.1)
        self.salida = nn.Conv2d(dim, n_clases, 1)

    def forward(self, feats):
        tam = feats[0].shape[-2:]
        x = [F.interpolate(p(f), size=tam, mode="bilinear", align_corners=False)
             for p, f in zip(self.proyecciones, feats)]
        return self.salida(self.dropout(self.fusion(torch.cat(x, dim=1))))


class CabezaClasificacion(nn.Module):
    def __init__(self, canales: int, n_clases: int, dropout: float = 0.1):
        super().__init__()
        self.norma = nn.LayerNorm(canales)
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(canales, n_clases)

    def forward(self, f):
        return self.salida(self.dropout(self.norma(f.mean(dim=(2, 3)))))


class ModeloMultitarea(nn.Module):
    def __init__(self, backbone: str, n_clases: int, n_clases_mascara: int, img_size: int, preentrenado: bool = True):
        super().__init__()
        nombre_timm, indices, self.es_plano = BACKBONES[backbone]
        kwargs = dict(pretrained=preentrenado, features_only=True, out_indices=indices)
        try:
            self.backbone = timm.create_model(nombre_timm, img_size=img_size, **kwargs)
        except TypeError:  # PVTv2 acepta cualquier resolucion y no recibe img_size
            self.backbone = timm.create_model(nombre_timm, **kwargs)
        self.canales_backbone = self.backbone.feature_info.channels()
        cfg = self.backbone.pretrained_cfg
        self.media, self.desviacion = tuple(cfg["mean"]), tuple(cfg["std"])

        if self.es_plano:
            self.adaptador = AdaptadorPiramide(self.canales_backbone[-1])
            canales_seg = self.adaptador.canales
        else:
            self.adaptador = None
            canales_seg = self.canales_backbone
        self.cabeza_seg = CabezaSegmentacion(canales_seg, n_clases_mascara)
        self.cabeza_clf = CabezaClasificacion(self.canales_backbone[-1], n_clases)

    def caracteristicas(self, x):
        feats = self.backbone(x)
        # Swin entrega NHWC; se normaliza todo a NCHW
        return [f.permute(0, 3, 1, 2).contiguous() if f.shape[1] != c and f.shape[-1] == c else f
                for f, c in zip(feats, self.canales_backbone)]

    def forward(self, x):
        feats = self.caracteristicas(x)
        logits_clf = self.cabeza_clf(feats[-1])
        piramide = self.adaptador(feats) if self.adaptador is not None else feats
        logits_seg = F.interpolate(self.cabeza_seg(piramide), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits_clf, logits_seg
