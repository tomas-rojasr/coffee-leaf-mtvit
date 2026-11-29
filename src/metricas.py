"""
Metricas de clasificacion, segmentacion y severidad, acumuladas sobre un split
completo (matrices de confusion globales, no promedio de promedios por lote).

- Clasificacion: accuracy, F1 macro y F1 por clase.
- Segmentacion: IoU y Dice por clase de mascara; mIoU de lesiones (clases 2-5,
  sin fondo ni hoja) y mIoU sin fondo (1-5); IoU con 3 clases fondo/hoja/lesion
  para comparar con la tesis anterior.
- Severidad por imagen = pixeles de lesion / (pixeles de hoja + lesion) * 100,
  calculada igual sobre la mascara predicha y la real: MAE, MAE por clase y
  correlacion de Pearson.
- Score de seleccion = 0.5 * F1 macro + 0.5 * mIoU de lesiones (la tesis anterior
  usaba el IoU promedio con fondo, que satura y no distingue modelos).
"""
import numpy as np
import torch

from datos import CLASES, CLASES_LESION, CLASES_MASCARA

# fondo -> fondo, hoja -> hoja, cualquier enfermedad -> lesion
_A_3_CLASES = np.array([0, 1, 2, 2, 2, 2])


def severidad(mascara: torch.Tensor) -> torch.Tensor:
    """mascara (B, H, W) con ids de CLASES_MASCARA -> severidad % por imagen (B,)."""
    lesion = (mascara >= CLASES_LESION[0]).sum(dim=(1, 2)).float()
    hoja = (mascara == 1).sum(dim=(1, 2)).float() + lesion
    return torch.where(hoja > 0, 100 * lesion / hoja.clamp(min=1), torch.zeros_like(hoja))


def _iou_dice(conf: np.ndarray):
    tp = np.diag(conf).astype(float)
    fp, fn = conf.sum(0) - tp, conf.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        dice = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return iou, dice


class Acumulador:
    def __init__(self):
        n, m = len(CLASES), len(CLASES_MASCARA)
        self.conf_clf = np.zeros((n, n), np.int64)
        self.conf_seg = np.zeros((m, m), np.int64)
        self.sev_pred, self.sev_real, self.clases = [], [], []

    @torch.no_grad()
    def agregar(self, logits_clf, logits_seg, mascara, clase):
        pred_clf = logits_clf.argmax(1).cpu().numpy()
        np.add.at(self.conf_clf, (clase.cpu().numpy(), pred_clf), 1)

        pred_seg = logits_seg.argmax(1)
        m = len(CLASES_MASCARA)
        idx = (mascara * m + pred_seg).flatten()
        self.conf_seg += torch.bincount(idx, minlength=m * m).reshape(m, m).cpu().numpy()

        self.sev_pred += severidad(pred_seg).cpu().tolist()
        self.sev_real += severidad(mascara).cpu().tolist()
        self.clases += clase.cpu().tolist()

    def resultados(self) -> dict:
        tp = np.diag(self.conf_clf).astype(float)
        precision = tp / np.maximum(self.conf_clf.sum(0), 1)
        recall = tp / np.maximum(self.conf_clf.sum(1), 1)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)

        iou, dice = _iou_dice(self.conf_seg)
        conf3 = np.zeros((3, 3), np.int64)
        np.add.at(conf3, (_A_3_CLASES[:, None], _A_3_CLASES[None, :]), self.conf_seg)
        iou3, _ = _iou_dice(conf3)

        sev_p, sev_r = np.array(self.sev_pred), np.array(self.sev_real)
        clases = np.array(self.clases)
        err = np.abs(sev_p - sev_r)
        r = {
            "accuracy": tp.sum() / max(self.conf_clf.sum(), 1),
            "f1_macro": float(f1.mean()),
            "miou_lesiones": float(np.nanmean(iou[CLASES_LESION])),
            "miou_sin_fondo": float(np.nanmean(iou[1:])),
            "mdice_lesiones": float(np.nanmean(dice[CLASES_LESION])),
            "iou_lesion_3clases": float(iou3[2]),
            "miou_3clases": float(np.nanmean(iou3)),
            "mae_severidad": float(err.mean()) if len(err) else float("nan"),
            "pearson_severidad": float(np.corrcoef(sev_p, sev_r)[0, 1]) if len(err) > 1 and sev_p.std() > 0 else float("nan"),
        }
        r["score"] = 0.5 * r["f1_macro"] + 0.5 * r["miou_lesiones"]
        for i, c in enumerate(CLASES):
            r[f"f1_{c}"] = float(f1[i])
            r[f"mae_severidad_{c}"] = float(err[clases == i].mean()) if (clases == i).any() else float("nan")
        for i, c in enumerate(CLASES_MASCARA):
            r[f"iou_{c}"] = float(iou[i])
            r[f"dice_{c}"] = float(dice[i])
        return r
