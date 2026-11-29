"""
Entrena el modelo multitarea con una configuracion (configs/*.yaml) y evalua en
validacion cada epoca. Early stopping sobre el Score de validacion.

Perdida = peso_clf * CE(clasificacion) + peso_seg * (CE(segmentacion) + peso_dice * Dice(segmentacion)).
Optimizador AdamW; el backbone (preentrenado) usa `lr` y las cabezas (desde
cero) `lr * mult_lr_cabezas`; warmup lineal y luego decaimiento coseno.

Salida en <salida>/<nombre>/: config.yaml, metricas.csv (una fila por epoca),
resumen.json (mejor epoca) y mejor.pt si guardar_checkpoint.

Uso:
    python src/entrenar.py --config configs/base.yaml --set backbone=swin lr=5e-5
"""
import argparse
import csv
import json
import math
import random
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from datos import CLASES, CLASES_MASCARA, HojasCafe, cargar_registros, por_split, subconjunto_estratificado, transformaciones
from metricas import Acumulador
from modelo import ModeloMultitarea

RAIZ = Path(__file__).resolve().parent.parent


def fijar_semilla(semilla: int):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def iniciar_worker(semilla: int, worker_id: int):
    # Funcion de modulo (no lambda): desde Python 3.14 Linux crea los workers del
    # DataLoader con forkserver, que solo acepta funciones serializables.
    np.random.seed(semilla + worker_id)


def perdida_dice(logits, objetivo):
    probs = logits.softmax(1)
    onehot = F.one_hot(objetivo, logits.shape[1]).permute(0, 3, 1, 2).to(probs.dtype)
    inter = (probs * onehot).sum(dim=(0, 2, 3))
    total = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    return 1 - ((2 * inter + 1) / (total + 1)).mean()


def cargar_config(ruta, overrides=()):
    cfg = yaml.safe_load(Path(ruta).read_text(encoding="utf-8"))
    for o in overrides:
        clave, valor = o.split("=", 1)
        if clave not in cfg:
            raise KeyError(f"clave desconocida en --set: {clave}")
        cfg[clave] = yaml.safe_load(valor)
    return cfg


def evaluar(modelo, loader, dispositivo, amp, max_lotes=None):
    modelo.eval()
    acc = Acumulador()
    with torch.no_grad():
        for i, (x, m, c) in enumerate(loader):
            if max_lotes and i >= max_lotes:
                break
            x, m, c = x.to(dispositivo, non_blocking=True), m.to(dispositivo), c.to(dispositivo)
            with torch.autocast(dispositivo.type, dtype=torch.float16, enabled=amp):
                logits_clf, logits_seg = modelo(x)
            acc.agregar(logits_clf.float(), logits_seg.float(), m, c)
    return acc.resultados()


def entrenar(cfg: dict) -> dict:
    fijar_semilla(cfg["semilla"])
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and dispositivo.type == "cuda"

    nombre = cfg["nombre"] or f"{cfg['backbone']}_{cfg['img_size']}_{datetime.now():%Y%m%d_%H%M%S}"
    dir_salida = RAIZ / cfg["salida"] / nombre
    dir_salida.mkdir(parents=True, exist_ok=True)
    (dir_salida / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    modelo = ModeloMultitarea(cfg["backbone"], len(CLASES), len(CLASES_MASCARA), cfg["img_size"], cfg["preentrenado"]).to(dispositivo)

    registros = cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"])
    train = por_split(registros, "train")
    if cfg["fraccion_train"] < 1:
        train = subconjunto_estratificado(train, cfg["fraccion_train"], cfg["semilla_subconjunto"])
    val = por_split(registros, "val")
    t_train = transformaciones(cfg["img_size"], True, modelo.media, modelo.desviacion)
    t_val = transformaciones(cfg["img_size"], False, modelo.media, modelo.desviacion)
    generador = torch.Generator().manual_seed(cfg["semilla"])
    comun = dict(num_workers=cfg["num_workers"], pin_memory=dispositivo.type == "cuda",
                 persistent_workers=cfg["num_workers"] > 0)
    loader_train = DataLoader(HojasCafe(train, t_train, cfg["img_size"]), batch_size=cfg["batch_size"],
                              shuffle=True, drop_last=True, generator=generador,
                              worker_init_fn=partial(iniciar_worker, cfg["semilla"]), **comun)
    loader_val = DataLoader(HojasCafe(val, t_val, cfg["img_size"]), batch_size=cfg["batch_size"], shuffle=False, **comun)

    params_backbone = list(modelo.backbone.parameters())
    ids_backbone = {id(p) for p in params_backbone}
    params_cabezas = [p for p in modelo.parameters() if id(p) not in ids_backbone]
    optimizador = torch.optim.AdamW([
        {"params": params_backbone, "lr": cfg["lr"]},
        {"params": params_cabezas, "lr": cfg["lr"] * cfg["mult_lr_cabezas"]},
    ], weight_decay=cfg["weight_decay"])
    lotes_por_epoca = min(len(loader_train), cfg["max_lotes"] or len(loader_train))
    pasos_totales = cfg["epocas"] * lotes_por_epoca
    pasos_warmup = cfg["epocas_warmup"] * lotes_por_epoca

    def factor_lr(paso):
        if paso < pasos_warmup:
            return (paso + 1) / pasos_warmup
        progreso = (paso - pasos_warmup) / max(1, pasos_totales - pasos_warmup)
        return 0.5 * (1 + math.cos(math.pi * progreso))

    planificador = torch.optim.lr_scheduler.LambdaLR(optimizador, factor_lr)
    escalador = torch.amp.GradScaler(enabled=amp)

    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"[{nombre}] {cfg['backbone']} {cfg['img_size']}px | {n_params / 1e6:.1f}M params | "
          f"train {len(train)} val {len(val)} | {dispositivo}{' amp' if amp else ''}", flush=True)

    mejor, mejor_epoca, sin_mejora, filas = None, 0, 0, []
    t0 = time.time()
    for epoca in range(1, cfg["epocas"] + 1):
        modelo.train()
        suma = {"total": 0.0, "clf": 0.0, "seg": 0.0}
        for i, (x, m, c) in enumerate(loader_train):
            if i >= lotes_por_epoca:
                break
            x, m, c = x.to(dispositivo, non_blocking=True), m.to(dispositivo), c.to(dispositivo)
            with torch.autocast(dispositivo.type, dtype=torch.float16, enabled=amp):
                logits_clf, logits_seg = modelo(x)
            perdida_clf = F.cross_entropy(logits_clf.float(), c)
            perdida_seg = F.cross_entropy(logits_seg.float(), m) + cfg["peso_dice"] * perdida_dice(logits_seg.float(), m)
            perdida = cfg["peso_clf"] * perdida_clf + cfg["peso_seg"] * perdida_seg
            optimizador.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.step(optimizador)
            escalador.update()
            planificador.step()
            suma["total"] += perdida.item()
            suma["clf"] += perdida_clf.item()
            suma["seg"] += perdida_seg.item()

        r = evaluar(modelo, loader_val, dispositivo, amp, cfg["max_lotes"])
        fila = {"epoca": epoca, **{f"perdida_{k}": v / lotes_por_epoca for k, v in suma.items()},
                "lr": optimizador.param_groups[0]["lr"], "segundos": round(time.time() - t0, 1),
                **{f"val_{k}": v for k, v in r.items()}}
        filas.append(fila)
        with (dir_salida / "metricas.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fila))
            writer.writeheader()
            writer.writerows(filas)
        print(f"  epoca {epoca:3d} | perdida {fila['perdida_total']:.4f} | val score {r['score']:.4f} "
              f"F1 {r['f1_macro']:.4f} mIoU-les {r['miou_lesiones']:.4f} MAE-sev {r['mae_severidad']:.2f} "
              f"| {fila['segundos']:.0f}s", flush=True)

        if mejor is None or r["score"] > mejor["score"]:
            mejor, mejor_epoca, sin_mejora = r, epoca, 0
            if cfg["guardar_checkpoint"]:
                torch.save({"modelo": modelo.state_dict(), "config": cfg, "epoca": epoca, "val": r}, dir_salida / "mejor.pt")
        else:
            sin_mejora += 1
            if sin_mejora >= cfg["paciencia"]:
                print(f"  early stopping: {cfg['paciencia']} epocas sin mejora", flush=True)
                break

    resumen = {"nombre": nombre, "mejor_epoca": mejor_epoca, "epocas_corridas": epoca,
               "segundos": round(time.time() - t0, 1), "parametros": n_params,
               "config": cfg, **{f"val_{k}": v for k, v in mejor.items()}}
    (dir_salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{nombre}] mejor epoca {mejor_epoca}: score {mejor['score']:.4f}", flush=True)
    return resumen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(RAIZ / "configs" / "base.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR")
    args = ap.parse_args()
    entrenar(cargar_config(args.config, args.set))


if __name__ == "__main__":
    main()
