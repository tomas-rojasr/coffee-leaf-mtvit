"""
Primer comando en una maquina nueva: verifica que todo este listo para entrenar
y mide cuanto cuesta cada backbone, para decidir la resolucion (224 o 384).

1. Entorno: Python, torch, CUDA, GPU y memoria.
2. Datos: export de Roboflow con parches aplicados, 5,000 imagenes cruzadas con
   data/pool_final.csv, y velocidad de carga con los workers configurados.
3. Por backbone x resolucion: memoria maxima y segundos por paso de
   entrenamiento (batch 16, precision mixta), y estimacion del tiempo del random
   search completo (etapa1 + etapa2 + final con 3 semillas).

No entrena nada ni escribe en outputs/. Uso:
    python src/verificar_entorno.py [--tamanos 224 384] [--num-workers 8]
"""
import argparse
import platform
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from busqueda import ETAPAS, FRACCION_SUBCONJUNTO, N_CONFIGS, SEMILLAS_FINAL
from datos import CLASES, CLASES_MASCARA, HojasCafe, cargar_registros, por_split, transformaciones
from entrenar import RAIZ, cargar_config
from modelo import BACKBONES, ModeloMultitarea

N_TRAIN, N_VAL = 3500, 750
EPOCAS_FINAL_ESTIMADAS = 40  # el early stopping suele cortar mucho antes de 100


def medir_modelo(backbone, img_size, batch, dispositivo, pasos=8):
    modelo = ModeloMultitarea(backbone, len(CLASES), len(CLASES_MASCARA), img_size, preentrenado=True).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-4)
    amp = dispositivo.type == "cuda"
    escalador = torch.amp.GradScaler(enabled=amp)
    x = torch.randn(batch, 3, img_size, img_size, device=dispositivo)
    m = torch.randint(0, len(CLASES_MASCARA), (batch, img_size, img_size), device=dispositivo)
    c = torch.randint(0, len(CLASES), (batch,), device=dispositivo)
    if amp:
        torch.cuda.reset_peak_memory_stats()
    tiempos = []
    for i in range(pasos + 2):
        t = time.time()
        with torch.autocast(dispositivo.type, dtype=torch.float16, enabled=amp):
            lc, ls = modelo(x)
        perdida = F.cross_entropy(lc.float(), c) + F.cross_entropy(ls.float(), m)
        opt.zero_grad(set_to_none=True)
        escalador.scale(perdida).backward()
        escalador.step(opt)
        escalador.update()
        if amp:
            torch.cuda.synchronize()
        if i >= 2:  # los 2 primeros pasos calientan
            tiempos.append(time.time() - t)
    memoria = torch.cuda.max_memory_allocated() / 2**30 if amp else float("nan")
    del modelo, opt
    if amp:
        torch.cuda.empty_cache()
    return sum(tiempos) / len(tiempos), memoria


def horas_busqueda(seg_paso, batch, imgs_por_seg):
    """Estimacion gruesa: entrenamiento al ritmo del mas lento (GPU o carga de datos)."""
    def epoca(n_train):
        entrenar = max(n_train / batch * seg_paso, n_train / imgs_por_seg)
        validar = max(N_VAL / batch * seg_paso / 3, N_VAL / imgs_por_seg)  # sin backward ~1/3
        return entrenar + validar
    sub = N_TRAIN * FRACCION_SUBCONJUNTO
    total = (N_CONFIGS * ETAPAS["etapa1"]["epocas"] * epoca(sub)
             + 3 * ETAPAS["etapa2"]["epocas"] * epoca(sub)
             + len(SEMILLAS_FINAL) * EPOCAS_FINAL_ESTIMADAS * epoca(N_TRAIN))
    return total / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tamanos", nargs="*", type=int, default=[224, 384])
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    cfg = cargar_config(RAIZ / "configs" / "base.yaml")
    workers = cfg["num_workers"] if args.num_workers is None else args.num_workers

    print("== 1. Entorno ==")
    print(f"  Python {sys.version.split()[0]} | {platform.system()} | torch {torch.__version__}")
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dispositivo.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"  GPU: {p.name} | {p.total_memory / 2**30:.1f} GB | CUDA {torch.version.cuda}")
    else:
        print("  AVISO: no hay GPU CUDA. Se puede verificar, pero no conviene entrenar asi.")

    print("== 2. Datos ==")
    registros = cargar_registros(RAIZ, cfg["export_dir"], cfg["manifest"], cfg["parches_dir"])
    conteo = {s: len(por_split(registros, s)) for s in ("train", "val", "test")}
    print(f"  {len(registros)} imagenes cruzadas con el manifest: {conteo}")
    assert len(registros) == 5000 and conteo == {"train": N_TRAIN, "val": N_VAL, "test": 750}, "datos incompletos"
    t = transformaciones(max(args.tamanos), True, (0.5,) * 3, (0.5,) * 3)
    loader = DataLoader(HojasCafe(por_split(registros, "train")[:320], t, max(args.tamanos)),
                        batch_size=16, num_workers=workers)
    inicio = time.time()
    for _ in loader:
        pass
    imgs_por_seg = 320 / (time.time() - inicio)
    print(f"  carga de datos a {max(args.tamanos)}px con {workers} workers: {imgs_por_seg:.0f} imagenes/s")

    print(f"== 3. Costo por backbone (batch {args.batch}, precision mixta) ==")
    print(f"  {'backbone':8s} {'px':>4s} {'s/paso':>7s} {'memoria':>8s} {'busqueda completa':>18s}")
    for img_size in args.tamanos:
        total = 0.0
        for b in BACKBONES:
            try:
                seg, mem = medir_modelo(b, img_size, args.batch, dispositivo)
                h = horas_busqueda(seg, args.batch, imgs_por_seg)
                total += h
                memoria = f"{mem:6.1f}GB" if mem == mem else "     n/d"
                print(f"  {b:8s} {img_size:4d} {seg:7.3f} {memoria} {h:15.1f} h")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  {b:8s} {img_size:4d}  NO CABE con batch {args.batch} (probar --batch 8)")
        print(f"  -> {img_size}px, los 4 backbones: ~{total:.0f} h (estimacion gruesa)")


if __name__ == "__main__":
    main()
