"""
Optimizacion de hiperparametros por random search (proceso de la tesis, seccion 6.3.6),
independiente para cada backbone:

  etapa1: N_CONFIGS configuraciones sobre un subconjunto estratificado del train
          (FRACCION_SUBCONJUNTO), max 8 epocas, early stopping paciencia 3.
  etapa2: las 3 mejores de etapa1, mismo subconjunto, max 20 epocas, paciencia 6.
  final:  la mejor de etapa2 sobre todo el train, max 100 epocas, paciencia 10,
          con SEMILLAS_FINAL semillas (se reporta media +- desviacion).

Seleccion siempre por Score de validacion (0.5 * F1 macro + 0.5 * mIoU de lesiones).
Las configuraciones se sortean en rangos continuos con una semilla fija, asi que
los 4 backbones prueban exactamente las mismas 20 combinaciones. Cada corrida que
ya tiene resumen.json se salta: se puede cortar y relanzar sin perder lo hecho.

Uso:
    python src/busqueda.py --backbone vit --etapa etapa1 [--set img_size=384 num_workers=8]
    python src/busqueda.py --backbone todos --etapa todas      # los 4, uno tras otro
Resultados en outputs/busqueda/<backbone>_<img_size>/ y log en outputs/logs/.
"""
import argparse
import csv
import json
import random
import statistics
import sys
from datetime import datetime

from entrenar import RAIZ, cargar_config, entrenar

N_CONFIGS = 20
FRACCION_SUBCONJUNTO = 0.3
SEMILLA_BUSQUEDA = 2026
SEMILLAS_FINAL = [42, 43, 44]
ETAPAS = {
    "etapa1": dict(epocas=8, paciencia=3),
    "etapa2": dict(epocas=20, paciencia=6),
    "final": dict(epocas=100, paciencia=10),
}
CLAVES_BUSQUEDA = ["lr", "batch_size", "weight_decay", "peso_clf", "peso_dice"]


def sortear_configs(n: int, semilla: int):
    """Espacio de busqueda (tesis: LR 1e-5 a 1e-4, hasta 1e-3; batch 8-16; WD; pesos de la perdida)."""
    rng = random.Random(semilla)
    return [{
        "lr": 10 ** rng.uniform(-5, -3.3),            # 1e-5 .. 5e-4, log-uniforme
        "batch_size": rng.choice([8, 16]),
        "weight_decay": 10 ** rng.uniform(-5, -1.3),  # 1e-5 .. 5e-2, log-uniforme
        "peso_clf": rng.uniform(0.25, 2.0),           # peso de la clasificacion (peso_seg = 1)
        "peso_dice": rng.uniform(0.5, 2.0),           # Dice dentro de la perdida de segmentacion
    } for _ in range(n)]


def correr(cfg_base, dir_busqueda, etapa, nombre, hiper, **extra):
    resumen_path = dir_busqueda / etapa / nombre / "resumen.json"
    if resumen_path.exists():
        print(f"[{etapa}/{nombre}] ya existe, se salta", flush=True)
        return json.loads(resumen_path.read_text(encoding="utf-8"))
    cfg = {**cfg_base, **ETAPAS[etapa], **hiper, **extra,
           "salida": str((dir_busqueda / etapa).relative_to(RAIZ)), "nombre": nombre}
    return entrenar(cfg)


def escribir_tabla(ruta, filas):
    with ruta.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0]))
        writer.writeheader()
        writer.writerows(filas)


def fila(nombre, resumen):
    claves = ["score", "f1_macro", "accuracy", "miou_lesiones", "mdice_lesiones", "miou_3clases", "mae_severidad"]
    return {"exp": nombre, **{k: round(resumen[f"val_{k}"], 5) for k in claves},
            **{k: resumen["config"][k] for k in CLAVES_BUSQUEDA},
            "mejor_epoca": resumen["mejor_epoca"], "epocas": resumen["epocas_corridas"], "segundos": resumen["segundos"]}


def etapa1(cfg_base, d):
    filas = []
    for i, hiper in enumerate(sortear_configs(N_CONFIGS, SEMILLA_BUSQUEDA), 1):
        r = correr(cfg_base, d, "etapa1", f"exp{i:02d}", hiper,
                   fraccion_train=FRACCION_SUBCONJUNTO, guardar_checkpoint=False)
        filas.append(fila(f"exp{i:02d}", r))
    filas.sort(key=lambda f: -f["score"])
    escribir_tabla(d / "etapa1.csv", filas)
    return filas


def etapa2(cfg_base, d):
    top = list(csv.DictReader((d / "etapa1.csv").open(encoding="utf-8")))[:3]
    filas = []
    for t in top:
        hiper = {k: int(float(t[k])) if k == "batch_size" else float(t[k]) for k in CLAVES_BUSQUEDA}
        r = correr(cfg_base, d, "etapa2", t["exp"], hiper,
                   fraccion_train=FRACCION_SUBCONJUNTO, guardar_checkpoint=False)
        filas.append(fila(t["exp"], r))
    filas.sort(key=lambda f: -f["score"])
    escribir_tabla(d / "etapa2.csv", filas)
    return filas


def final(cfg_base, d):
    mejor = list(csv.DictReader((d / "etapa2.csv").open(encoding="utf-8")))[0]
    hiper = {k: int(float(mejor[k])) if k == "batch_size" else float(mejor[k]) for k in CLAVES_BUSQUEDA}
    filas = []
    for semilla in SEMILLAS_FINAL:
        r = correr(cfg_base, d, "final", f"{mejor['exp']}_semilla{semilla}", hiper,
                   fraccion_train=1.0, semilla=semilla, guardar_checkpoint=True)
        filas.append(fila(f"{mejor['exp']}_semilla{semilla}", r))
    escribir_tabla(d / "final.csv", filas)
    for k in ["score", "f1_macro", "miou_lesiones", "mae_severidad"]:
        valores = [f[k] for f in filas]
        print(f"  final {k}: {statistics.mean(valores):.4f} +- {statistics.stdev(valores):.4f}", flush=True)
    return filas


class Duplicar:
    """Escribe lo que se imprime en pantalla y, ademas, en un archivo de log."""

    def __init__(self, *salidas):
        self.salidas = salidas

    def write(self, texto):
        for s in self.salidas:
            s.write(texto)
            s.flush()

    def flush(self):
        for s in self.salidas:
            s.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, nargs="+", choices=["vit", "deit", "swin", "pvtv2", "todos"])
    ap.add_argument("--etapa", required=True, choices=["etapa1", "etapa2", "final", "todas"])
    ap.add_argument("--config", default=str(RAIZ / "configs" / "base.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR")
    args = ap.parse_args()
    backbones = ["vit", "deit", "swin", "pvtv2"] if "todos" in args.backbone else args.backbone

    dir_logs = RAIZ / "outputs" / "logs"
    dir_logs.mkdir(parents=True, exist_ok=True)
    log = (dir_logs / f"busqueda_{datetime.now():%Y%m%d_%H%M%S}.txt").open("a", encoding="utf-8")
    sys.stdout = Duplicar(sys.__stdout__, log)
    print(f"Log: {log.name} | backbones {backbones} | etapa {args.etapa} | --set {args.set}", flush=True)

    for backbone in backbones:
        cfg_base = cargar_config(args.config, args.set + [f"backbone={backbone}"])
        d = RAIZ / "outputs" / "busqueda" / f"{backbone}_{cfg_base['img_size']}"
        d.mkdir(parents=True, exist_ok=True)
        etapas = ["etapa1", "etapa2", "final"] if args.etapa == "todas" else [args.etapa]
        for e in etapas:
            print(f"===== {backbone} {cfg_base['img_size']}px: {e} ({datetime.now():%Y-%m-%d %H:%M}) =====", flush=True)
            {"etapa1": etapa1, "etapa2": etapa2, "final": final}[e](cfg_base, d)


if __name__ == "__main__":
    main()
