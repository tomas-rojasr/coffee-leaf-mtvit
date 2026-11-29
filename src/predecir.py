"""
Inferencia sobre imagenes sueltas, por hoja: separa cada hoja que aparezca en la
foto y, para cada una, da la enfermedad, la severidad y el tipo de lesiones.
Pensado para probar el modelo a mano y como base del backend de la aplicacion
web (cargar_modelo + predecir).

El modelo hace segmentacion SEMANTICA (6 clases: todas las hojas son "hoja"), no
por instancia: aunque en Roboflow se anoto por instancia, datos.py rasteriza la
union. Las hojas se separan aqui, despues de la prediccion (separar_hojas):
componentes conexas de hoja+lesion y, dentro de cada una, semillas de la
transformada de distancia, para cortar hojas que se tocan por un puente angosto.
Hojas superpuestas (una encima de otra) no se pueden separar asi.

Por hoja:
- enfermedad: el tipo de lesion dominante dentro de la hoja segun la
  segmentacion; Healthy si la lesion es <= UMBRAL_SANA. La cabeza de
  clasificacion da una sola clase por imagen y se informa aparte, como
  referencia (en test rinden igual; clasificar el recorte de cada hoja rendia peor).
  "confianza" de la hoja = fraccion del area lesionada que es de ese tipo.
- severidad = pixeles de lesion / (hoja + lesion) * 100 dentro de la hoja, en la
  mascara reescalada a resolucion de trabajo (lado mayor <= LADO_TRABAJO). La
  evaluacion (metricas.py) la mide en la mascara de SxS: difiere en centesimas.
- lesiones: % del area de la hoja por tipo de lesion (puede no coincidir con la
  clase de la imagen completa).

Por imagen guarda <nombre>_pred.png (original | hojas numeradas y lesiones
coloreadas, con una linea por hoja) y al final predicciones.csv, una fila por hoja.

Uso:
    python src/predecir.py foto.jpg otra.jpg carpeta/ [--checkpoint ruta/mejor.pt] [--salida dir]
                           [--segunda-pasada ninguna|reemplazo|promedio|hibrido] [--sam [modelo_hf]]
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import binary_fill_holes

from datos import CLASES, CLASES_LESION, CLASES_MASCARA, transformaciones
from entrenar import RAIZ
from modelo import ModeloMultitarea

# Modelo seleccionado (BITACORA 2026-10-24): PVTv2-B2 a 384 px, mejor semilla en validacion
CHECKPOINT = RAIZ / "outputs" / "busqueda" / "pvtv2_384" / "final" / "exp20_semilla43" / "mejor.pt"
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Colores RGB por clase de mascara (fondo no se pinta; hoja solo contorno)
COLORES = {1: (60, 220, 60), 2: (255, 140, 0), 3: (255, 230, 0), 4: (170, 70, 255), 5: (230, 30, 30)}
LADO_PANEL = 768     # lado mayor de cada mitad del panel
LADO_TRABAJO = 1024  # resolucion maxima de la mascara para separar hojas y medir severidad
# Separacion de hojas, validada sobre las 5,000 mascaras anotadas (BITACORA 2026-10-24):
# umbral 0.2 -> 99.98% de las imagenes de 1 hoja dan 1, y 47/48 de las de varias hojas reales.
# Con 0.25 (48/48) partia en dos una hoja con una muesca profunda (bracol_Phoma_272, prediccion).
UMBRAL_SEMILLA = 0.2  # semilla = pixeles a mas de esta fraccion del grosor maximo de la componente
# Trozos/manchas con menos de esta fraccion del area de referencia: ruido. No se sube mas:
# hay hojas reales anotadas desde el 5.7% del area de la hoja principal.
AREA_MIN = 0.05
# Enfermedad de cada hoja = lesion dominante en su segmentacion; Healthy si la lesion es <= este %.
# En test (750, la hoja mas grande) da accuracy 0.9733, igual que la cabeza de clasificacion
# (coinciden en el 99.2%); clasificar el recorte de la hoja daba 0.9680 (BITACORA 2026-10-24).
UMBRAL_SANA = 0.05
MARGEN_RECORTE = 0.15  # margen alrededor de cada hoja en la segunda pasada (fraccion de su caja)
# SAM 2.1 (opcional, --sam): propone las hojas en fotos de campo
SAM_MODELO = "facebook/sam2.1-hiera-small"
SAM_PUNTOS = 24           # rejilla de puntos por lado del generador automatico
SAM_AREA_MIN = 0.01       # candidatas con menos de esta fraccion de la foto: se ignoran
SAM_FRACCION_HOJA = 0.5   # fraccion de la candidata que el modelo debe ver como hoja/lesion
# Rescate: SAM casi nunca propone la hoja principal entera (en laboratorio propone el fondo y
# los pedazos de lesion). Cada hoja del metodo normal que las hojas de SAM cubran en menos de
# esta fraccion se agrega como hoja (BITACORA 2026-10-25).
SAM_CUBIERTA_MIN = 0.5


def cargar_modelo(ruta_ckpt: Path = CHECKPOINT, dispositivo=None):
    dispositivo = dispositivo or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ruta_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    modelo = ModeloMultitarea(cfg["backbone"], len(CLASES), len(CLASES_MASCARA), cfg["img_size"], preentrenado=False)
    modelo.load_state_dict(ckpt["modelo"])
    modelo.to(dispositivo).eval()
    modelo.img_size = cfg["img_size"]
    modelo.transform = transformaciones(cfg["img_size"], False, modelo.media, modelo.desviacion)
    return modelo


@torch.no_grad()
def _pasada(modelo, imagen: np.ndarray, tam):
    """Una pasada del modelo -> probabilidades de clase (5,) y de segmentacion (6, *tam)."""
    x = modelo.transform(image=imagen)["image"].unsqueeze(0).to(next(modelo.parameters()).device)
    logits_clf, logits_seg = modelo(x)
    seg = F.interpolate(logits_seg, size=tam, mode="bilinear", align_corners=False).softmax(1)[0]
    return logits_clf.softmax(1)[0].cpu(), seg.cpu().numpy()


def separar_hojas(mascara: np.ndarray, umbral_semilla: float = UMBRAL_SEMILLA, area_min: float = AREA_MIN):
    """Mascara de clases -> mapa de instancias (0 sin hoja, 1..N hojas, de izquierda a derecha).

    Cada componente conexa de hoja+lesion es una hoja, salvo que su transformada de
    distancia tenga varios nucleos separados (hojas que se tocan por un puente
    angosto): entonces cada pixel va al nucleo mas cercano. Los trozos y manchas
    chicas se descartan (manchas sueltas) o se reparten entre los vecinos (trozos)."""
    fg = (mascara >= 1).astype(np.uint8)
    instancias = np.zeros(mascara.shape, np.int32)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return instancias
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    area_max = stats[1:, cv2.CC_STAT_AREA].max()
    k = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < area_min * area_max:
            continue
        zona = comp[y:y + h, x:x + w] == i
        d = dist[y:y + h, x:x + w] * zona
        n_sem, semillas = cv2.connectedComponents((d > umbral_semilla * d.max()).astype(np.uint8))
        ids = list(range(1, n_sem))
        while True:
            if len(ids) <= 1:
                asignacion = np.ones(zona.shape, np.int32)
                break
            dists = np.stack([cv2.distanceTransform((semillas != j).astype(np.uint8), cv2.DIST_L2, 5) for j in ids])
            asignacion = dists.argmin(0).astype(np.int32) + 1
            chicas = np.bincount(asignacion[zona], minlength=len(ids) + 1)[1:] < area_min * area
            if not chicas.any():
                break
            ids = [j for j, c in zip(ids, chicas) if not c]
        instancias[y:y + h, x:x + w][zona] = asignacion[zona] + k
        k += int(asignacion[zona].max())
    return _renumerar(instancias, area_min)


def _renumerar(instancias: np.ndarray, area_min: float = AREA_MIN):
    """Quita trozos chicos frente a la hoja mas grande y renumera de izquierda a derecha."""
    k = int(instancias.max())
    if not k:
        return instancias
    areas = np.bincount(instancias.ravel(), minlength=k + 1)
    quedan = [j for j in range(1, k + 1) if areas[j] and areas[j] >= area_min * areas[1:].max()]
    quedan.sort(key=lambda j: np.nonzero(instancias == j)[1].mean())
    tabla = np.zeros(k + 1, np.int32)
    tabla[quedan] = np.arange(1, len(quedan) + 1)
    return tabla[instancias]


def _pasada_recorte(modelo, imagen: np.ndarray, esc: float, p1: np.ndarray, zona: np.ndarray, modo: str):
    """Recorta la caja de `zona` (con margen) de la imagen original, la pasa por el
    modelo y combina con la primera pasada segun `modo` -> (caja, mascara de clases)."""
    alto, ancho = zona.shape
    filas, cols = np.nonzero(zona)
    y0, y1, x0, x1 = filas.min(), filas.max() + 1, cols.min(), cols.max() + 1
    my, mx = round(MARGEN_RECORTE * (y1 - y0)), round(MARGEN_RECORTE * (x1 - x0))
    y0, y1, x0, x1 = max(0, y0 - my), min(alto, y1 + my), max(0, x0 - mx), min(ancho, x1 + mx)
    recorte = imagen[int(y0 / esc):int(np.ceil(y1 / esc)), int(x0 / esc):int(np.ceil(x1 / esc))]
    _, p2 = _pasada(modelo, recorte, (y1 - y0, x1 - x0))
    if modo == "promedio":
        return (y0, y1, x0, x1), ((p1[:, y0:y1, x0:x1] + p2) / 2).argmax(0).astype(np.uint8)
    m2 = p2.argmax(0).astype(np.uint8)
    if modo == "hibrido":
        m1 = p1[:, y0:y1, x0:x1].argmax(0).astype(np.uint8)
        lesion1 = m1 >= CLASES_LESION[0]
        m2[lesion1] = m1[lesion1]
    return (y0, y1, x0, x1), m2


def hojas_sam(generador, modelo, imagen: np.ndarray, esc: float, p1: np.ndarray, modo: str = "promedio"):
    """Hojas propuestas por SAM 2 (Segment Anything, sin entrenamiento) en vez de la
    separacion por distancia: sirve para fotos de campo, donde el modelo solo
    segmenta la hoja principal pero SAM separa cada hoja del follaje.

    - Candidatas: mascaras de SAM de al menos SAM_AREA_MIN de la foto, de mayor a
      menor; se descartan las que caen casi enteras dentro de una ya aceptada
      (manchas, nervaduras, partes de una hoja).
    - Cada candidata se recorta y pasa por el modelo: es hoja si al menos
      SAM_FRACCION_HOJA de sus pixeles salen hoja o lesion.
    - Las candidatas que son mayormente lesion (SAM suele separar la necrosis del
      resto de la hoja) se unen a la hoja vecina; se rellenan los huecos.
    - Dentro de cada hoja, la clase de cada pixel es la del recorte (fondo -> hoja,
      porque SAM ya dijo que es hoja).
    - Rescate: las hojas del metodo normal (separacion por distancia + segunda pasada)
      que SAM no cubre se agregan, antes de unir las piezas de lesion."""
    alto, ancho = p1.shape[1:]
    trabajo = cv2.resize(imagen, (ancho, alto), interpolation=cv2.INTER_AREA) if esc < 1 else imagen
    candidatas = sorted((m["segmentation"] for m in generador.generate(trabajo)), key=lambda s: -s.sum())
    ocupado = np.zeros((alto, ancho), bool)
    hojas, piezas_lesion = [], []
    for seg in candidatas:
        area = seg.sum()
        if area < SAM_AREA_MIN * seg.size or (seg & ocupado).sum() > 0.7 * area:
            continue
        (y0, y1, x0, x1), m2 = _pasada_recorte(modelo, imagen, esc, p1, seg, modo)
        v = m2[seg[y0:y1, x0:x1]]
        hoja = (v >= 1).sum()
        if hoja < SAM_FRACCION_HOJA * area:
            continue
        ocupado |= seg
        clases = np.zeros((alto, ancho), np.uint8)
        clases[y0:y1, x0:x1] = np.maximum(m2, 1)
        (piezas_lesion if (v >= CLASES_LESION[0]).sum() > 0.5 * hoja else hojas).append((seg, clases))

    cubierto = np.zeros((alto, ancho), bool)
    for seg, _ in hojas:
        cubierto |= seg
    mascara_n = p1.argmax(0).astype(np.uint8)
    instancias_n = separar_hojas(mascara_n)
    if modo and instancias_n.max():
        mascara_n, instancias_n = _refinar_por_hoja(modelo, imagen, esc, p1, instancias_n, modo)
    for j in range(1, int(instancias_n.max()) + 1):
        zona = instancias_n == j
        if (zona & cubierto).sum() < SAM_CUBIERTA_MIN * zona.sum():
            hojas.append((zona, np.maximum(mascara_n, 1)))

    instancias = np.zeros((alto, ancho), np.int32)
    mascara = np.zeros((alto, ancho), np.uint8)
    for k, (seg, clases) in enumerate(hojas, 1):
        zona = binary_fill_holes(seg) & (instancias == 0)
        instancias[zona] = k
        mascara[zona] = clases[zona]
    for seg, clases in piezas_lesion:
        vecinas = instancias[cv2.dilate(seg.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)]
        vecinas = vecinas[vecinas > 0]
        if len(vecinas):
            zona = seg & (instancias == 0)
            instancias[zona] = np.bincount(vecinas).argmax()
            mascara[zona] = clases[zona]
    for k in range(1, len(hojas) + 1):
        zona = binary_fill_holes(instancias == k) & (instancias == 0)
        instancias[zona] = k
        mascara[zona] = 1
    return mascara, _renumerar(instancias)


def cargar_sam(modelo_id: str = SAM_MODELO, dispositivo=None):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf
    dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    return SAM2AutomaticMaskGenerator(build_sam2_hf(modelo_id, device=dispositivo), points_per_side=SAM_PUNTOS,
                                      pred_iou_thresh=0.8, stability_score_thresh=0.9)


def _refinar_por_hoja(modelo, imagen: np.ndarray, esc: float, p1: np.ndarray, instancias: np.ndarray,
                      modo: str = "reemplazo"):
    """Segunda pasada: cada hoja se recorta de la imagen original (con margen) y se
    vuelve a segmentar, para que llene el cuadro como en el entrenamiento.

    Cada recorte decide solo sobre los pixeles mas cercanos a su hoja que a
    cualquier otra (celdas de Voronoi de la primera pasada): la frontera entre dos
    hojas cae en el espacio que las separa. Dentro de su celda, cada recorte aporta
    las componentes de hoja+lesion que tocan la hoja de la primera pasada; si son
    varias (dos hojas que la primera pasada unio), cada una es una hoja.

    modo (como se combina con la primera pasada p1, probabilidades (6, H, W)):
    - reemplazo: solo la segunda pasada.
    - promedio: promedio de las probabilidades de las dos pasadas.
    - hibrido: borde de la hoja de la segunda pasada y lesiones de la primera."""
    mascara = p1.argmax(0).astype(np.uint8)
    _, etiquetas = cv2.distanceTransformWithLabels((instancias == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    hoja_de_etiqueta = np.zeros(etiquetas.max() + 1, np.int32)
    hoja_de_etiqueta[etiquetas[instancias > 0]] = instancias[instancias > 0]
    celda = hoja_de_etiqueta[etiquetas]

    nueva = np.zeros_like(mascara)
    nuevas_inst = np.zeros_like(instancias)
    k = 0
    for j in range(1, int(instancias.max()) + 1):
        (y0, y1, x0, x1), m2 = _pasada_recorte(modelo, imagen, esc, p1, instancias == j, modo)
        region = celda[y0:y1, x0:x1] == j
        n, comp = cv2.connectedComponents((region & (m2 >= 1)).astype(np.uint8))
        nucleo = instancias[y0:y1, x0:x1] == j
        for c in range(1, n):
            zona = comp == c
            if (zona & nucleo).any():
                k += 1
                nuevas_inst[y0:y1, x0:x1][zona] = k
                nueva[y0:y1, x0:x1][zona] = m2[zona]
    return nueva, _renumerar(nuevas_inst)


def _severidad(mascara_hoja: np.ndarray):
    """Pixeles de la mascara de clases dentro de una hoja -> severidad % y % por tipo de lesion."""
    conteo = np.bincount(mascara_hoja, minlength=len(CLASES_MASCARA))
    total = conteo[1:].sum()
    if not total:
        return 0.0, {CLASES_MASCARA[i]: 0.0 for i in CLASES_LESION}
    return 100 * conteo[CLASES_LESION].sum() / total, {CLASES_MASCARA[i]: 100 * conteo[i] / total for i in CLASES_LESION}


def predecir(modelo, imagen: np.ndarray, segunda_pasada: str | None = "promedio", sam=None) -> dict:
    """imagen RGB uint8 (H, W, 3) ya orientada -> resultado de la imagen completa y por hoja.

    mascara e instancias van a resolucion de trabajo (lado mayor <= LADO_TRABAJO);
    las cajas de cada hoja estan en esas mismas coordenadas. Con segunda_pasada o
    sam, la mascara solo conserva hoja/lesion dentro de las hojas informadas.
    sam: generador de cargar_sam(); si se da, las hojas las propone SAM."""
    alto, ancho = imagen.shape[:2]
    esc = min(1.0, LADO_TRABAJO / max(alto, ancho))
    tam = (round(alto * esc), round(ancho * esc))
    probs, p1 = _pasada(modelo, imagen, tam)
    mascara = p1.argmax(0).astype(np.uint8)
    if sam is not None:
        mascara, instancias = hojas_sam(sam, modelo, imagen, esc, p1, segunda_pasada or "promedio")
        mascara[instancias == 0] = 0
    else:
        instancias = separar_hojas(mascara)
        if segunda_pasada and instancias.max():
            mascara, instancias = _refinar_por_hoja(modelo, imagen, esc, p1, instancias, segunda_pasada)
            mascara[instancias == 0] = 0

    hojas = []
    n_hojas = int(instancias.max())
    for j in range(1, n_hojas + 1):
        zona = instancias == j
        filas, cols = np.nonzero(zona)
        y0, y1, x0, x1 = filas.min(), filas.max() + 1, cols.min(), cols.max() + 1
        severidad, lesiones = _severidad(mascara[zona])
        if severidad > UMBRAL_SANA:
            clase = max(lesiones, key=lesiones.get)
            confianza = lesiones[clase] / severidad  # fraccion del area lesionada que es de ese tipo
        else:
            clase, confianza = "Healthy", 1 - severidad / 100
        hojas.append({
            "hoja": j,
            "clase": clase,
            "confianza": float(confianza),
            "severidad": float(severidad),
            "lesiones": {c: float(v) for c, v in lesiones.items()},
            "caja": (int(x0), int(y0), int(x1), int(y1)),
            "area_pct": float(100 * zona.sum() / zona.size),
        })

    return {
        "clase_imagen": CLASES[int(probs.argmax())],
        "confianza_imagen": float(probs.max()),
        "hojas": hojas,
        "mascara": mascara,
        "instancias": instancias,
    }


def superponer(imagen: np.ndarray, mascara: np.ndarray, instancias: np.ndarray, alfa: float = 0.55) -> np.ndarray:
    salida = imagen.astype(np.float32)
    for i in CLASES_LESION:
        zona = mascara == i
        salida[zona] = (1 - alfa) * salida[zona] + alfa * np.array(COLORES[i], np.float32)
    salida = salida.astype(np.uint8)
    grosor = max(2, round(max(mascara.shape) / 400))
    for j in range(1, int(instancias.max()) + 1):
        contornos, _ = cv2.findContours((instancias == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(salida, contornos, -1, COLORES[1], grosor)
    return salida


def panel(imagen: np.ndarray, r: dict) -> Image.Image:
    # La mascara esta a resolucion de trabajo: la imagen se lleva a ese tamano
    base = cv2.resize(imagen, r["mascara"].shape[::-1], interpolation=cv2.INTER_AREA)
    # contain (no thumbnail) para que las imagenes chicas tambien se agranden
    izq = ImageOps.contain(Image.fromarray(base), (LADO_PANEL, LADO_PANEL))
    der = ImageOps.contain(Image.fromarray(superponer(base, r["mascara"], r["instancias"])), (LADO_PANEL, LADO_PANEL))
    ancho, alto = izq.size
    esc = ancho / base.shape[1]
    fuente = ImageFont.load_default(size=22)

    # Numero de cada hoja sobre la segmentacion
    dibujo_der = ImageDraw.Draw(der)
    for h in r["hojas"]:
        x0, y0, x1, _ = h["caja"]
        cx, cy = (x0 + x1) / 2 * esc, y0 * esc + 16
        dibujo_der.rounded_rectangle((cx - 16, cy - 14, cx + 16, cy + 14), 6, fill="white", outline=COLORES[1], width=2)
        dibujo_der.text((cx, cy), str(h["hoja"]), fill="black", font=fuente, anchor="mm")

    lineas = [f"Clasificacion de la imagen completa: {r['clase_imagen']} ({100 * r['confianza_imagen']:.1f}%)"
              f" | {len(r['hojas'])} hoja(s)"]
    lineas += [f"Hoja {h['hoja']}: {h['clase']} | severidad {h['severidad']:.2f}% | "
               + ("lesiones: " + "   ".join(f"{c} {v:.2f}%" for c, v in h["lesiones"].items() if v > 0)
                  if h["clase"] != "Healthy" else "sin lesiones")
               for h in r["hojas"]]
    if not r["hojas"]:
        lineas.append("No se detecto ninguna hoja")
    alto_texto = 34 * len(lineas) + 46
    ancho_leyenda = 12 + sum(34 + int(fuente.getlength(CLASES_MASCARA[i])) for i in COLORES)
    ancho_texto = max([ancho_leyenda] + [24 + int(fuente.getlength(l)) for l in lineas])
    lienzo = Image.new("RGB", (max(2 * ancho, ancho_texto), alto + alto_texto), "white")
    lienzo.paste(izq, (0, 0))
    lienzo.paste(der, (ancho, 0))
    dibujo = ImageDraw.Draw(lienzo)
    for k, linea in enumerate(lineas):
        dibujo.text((12, alto + 8 + 34 * k), linea, fill="black", font=fuente)
    # Leyenda de colores
    x, y = 12, alto + 8 + 34 * len(lineas)
    for i, color in COLORES.items():
        dibujo.rectangle((x, y + 4, x + 18, y + 22), fill=color)
        dibujo.text((x + 24, y), CLASES_MASCARA[i], fill="black", font=fuente)
        x += 34 + int(dibujo.textlength(CLASES_MASCARA[i], font=fuente))
    return lienzo


def listar_imagenes(rutas):
    for ruta in map(Path, rutas):
        if ruta.is_dir():
            yield from sorted(p for p in ruta.iterdir() if p.suffix.lower() in EXTENSIONES)
        else:
            yield ruta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imagenes", nargs="+", help="archivos o carpetas de imagenes")
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "predicciones")
    ap.add_argument("--segunda-pasada", default="promedio", choices=["ninguna", "reemplazo", "promedio", "hibrido"])
    ap.add_argument("--sam", nargs="?", const=SAM_MODELO, default=None,
                    help=f"proponer las hojas con SAM 2 (por defecto {SAM_MODELO}); para fotos de campo")
    args = ap.parse_args()

    modelo = cargar_modelo(args.checkpoint)
    sam = cargar_sam(args.sam) if args.sam else None
    modo = None if args.segunda_pasada == "ninguna" else args.segunda_pasada
    args.salida.mkdir(parents=True, exist_ok=True)
    filas = []
    for ruta in listar_imagenes(args.imagenes):
        with Image.open(ruta) as im:
            # Mismo auto-orient que aplico Roboflow a las imagenes de entrenamiento
            imagen = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        r = predecir(modelo, imagen, modo, sam)
        panel(imagen, r).save(args.salida / f"{ruta.stem}_pred.png")
        print(f"{ruta.name}: {len(r['hojas'])} hoja(s) | imagen completa {r['clase_imagen']} "
              f"({100 * r['confianza_imagen']:.1f}%)")
        imagen_cols = {"archivo": str(ruta), "clase_imagen": r["clase_imagen"],
                       "confianza_imagen": round(r["confianza_imagen"], 4), "n_hojas": len(r["hojas"])}
        for h in r["hojas"]:
            print(f"  hoja {h['hoja']}: {h['clase']} | severidad {h['severidad']:.2f}%")
            filas.append({**imagen_cols, "hoja": h["hoja"], "clase": h["clase"],
                          "pureza_lesion": round(h["confianza"], 4), "severidad": round(h["severidad"], 3),
                          "area_pct": round(h["area_pct"], 2),
                          **{f"lesion_{c}": round(v, 3) for c, v in h["lesiones"].items()}})
        if not r["hojas"]:
            print("  no se detecto ninguna hoja")
            filas.append(imagen_cols)

    if filas:
        campos = max((list(f) for f in filas), key=len)
        with (args.salida / "predicciones.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)
        print(f"\n{len(filas)} filas -> {args.salida}")


if __name__ == "__main__":
    main()
