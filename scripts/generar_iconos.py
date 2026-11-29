"""Logo e íconos de CaféVisión (app/frontend), generados desde una sola geometría.

El logo une una hoja de café y un ojo (la "visión" artificial): la hoja tiene forma de ojo, con el
nervio central, el pecíolo y, al centro, un iris naranja (el color de las lesiones en la app) con su
pupila. Fondo verde de la marca (--primario).

Salidas (en app/frontend/public/):
- favicon.svg y iconos/logo.svg (vectorial; logo.svg sin fondo, para la cabecera y documentos);
- iconos/apple-touch-icon.png (180, cuadrado lleno: iOS redondea las esquinas);
- iconos/icono-192.png e icono-512.png (esquinas redondeadas) e icono-maskable-512.png (lleno);
- en app/frontend/index.html, el apple-touch-icon también va incrustado como data: URI. Motivo: con
  el certificado propio del servidor local, el iPhone no descargaba el ícono al agregar la app a la
  pantalla de inicio y mostraba una "C" genérica (2026-11-18).

Uso: .venv-train/bin/python scripts/generar_iconos.py
"""
import base64
import io
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw

RAIZ = Path(__file__).resolve().parents[1]
PUBLICO = RAIZ / "app" / "frontend" / "public"
INDEX = RAIZ / "app" / "frontend" / "index.html"

VERDE = "#235c3b"
CREMA = "#f4f1e8"
NARANJA = "#e07b00"
PUPILA = "#173323"

LADO = 512
C = LADO / 2
GIRO = -28  # grados (negativo: la hoja sube hacia la derecha)
PUNTA_IZQ, PUNTA_DER = (96, 256), (416, 256)
CONTROL_ARRIBA, CONTROL_ABAJO = (256, 96), (256, 416)
IRIS, PUPILA_R, BRILLO = 66, 30, (238, 236, 11)
NERVIOS = [((136, 256), (182, 256)), ((330, 256), (392, 256))]
PECIOLO = ((96, 256), (78, 262), (60, 276))  # curva cuadrática


def girar(p, grados=GIRO):
    a = math.radians(grados)
    x, y = p[0] - C, p[1] - C
    return (C + x * math.cos(a) - y * math.sin(a), C + x * math.sin(a) + y * math.cos(a))


def cuadratica(p0, c, p1, n=64):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t ** 2 * p1[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t ** 2 * p1[1]) for t in (i / n for i in range(n + 1))]


def svg(fondo: bool) -> str:
    rot = f'rotate({GIRO} {C:g} {C:g})'
    partes = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">']
    if fondo:
        partes.append(f'<rect width="512" height="512" rx="112" fill="{VERDE}"/>')
    hoja = CREMA if fondo else VERDE
    nervio = VERDE if fondo else CREMA
    (x0, y0), (cx, cy), (x1, y1) = PECIOLO
    partes += [
        f'<g transform="{rot}">',
        f'<path d="M{x0} {y0}Q{cx} {cy} {x1} {y1}" fill="none" stroke="{hoja}" stroke-width="12" stroke-linecap="round"/>',
        f'<path d="M{PUNTA_IZQ[0]} {PUNTA_IZQ[1]}Q{CONTROL_ARRIBA[0]} {CONTROL_ARRIBA[1]} {PUNTA_DER[0]} {PUNTA_DER[1]}'
        f'Q{CONTROL_ABAJO[0]} {CONTROL_ABAJO[1]} {PUNTA_IZQ[0]} {PUNTA_IZQ[1]}Z" fill="{hoja}"/>',
        *[f'<path d="M{a[0]} {a[1]}H{b[0]}" stroke="{nervio}" stroke-width="9" stroke-linecap="round"/>' for a, b in NERVIOS],
        '</g>',
        f'<circle cx="256" cy="256" r="{IRIS}" fill="{NARANJA}"/>',
        f'<circle cx="256" cy="256" r="{PUPILA_R}" fill="{PUPILA}"/>',
        f'<circle cx="{BRILLO[0]}" cy="{BRILLO[1]}" r="{BRILLO[2]}" fill="{CREMA}"/>',
        '</svg>',
    ]
    return ''.join(partes) + '\n'


def png(lado: int, esquinas: bool) -> Image.Image:
    """Dibuja a 4x y reduce (antialias). esquinas=True: fondo con esquinas redondeadas y transparentes."""
    k = 4 * lado / LADO
    s = lambda p: (p[0] * k, p[1] * k)  # noqa: E731
    img = Image.new("RGBA", (4 * lado, 4 * lado), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if esquinas:
        d.rounded_rectangle([0, 0, 4 * lado - 1, 4 * lado - 1], radius=112 * k, fill=VERDE)
    else:
        d.rectangle([0, 0, 4 * lado, 4 * lado], fill=VERDE)
    # Pecíolo
    curva = [s(girar(p)) for p in cuadratica(*PECIOLO, n=24)]
    d.line(curva, fill=CREMA, width=round(12 * k), joint="curve")
    for extremo in (curva[0], curva[-1]):
        r = 6 * k
        d.ellipse([extremo[0] - r, extremo[1] - r, extremo[0] + r, extremo[1] + r], fill=CREMA)
    # Hoja (forma de ojo)
    contorno = cuadratica(PUNTA_IZQ, CONTROL_ARRIBA, PUNTA_DER) + cuadratica(PUNTA_DER, CONTROL_ABAJO, PUNTA_IZQ)[1:]
    d.polygon([s(girar(p)) for p in contorno], fill=CREMA)
    # Nervio central
    for a, b in NERVIOS:
        pa, pb = s(girar(a)), s(girar(b))
        d.line([pa, pb], fill=VERDE, width=round(9 * k))
        for p in (pa, pb):
            r = 4.5 * k
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=VERDE)

    def circulo(x, y, r, color):
        d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=color)

    circulo(256, 256, IRIS, NARANJA)
    circulo(256, 256, PUPILA_R, PUPILA)
    circulo(*BRILLO, CREMA)
    img = img.resize((lado, lado), Image.LANCZOS)
    return img if esquinas else img.convert("RGB")


def main():
    (PUBLICO / "iconos").mkdir(parents=True, exist_ok=True)
    (PUBLICO / "favicon.svg").write_text(svg(fondo=True), encoding="utf-8")
    (PUBLICO / "iconos" / "logo.svg").write_text(svg(fondo=False), encoding="utf-8")
    salidas = {
        "apple-touch-icon.png": (180, False),
        "icono-192.png": (192, True),
        "icono-512.png": (512, True),
        "icono-maskable-512.png": (512, False),
    }
    for nombre, (lado, esquinas) in salidas.items():
        png(lado, esquinas).save(PUBLICO / "iconos" / nombre, optimize=True)
        print(f"iconos/{nombre} ({lado} px)")

    # apple-touch-icon incrustado en index.html
    buf = io.BytesIO()
    png(180, False).save(buf, format="PNG", optimize=True)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    html = INDEX.read_text(encoding="utf-8")
    html, n = re.subn(r'<link rel="apple-touch-icon"[^>]*/>', f'<link rel="apple-touch-icon" sizes="180x180" href="{uri}" />', html)
    if n != 1:
        raise SystemExit("index.html: no se encontró una sola etiqueta apple-touch-icon")
    INDEX.write_text(html, encoding="utf-8")
    print(f"index.html: apple-touch-icon incrustado ({len(uri) / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
