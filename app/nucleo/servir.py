"""
Sirve app/nucleo/ (o, con --app, la app final compilada: app/frontend/dist) para probarla en
el computador o en el celular por la red local.

- Envía COOP/COEP: el navegador queda aislado entre orígenes (crossOriginIsolated) y
  ONNX Runtime Web puede usar WebAssembly con varios hilos.
- Con certs/cert.pem y certs/key.pem (crear_certificados.sh, ver README.md de esta carpeta) sirve HTTPS en
  todas las interfaces: el celular la abre por https://<ip-del-pc>:8443. Sin certificados,
  solo HTTP en localhost (el navegador del PC la trata igual como contexto seguro).
- De certs/ solo entrega ca.crt (también con --app, en /certs/ca.crt); las llaves, los archivos
  ocultos y node_modules dan 404.

Uso (desde la raíz del repo, cualquier Python 3.10+):
    python3 app/nucleo/servir.py [--puerto 8443]          # app de prueba
    python3 app/nucleo/servir.py --app [--puerto 8444]    # app final (antes: npm run build)
La app final va en otro puerto (otro origen): en el teléfono se instala aparte de la de prueba.
"""
import argparse
import posixpath
import socket
import ssl
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

AQUI = Path(__file__).resolve().parent
CERTS = AQUI / "certs"
APP_FINAL = AQUI.parent / "frontend" / "dist"


class Manejador(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".json": "application/json",
                      ".webmanifest": "application/manifest+json", ".crt": "application/x-x509-ca-cert",
                      # En Windows, mimetypes lee el registro y a veces trae tipos malos o no los trae:
                      # se fijan todos los que usa la app.
                      ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml",
                      ".png": "image/png", ".webp": "image/webp", ".ttf": "font/ttf"}

    def translate_path(self, path):
        # /certs/ca.crt sale siempre de certs/, también con --app (la carpeta servida es dist/),
        # para poder instalar la CA en el iPhone desde Safari.
        ruta = posixpath.normpath(unquote(path.split("?", 1)[0].split("#", 1)[0]))
        if ruta == "/certs/ca.crt":
            return str(CERTS / "ca.crt")
        return super().translate_path(path)

    def send_head(self):
        # De certs/ solo se entrega ca.crt (para instalarlo en el iPhone): nunca las llaves.
        # Tampoco archivos ocultos ni node_modules.
        # Misma ruta que resolverá translate_path: decodificada y normalizada (%2e%2e, //, ..)
        ruta = posixpath.normpath(unquote(self.path.split("?", 1)[0].split("#", 1)[0]))
        partes = [p for p in ruta.split("/") if p]
        bloqueado = (any(p.startswith(".") for p in partes) or "node_modules" in partes
                     or (partes[:1] == ["certs"] and partes != ["certs", "ca.crt"]))
        if bloqueado:
            self.send_error(404)
            return None
        return super().send_head()

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")  # la página revalida; el modelo vive en Cache Storage
        super().end_headers()


def ip_local() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))  # no envía nada: solo elige la interfaz de salida
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=None)
    ap.add_argument("--http", action="store_true", help="solo HTTP en localhost aunque haya certificados")
    ap.add_argument("--app", action="store_true", help="servir la app final (app/frontend/dist)")
    args = ap.parse_args()

    if args.app:
        carpeta = APP_FINAL
        if not (carpeta / "modelo").is_dir():
            raise SystemExit(f"Falta {carpeta}/modelo: correr `npm install && npm run preparar && npm run build` "
                             f"en {APP_FINAL.parent}")
    else:
        carpeta = AQUI
        for falta in ("vendor", "modelo"):
            if not (AQUI / falta).is_dir():
                raise SystemExit(f"Falta {falta}/: correr `npm install && npm run preparar` en {AQUI}")

    https = not args.http and (CERTS / "cert.pem").exists() and (CERTS / "key.pem").exists()
    host = "0.0.0.0" if https else "127.0.0.1"
    puerto = args.puerto or (8443 if https else 8080) + (1 if args.app else 0)
    servidor = ThreadingHTTPServer((host, puerto), partial(Manejador, directory=str(carpeta)))
    if https:
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(CERTS / "cert.pem", CERTS / "key.pem")
        servidor.socket = ctx.wrap_socket(servidor.socket, server_side=True)
        print(f"HTTPS: https://localhost:{puerto}  y en la red local: https://{ip_local()}:{puerto}")
    else:
        print(f"Sin certificados (certs/): solo HTTP local en http://localhost:{puerto}")
    print("Ctrl+C para detener")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
