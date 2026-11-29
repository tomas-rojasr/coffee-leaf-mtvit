# Núcleo del análisis en el navegador

Módulos de JavaScript que reproducen en el navegador la inferencia por hoja de `src/predecir.py`, con el modelo
PVTv2-B2 y SAM 2.1 Small exportados a ONNX y ejecutados con ONNX Runtime Web 1.31.1. La app
([`../frontend`](../frontend)) los importa con el alias `@nucleo`.

Esta carpeta también tiene una **página de verificación** (estática, sin build) con la que se comprobó, en el propio
teléfono, que el resultado es igual al de Python: botones "Verificar" y "Verificar SAM" sobre imágenes de prueba con
su referencia calculada en PyTorch.

| Archivo | Qué hace |
|---|---|
| `procesamiento.mjs` | Redimensionado idéntico al de OpenCV (`INTER_LINEAR` en punto fijo, bit a bit), softmax y severidad |
| `hojas.mjs` | Separación de hojas sobre fondo liso (transformada de distancia y componentes, como OpenCV), segunda pasada `promedio`, hojas con SAM (candidatas, rescate y relleno) y resultado por hoja |
| `sam.mjs` | Generador automático de máscaras de SAM 2.1 (como `SAM2AutomaticMaskGenerator`): rejilla de 24×24 puntos, filtros por IoU y estabilidad, NMS |
| `sam_worker.js` | Web Worker que carga SAM y corre el generador |
| `index.html`, `app.js`, `estilos.css`, `sw.js`, `manifest.webmanifest`, `iconos/` | Página de verificación (instalable y sin conexión) |
| `servir.py` | Servidor local con COOP/COEP; con `--app` sirve la app compilada (`../frontend/dist`) |
| `crear_certificados.sh` | Autoridad certificadora propia para servir por HTTPS en la red local |
| `preparar.mjs` | Copia junto a la página el runtime (`vendor/`) y los modelos (`modelo/`) |

## Preparar

```bash
# Modelos ONNX en outputs/movil/ (entorno de requirements.txt)
python scripts/exportar_onnx.py
python scripts/convertir_fp16.py
python scripts/exportar_sam_onnx.py
# Runtime y modelos junto a la página
cd app/nucleo && npm install && npm run preparar && cd -
# Referencias de "Verificar" (necesita el dataset y el checkpoint)
python scripts/preparar_verificacion_movil.py
python scripts/preparar_verificacion_movil.py --sam 3
```

`vendor/`, `modelo/`, `verificacion/` y `certs/` se generan y no se versionan.

## Verificaciones

```bash
python scripts/verificar_onnx.py               # ONNX frente a PyTorch, 750 imágenes de prueba
python scripts/verificar_procesamiento_js.py   # pre y posproceso en JS frente a Python
python scripts/verificar_hojas_js.py           # hojas.mjs (Node) frente a predecir()
python scripts/verificar_sam_onnx.py           # SAM en ONNX frente a PyTorch
python scripts/verificar_sam_js.py             # modo de foto de campo (Node) frente a predecir(..., sam)
```

Resultado: misma clase en las 750 imágenes de prueba (exactitud 0,9733 en ONNX y en PyTorch). Por hoja, mismo
número de hojas, clase y caja en 250 de 250 imágenes, con una diferencia media de severidad de 0,0003 puntos
porcentuales (máxima de 0,034, por empates de float32). En el teléfono (iPhone 16 Pro, CPU), "Verificar" dio 30 de 30 imágenes idénticas a PyTorch y
"Verificar SAM", 3 de 3.

## Servir

```bash
python3 app/nucleo/servir.py --http --puerto 8443         # página de verificación en http://localhost:8443
python3 app/nucleo/servir.py --app --http --puerto 8091   # app compilada
bash app/nucleo/crear_certificados.sh                     # una vez, para HTTPS en la red local
python3 app/nucleo/servir.py --app                        # HTTPS en la IP del PC
```

Para el HTTPS por la red local, el teléfono debe confiar en la autoridad certificadora: `servir.py` la entrega en
`/certs/ca.crt`. Las llaves privadas nunca salen de `certs/`.
