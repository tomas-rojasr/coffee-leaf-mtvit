# CaféVisión · Coffee Leaf MTViT

Diagnóstico de enfermedades en hojas de café con un **Vision Transformer multitarea**. Para cada hoja de una foto, el
modelo **identifica la enfermedad** (roya, mancha de hierro o Cercospora, Phoma, minador u hoja sana) y **marca las
lesiones** para medir la **severidad**: el porcentaje del área de la hoja que está afectada.

El modelo corre **dentro del teléfono**, sin servidor y sin internet, en una aplicación web instalable (PWA).

**Probar la app:** https://tomasrr-cafevision.static.hf.space
Ábrela en Safari (iPhone) o Chrome (Android o PC) y agrégala a la pantalla de inicio. La primera vez, en *Analizar*,
toca *Descargar modelos* (unos 250 MB, mejor con wifi). Después funciona sin conexión. El resultado es orientativo:
confírmalo con un técnico agrónomo.

## Cómo funciona

1. **Separar las hojas.** En una foto de campo, SAM 2.1 Small (Segment Anything Model 2, de Meta) propone el contorno
   de cada hoja. Si la hoja está sobre un fondo liso, no hace falta.
2. **Analizar cada hoja.** El modelo multitarea (backbone **PVTv2-B2**, entrada de 384 px) tiene una cabeza de
   clasificación y una de segmentación semántica (fondo, hoja y 4 tipos de lesión).
3. **Medir y recomendar.** Severidad = píxeles de lesión / píxeles de la hoja. Con ella se asigna un nivel (leve,
   moderada o alta) y una recomendación orientativa.

Todo ocurre en el navegador con [ONNX Runtime Web](https://onnxruntime.ai/) en la CPU. Los módulos de JavaScript se
verificaron contra la implementación en Python (mismas hojas, clases y severidad; ver `scripts/verificar_*`).

![Proceso completo](docs/diagrams/proceso_coffee_leaf.png)

## Resultados en el conjunto de prueba

750 imágenes de prueba (150 por clase), modelo PVTv2-B2 a 384 px, semilla 43:

| Exactitud | F1 macro | mIoU de lesiones | Error medio de severidad | Score (0,5·F1 + 0,5·IoU) |
|---|---|---|---|---|
| 97,3 % | 97,3 % | 0,751 | 0,47 pp | 0,862 |

Se compararon cuatro backbones preentrenados (ViT, DeiT, Swin y PVTv2) con la misma búsqueda de hiperparámetros.

## Estructura

```
app/
├── frontend/    la aplicación CaféVisión (React + Vite, PWA)
└── nucleo/      análisis en el navegador (pre y posproceso, separación de hojas, SAM) y la página
                 con la que se verificó en el teléfono que el resultado es igual al de Python
src/             modelo en PyTorch: datos, arquitectura, métricas, entrenamiento, búsqueda,
                 evaluación e inferencia por hoja (predecir.py)
configs/         hiperparámetros por defecto
data/            manifest del dataset (pool_final.csv: clase, split, grupo de hoja) y parches de anotación
scripts/         exportar a ONNX, verificar Python frente a ONNX y JavaScript, pruebas de la app, íconos
docs/diagrams/   diagrama del proceso completo
```

## Correr la app en local

Requisitos: Node.js 20 o más reciente y Python 3.

```bash
cd app/nucleo && npm install && cd ../frontend && npm install
```

La app necesita los modelos en ONNX en `outputs/movil/` (no se versionan; pesan unos 250 MB). Hay dos formas de
conseguirlos:

- **Bajarlos de la app publicada:**
  ```bash
  mkdir -p outputs/movil && cd outputs/movil
  for f in pvtv2_384_s43.onnx pvtv2_384_s43.json sam2.1_hiera_small_codificador.onnx sam2.1_hiera_small_decodificador.onnx; do
    curl -fLO https://tomasrr-cafevision.static.hf.space/modelo/$f
  done
  ```
- **Exportarlos** desde el checkpoint entrenado con `scripts/exportar_onnx.py` y `scripts/exportar_sam_onnx.py`.

Después:

```bash
cd app/frontend
npm run preparar     # copia a public/ el runtime de ONNX y los modelos
npm run build        # compila en dist/
cd ../.. && python3 app/nucleo/servir.py --app --http --puerto 8091
```

Abre http://localhost:8091. El servidor envía las cabeceras COOP/COEP que ONNX Runtime necesita para usar varios
hilos. Para usarla desde el teléfono por la red local hace falta HTTPS: `app/nucleo/crear_certificados.sh` crea una
autoridad certificadora propia, y `servir.py --app` sin `--http` sirve con ella.

Más detalle en [`app/README.md`](app/README.md).

## Entrenar y evaluar el modelo

```bash
uv venv --python 3.13 .venv-train
uv pip install --python .venv-train/bin/python torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-train/bin/python -r requirements.txt
source .venv-train/bin/activate

python src/verificar_entorno.py                        # revisa la máquina y estima el costo por backbone
python src/busqueda.py --backbone todos --etapa todas --set img_size=384   # búsqueda en 3 etapas
python src/evaluar.py --img-size 384                   # evaluación en test y tabla comparativa
python src/predecir.py <imagen> --sam                  # análisis por hoja de una foto suelta
```

**Datos.** Las imágenes no están en el repositorio. El dataset final tiene 5.000 fotos reales (1.000 por clase),
anotadas con el polígono de la hoja y de cada lesión en Roboflow, y divididas 70/15/15 agrupando por hoja de origen
para evitar fuga entre subconjuntos (`data/pool_final.csv`). `src/datos.py` lee el export COCO de Roboflow desde
`Datasets/RoboflowExport_v2/`.

## Verificación de la app frente a Python

| Script | Qué compara |
|---|---|
| `scripts/verificar_onnx.py` | ONNX frente a PyTorch en las 750 imágenes de prueba |
| `scripts/verificar_procesamiento_js.py` | redimensionado, softmax y severidad en JavaScript frente a Python |
| `scripts/verificar_hojas_js.py` | separación y resultado por hoja en JavaScript frente a `predecir()` |
| `scripts/verificar_sam_onnx.py`, `scripts/verificar_sam_js.py` | SAM 2.1 en ONNX y en JavaScript frente a PyTorch |
| `scripts/validar_app_pc.mjs` | pruebas de aceptación de la app compilada en Chromium (Playwright) |

## Licencia

[CC BY-NC-SA 4.0](LICENSE): uso académico y no comercial, con atribución y compartiendo bajo la misma licencia.
SAM 2 es de Meta (Apache 2.0) y ONNX Runtime de Microsoft (MIT).
