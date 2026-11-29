# App CaféVisión

Aplicación web instalable (PWA) que analiza fotos de hojas de café **dentro del dispositivo**: sin servidor, sin
internet y sin enviar las fotos a ningún lado. Está en español e inglés y tiene tema claro y oscuro.

Publicada en https://tomasrr-cafevision.static.hf.space

## Qué hace

- **Analizar** una foto tomada con la cámara o elegida de la galería, en dos modos:
  - **Foto de campo:** SAM 2.1 separa las hojas. Tarda cerca de un minuto en un teléfono.
  - **Hoja sobre fondo liso:** las hojas se separan por su forma. Tarda unos segundos.
- **Resultado por hoja:** enfermedad, severidad, nivel de daño, lesiones encontradas (de mayor a menor), qué
  significa y una recomendación orientativa. La foto se puede ver con las capas de lesiones y de contornos, con su
  opacidad.
- **Exportar** a CSV o a un reporte PDF que se arma en el dispositivo y se comparte.
- **Historial** guardado solo en el dispositivo (IndexedDB), con búsqueda, filtro por enfermedad y borrado de un
  análisis o de todos.
- **Modelo:** arquitectura, métricas en el conjunto de prueba, niveles de severidad, colores y el estado de los
  modelos guardados. Desde ahí también se pueden borrar los modelos para liberar espacio.

La primera vez la app descarga los modelos (unos 250 MB, con barra de avance). El service worker guarda la app
completa, así que después abre y analiza en modo avión.

## Estructura

```
app/
├── frontend/                 la app (React 19 + Vite)
│   ├── src/
│   │   ├── App.jsx           cabecera, navegación por #/ruta, idioma y tema
│   │   ├── vistas/           Inicio, Analizar, Resultado, Historial, Modelo
│   │   ├── componentes/      Visor (foto + capas), TarjetaHoja, Camara, Avisos, Icono
│   │   ├── motor/            local.js (análisis), almacen.js (IndexedDB), sam.worker.js (SAM en un Web Worker),
│   │   │                     geometria.js (contornos), constantes.js (clases, colores, niveles, métricas)
│   │   ├── api.js            funciones que usan las vistas
│   │   ├── reporte_pdf.js    reporte PDF (jsPDF)
│   │   └── i18n.js, textos_local.js   textos en español e inglés
│   ├── public/               sw.js (sin conexión), manifest, íconos, fuentes y fotos de la finca
│   ├── preparar.mjs          copia a public/ el runtime de ONNX (ort/) y los modelos (modelo/)
│   └── vite.config.js        alias @nucleo, cabeceras COOP/COEP y lista de archivos para el service worker
└── nucleo/                   módulos del análisis, verificados contra Python (ver su README)
```

La app importa los módulos de `nucleo/` con el alias `@nucleo`, sin copiarlos, para que corra exactamente el código
que se verificó.

## Compilar y servir

Los pasos completos están en el [README principal](../README.md#correr-la-app-en-local). En resumen:

```bash
cd app/nucleo && npm install
cd ../frontend && npm install && npm run preparar && npm run build
cd ../.. && python3 app/nucleo/servir.py --app --http --puerto 8091
```

- `npm run preparar` necesita los modelos ONNX en `outputs/movil/`.
- `npm run dev` levanta el servidor de desarrollo de Vite con recarga en vivo.
- `npm run lint` revisa el código con oxlint.

## Publicarla

`dist/` es un sitio estático. Necesita que el servidor envíe estas cabeceras, para que ONNX Runtime pueda usar
varios hilos:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: cross-origin
```

La versión publicada está en un Space estático de Hugging Face, que permite fijarlas con `custom_headers` en el
README del Space. Si el servidor entrega las imágenes desde otro dominio sin la cabecera CORP, las `<img>` deben
llevar `crossOrigin="anonymous"`, como las de `public/finca/`.

## Pruebas

`scripts/validar_app_pc.mjs` recorre las pruebas de aceptación de la app compilada en Chromium a 390×844 px (como
un teléfono), con Playwright 1.62.1 instalado aparte:

```bash
python3 app/nucleo/servir.py --app --http --puerto 8091
PW=/ruta/node_modules/playwright/index.mjs node scripts/validar_app_pc.mjs
```

Usa dos fotos de prueba que no están en el repositorio (`FOTO_LISO` y `FOTO_CAMPO`, al principio del script).
