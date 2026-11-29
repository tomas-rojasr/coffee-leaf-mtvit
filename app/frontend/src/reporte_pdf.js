// Reporte PDF de un análisis, armado dentro del dispositivo (sin servidor ni internet).
// Motivo: en la app instalada en el iPhone (pantalla de inicio) window.print() no abre nada; en
// Safari sí (probado por el usuario, 2026-11-18). El PDF se comparte con la hoja de compartir del sistema (guardar en Archivos, WhatsApp,
// imprimir) y, donde no se pueden compartir archivos (p. ej. Chrome en Linux), se descarga.
// Contenido: los mismos datos de la vista Resultado (foto con lesiones y contornos, tarjeta por hoja
// con nivel y recomendación).
import { jsPDF } from 'jspdf'

const LADO_MAX = 1600 // px del lado mayor de la imagen compuesta (nítida en A4 y liviana)
const VERDE_HOJA = [60, 220, 60] // contorno de la hoja, como .visor-hoja en index.css
const COLOR_NIVEL = { sana: [47, 138, 62], leve: [150, 122, 0], moderada: [224, 123, 0], alta: [198, 40, 40] }
const PRIMARIO = [35, 92, 59]
const TEXTO = [30, 40, 32]
const TENUE = [93, 103, 94]

const cargarImagen = async (url) => {
  const img = new Image()
  img.src = url
  await img.decode()
  return img
}

// Foto + capa de lesiones (opacidad 0,7, como el visor) + contorno y número de cada hoja
async function imagenCompuesta(resultado) {
  const { ancho, alto, hojas, urls } = resultado
  const escala = Math.min(1, LADO_MAX / Math.max(ancho, alto))
  const lienzo = document.createElement('canvas')
  lienzo.width = Math.round(ancho * escala)
  lienzo.height = Math.round(alto * escala)
  const ctx = lienzo.getContext('2d')
  ctx.drawImage(await cargarImagen(urls.original), 0, 0, lienzo.width, lienzo.height)
  if (urls.lesiones) {
    ctx.globalAlpha = 0.7
    ctx.drawImage(await cargarImagen(urls.lesiones), 0, 0, lienzo.width, lienzo.height)
    ctx.globalAlpha = 1
  }

  const lado = Math.max(ancho, alto)
  const grosor = Math.max(2, lado / 300) * escala
  const radio = (lado / 32) * escala
  ctx.lineJoin = 'round'
  for (const h of hojas) {
    ctx.strokeStyle = `rgb(${VERDE_HOJA.join(',')})`
    ctx.lineWidth = grosor
    for (const c of h.contornos) {
      ctx.beginPath()
      c.forEach(([x, y], i) => (i ? ctx.lineTo(x * escala, y * escala) : ctx.moveTo(x * escala, y * escala)))
      ctx.closePath()
      ctx.stroke()
    }
  }
  for (const h of hojas) {
    const [cx, cy] = (h.centro ?? [(h.caja[0] + h.caja[2]) / 2, (h.caja[1] + h.caja[3]) / 2]).map((v) => v * escala)
    ctx.beginPath()
    ctx.arc(cx, cy, radio, 0, 2 * Math.PI)
    ctx.fillStyle = '#fff'
    ctx.fill()
    ctx.lineWidth = grosor * 1.2
    ctx.stroke()
    ctx.fillStyle = '#111'
    ctx.font = `800 ${radio * 1.15}px system-ui, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(String(h.hoja), cx, cy)
  }

  const blob = await new Promise((ok, falla) =>
    lienzo.toBlob((b) => (b ? ok(b) : falla(new Error('pdfError'))), 'image/jpeg', 0.85),
  )
  return { datos: new Uint8Array(await blob.arrayBuffer()), ancho: lienzo.width, alto: lienzo.height }
}

/** Arma el PDF del análisis y lo devuelve como File (application/pdf). */
export async function crearPdf(resultado, { t, idioma, colores }) {
  const imagen = await imagenCompuesta(resultado)
  const doc = new jsPDF({ unit: 'mm', format: 'a4', compress: true })
  const pagina = { ancho: 210, alto: 297, margen: 16 }
  const util = pagina.ancho - 2 * pagina.margen
  const limite = pagina.alto - pagina.margen - 8 // deja sitio al pie
  const x0 = pagina.margen
  let y = pagina.margen

  const fuente = (tamano, estilo = 'normal', color = TEXTO) => {
    doc.setFont('helvetica', estilo)
    doc.setFontSize(tamano)
    doc.setTextColor(...color)
  }
  const alto = (tamano) => tamano * 0.3528 * 1.35 // pt → mm, con interlineado
  const espacio = (mm) => {
    if (y + mm > limite) {
      doc.addPage()
      y = pagina.margen
    }
  }
  // Párrafo con ajuste de línea; salta de página si hace falta
  const parrafo = (texto, tamano = 10, estilo = 'normal', color = TEXTO, sangria = 0) => {
    fuente(tamano, estilo, color)
    for (const linea of doc.splitTextToSize(texto, util - sangria)) {
      espacio(alto(tamano))
      doc.text(linea, x0 + sangria, y, { baseline: 'top' })
      y += alto(tamano)
    }
  }

  // Encabezado
  fuente(9, 'bold', PRIMARIO)
  doc.text('CAFÉVISIÓN', x0, y, { baseline: 'top' })
  y += 6
  parrafo(t.pdf.titulo, 18, 'bold')
  y += 1
  const fecha = new Date(resultado.fecha).toLocaleString(idioma === 'es' ? 'es-CO' : 'en-US')
  const datos = [
    [t.resultado.archivo, resultado.archivo],
    [t.resultado.fecha, fecha],
    [t.resultado.modoEtiqueta, t.resultado.modo[resultado.modo]],
    [t.resultado.tiempo, `${resultado.segundos} s`],
  ]
  for (const [etiqueta, valor] of datos) {
    fuente(9.5, 'bold', TENUE)
    doc.text(`${etiqueta}:`, x0, y, { baseline: 'top' })
    fuente(9.5, 'normal')
    doc.text(doc.splitTextToSize(String(valor), util - 28)[0], x0 + 28, y, { baseline: 'top' })
    y += alto(9.5)
  }
  y += 3

  // Resumen
  parrafo(t.resultado.hojas(resultado.hojas.length), 11, 'bold')
  y += 2

  // Imagen: todo el ancho, sin pasar de 125 mm de alto
  let w = util
  let h = (w * imagen.alto) / imagen.ancho
  if (h > 125) {
    h = 125
    w = (h * imagen.ancho) / imagen.alto
  }
  espacio(h)
  doc.addImage(imagen.datos, 'JPEG', x0 + (util - w) / 2, y, w, h)
  y += h + 3

  // Leyenda de colores
  if (colores) {
    let x = x0
    fuente(8.5, 'normal', TENUE)
    const items = [[t.clases.hoja, VERDE_HOJA], ...Object.entries(colores).filter(([c]) => c !== 'hoja').map(([c, col]) => [t.clases[c], col])]
    for (const [nombre, color] of items) {
      doc.setFillColor(...color)
      doc.circle(x + 1.4, y + 1.6, 1.4, 'F')
      doc.text(nombre, x + 4, y, { baseline: 'top' })
      x += 6 + doc.getTextWidth(nombre)
    }
    y += 6
  }
  parrafo(t.resultado.aviso, 9, 'italic', TENUE)
  y += 4

  if (resultado.hojas.length === 0) parrafo(t.resultado.sinHojas, 10)

  // Una sección por hoja
  for (const hoja of resultado.hojas) {
    const detalle = t.detalleClase[hoja.clase]
    espacio(30) // el título no queda solo al final de una página
    doc.setDrawColor(217, 216, 204)
    doc.line(x0, y, x0 + util, y)
    y += 4
    doc.setFillColor(...PRIMARIO)
    doc.circle(x0 + 3.5, y + 3, 3.5, 'F')
    fuente(10, 'bold', [255, 255, 255])
    doc.text(String(hoja.hoja), x0 + 3.5, y + 3, { align: 'center', baseline: 'middle' })
    fuente(13, 'bold')
    doc.text(t.clases[hoja.clase], x0 + 10, y, { baseline: 'top' })
    const anchoClase = doc.getTextWidth(t.clases[hoja.clase])
    fuente(10, 'normal', TENUE)
    doc.text(detalle.nombreComun, x0 + 12 + anchoClase, y + 0.8, { baseline: 'top' })
    // Nivel, a la derecha
    const nivel = t.niveles[hoja.nivel]
    fuente(10, 'bold', COLOR_NIVEL[hoja.nivel])
    doc.text(nivel, x0 + util, y, { baseline: 'top', align: 'right' })
    y += 8

    parrafo(`${t.resultado.severidad}: ${hoja.severidad.toFixed(2)}%   ·   ${t.resultado.area}: ${hoja.area_pct.toFixed(1)}%`, 10)
    y += 1.5

    const lesiones = Object.entries(hoja.lesiones)
      .filter(([, v]) => v > 0)
      .sort(([, a], [, b]) => b - a) // de mayor a menor, como en la tarjeta
    if (hoja.clase !== 'Healthy' && lesiones.length > 0) {
      parrafo(t.resultado.composicion, 9.5, 'bold', TENUE)
      parrafo(lesiones.map(([c, v]) => `${t.clases[c]} ${v.toFixed(2)}%`).join('   ·   '), 10)
      y += 1.5
    }

    parrafo(t.resultado.queSignifica, 9.5, 'bold', TENUE)
    parrafo(`${detalle.significado} ${t.resultado.lecturaDiagnostico(t.clases[hoja.clase])}`, 10)
    if (detalle.condiciones) {
      y += 1.5
      parrafo(t.resultado.condicionesAsociadas, 9.5, 'bold', TENUE)
      parrafo(detalle.condiciones, 10)
    }
    y += 1.5
    parrafo(t.resultado.recomendacion, 9.5, 'bold', PRIMARIO)
    parrafo(t.recomendacionNivel[hoja.nivel], 10, 'bold')
    y += 5
  }

  // Pie en cada página
  const total = doc.getNumberOfPages()
  for (let i = 1; i <= total; i++) {
    doc.setPage(i)
    fuente(8, 'normal', TENUE)
    doc.text(t.pie, x0, pagina.alto - pagina.margen + 2)
    doc.text(t.pdf.pagina(i, total), x0 + util, pagina.alto - pagina.margen + 2, { align: 'right' })
  }

  const nombre = `${t.pdf.archivo}_${resultado.fecha.slice(0, 10)}_${resultado.id}.pdf`
  return new File([doc.output('blob')], nombre, { type: 'application/pdf' })
}

/**
 * Comparte el PDF con la hoja de compartir del sistema o, si el navegador no comparte archivos,
 * lo descarga. Debe llamarse dentro del toque del usuario (sin esperas antes): Safari exige ese gesto.
 * Devuelve 'compartido', 'cancelado', 'sinGesto' (el PDF tardó y Safari ya no acepta compartir:
 * hay que tocar otra vez) o 'descargado'.
 */
export async function compartirPdf(archivo) {
  if (navigator.canShare?.({ files: [archivo] })) {
    try {
      await navigator.share({ files: [archivo], title: archivo.name })
      return 'compartido'
    } catch (e) {
      if (e.name === 'AbortError') return 'cancelado'
      if (e.name === 'NotAllowedError') return 'sinGesto'
      throw e
    }
  }
  const url = URL.createObjectURL(archivo)
  Object.assign(document.createElement('a'), { href: url, download: archivo.name }).click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
  return 'descargado'
}
