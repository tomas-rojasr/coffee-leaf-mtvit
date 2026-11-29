// Detalle de un analisis: visor + una tarjeta por hoja + acciones (CSV, PDF, eliminar).
import { useEffect, useRef, useState } from 'react'
import * as api from '../api'
import { useAvisar } from '../componentes/Avisos'
import TarjetaHoja from '../componentes/TarjetaHoja'
import Visor from '../componentes/Visor'
import { useIdioma } from '../i18n'
import { compartirPdf, crearPdf } from '../reporte_pdf'

export default function Resultado({ id, servidor, ir }) {
  const { t, idioma } = useIdioma()
  const avisar = useAvisar()
  const [resultado, setResultado] = useState(null)
  const [seleccionada, setSeleccionada] = useState(null)
  const [preparandoPdf, setPreparandoPdf] = useState(false)
  const pdf = useRef(null) // { archivo } cuando está listo, { promesa } mientras se arma

  useEffect(() => {
    api
      .detalle(id)
      .then(setResultado)
      .catch((e) => {
        avisar(t.avisos[e.message] ?? e.message, 'error')
        ir('#/historial')
      })
  }, [id]) // solo al cambiar de analisis

  // El PDF se arma apenas se abre el resultado (y de nuevo si cambia el idioma): así, al tocar el
  // botón, la hoja de compartir se abre de inmediato, dentro del mismo toque, como exige Safari.
  const colores = servidor?.colores
  useEffect(() => {
    if (!resultado) return
    let vigente = true
    const promesa = crearPdf(resultado, { t, idioma, colores })
    pdf.current = { promesa }
    promesa
      .then((archivo) => {
        if (vigente) pdf.current = { archivo }
      })
      .catch(() => {
        if (vigente) pdf.current = null
      })
    return () => {
      vigente = false
    }
  }, [resultado, t, idioma, colores]) // t solo cambia con el idioma (useMemo en App)

  async function exportarPdf() {
    try {
      let archivo = pdf.current?.archivo
      if (!archivo) {
        setPreparandoPdf(true)
        archivo = await (pdf.current?.promesa ?? crearPdf(resultado, { t, idioma, colores }))
        pdf.current = { archivo }
        setPreparandoPdf(false)
      }
      const r = await compartirPdf(archivo)
      if (r === 'sinGesto') avisar(t.pdf.tocarOtraVez)
    } catch {
      setPreparandoPdf(false)
      avisar(t.avisos.pdfError, 'error')
    }
  }

  // El CSV lo arma el motor (en el dispositivo o en el servidor) y se descarga con un enlace temporal
  async function exportarCsv() {
    try {
      const url = await api.urlCsv(id)
      const enlace = Object.assign(document.createElement('a'), { href: url, download: `analisis_${id}.csv` })
      enlace.click()
      if (url.startsWith('blob:')) setTimeout(() => URL.revokeObjectURL(url), 10_000)
    } catch (e) {
      avisar(t.avisos[e.message] ?? e.message, 'error')
    }
  }

  async function eliminar() {
    if (!window.confirm(t.historial.confirmarEliminar)) return
    try {
      await api.eliminar(id)
      avisar(t.avisos.eliminado)
      ir('#/historial')
    } catch (e) {
      avisar(e.message, 'error')
    }
  }

  // Al tocar una hoja en la foto se baja hasta su tarjeta; al pasar sobre una tarjeta, no
  function seleccionar(hoja, desdeFoto = false) {
    setSeleccionada(hoja)
    if (desdeFoto) document.getElementById(`hoja-${hoja}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }

  if (!resultado) return <div className="cargando" aria-busy="true" />

  const fecha = new Date(resultado.fecha).toLocaleString(idioma === 'es' ? 'es-CO' : 'en-US')

  return (
    <section className="resultado">
      <header className="resultado-cabecera">
        <div>
          <h1>{t.resultado.titulo}</h1>
          <p className="resultado-archivo" title={resultado.archivo}>{resultado.archivo}</p>
          <dl className="resultado-metadatos">
            <div><dt>{t.resultado.fecha}</dt><dd>{fecha}</dd></div>
            <div><dt>{t.resultado.modoEtiqueta}</dt><dd>{t.resultado.modo[resultado.modo]}</dd></div>
            <div><dt>{t.resultado.tiempo}</dt><dd>{resultado.segundos} s</dd></div>
          </dl>
        </div>
        <div className="acciones no-imprimir">
          <button className="boton boton-primario" onClick={() => ir('#/analizar')}>
            {t.resultado.nuevo}
          </button>
          <button className="boton" onClick={exportarCsv}>
            {t.resultado.exportarCsv}
          </button>
          <button className="boton" onClick={exportarPdf} aria-busy={preparandoPdf}>
            {preparandoPdf ? t.pdf.preparando : t.pdf.boton}
          </button>
          <button className="boton boton-peligro" onClick={eliminar}>
            {t.resultado.eliminar}
          </button>
        </div>
      </header>

      <div className="resumen-imagen">
        <span className="chip chip-grande">{t.resultado.hojas(resultado.hojas.length)}</span>
        <p className="aviso-diagnostico">{t.resultado.aviso}</p>
      </div>

      <div className="resultado-cuerpo">
        <Visor resultado={resultado} colores={servidor?.colores} seleccionada={seleccionada} onSeleccionar={seleccionar} />
        <div className="lista-hojas">
          {resultado.hojas.length === 0 && <p className="tarjeta">{t.resultado.sinHojas}</p>}
          {resultado.hojas.map((h) => (
            <TarjetaHoja
              key={h.hoja}
              hoja={h}
              colores={servidor?.colores}
              niveles={servidor?.niveles}
              activa={seleccionada === h.hoja}
              onSeleccionar={seleccionar}
            />
          ))}
        </div>
      </div>
    </section>
  )
}
