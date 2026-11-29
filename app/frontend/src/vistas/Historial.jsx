// Analisis guardados: busqueda por archivo, filtro por enfermedad, abrir, eliminar uno o borrar todos
// (con confirmación). El historial vive solo en este dispositivo (IndexedDB) y la vista lo dice.
import { useEffect, useRef, useState } from 'react'
import * as api from '../api'
import { useAvisar } from '../componentes/Avisos'
import { useIdioma } from '../i18n'

export default function Historial({ servidor, ir }) {
  const { t, idioma } = useIdioma()
  const avisar = useAvisar()
  const [analisis, setAnalisis] = useState(null)
  const [texto, setTexto] = useState('')
  const [clase, setClase] = useState('')
  const dialogo = useRef(null)
  const cancelar = useRef(null)

  useEffect(() => {
    api
      .historial()
      .then(setAnalisis)
      .catch((e) => {
        avisar(t.avisos[e.message] ?? e.message, 'error')
        setAnalisis([])
      })
  }, []) // una vez al entrar

  async function eliminar(id) {
    if (!window.confirm(t.historial.confirmarEliminar)) return
    try {
      await api.eliminar(id)
      setAnalisis((a) => a.filter((x) => x.id !== id))
      avisar(t.avisos.eliminado)
    } catch (e) {
      avisar(e.message, 'error')
    }
  }

  // Al cerrar el diálogo: solo se borra si se eligió "Borrar todo" (Esc o Cancelar no hacen nada)
  async function alCerrarDialogo() {
    const eleccion = dialogo.current.returnValue
    dialogo.current.returnValue = ''
    if (eleccion !== 'borrar') return
    try {
      await api.borrarHistorial()
      setAnalisis([])
      setTexto('')
      setClase('')
      avisar(t.historial.borrado)
    } catch (e) {
      avisar(e.message, 'error')
    }
  }

  if (!analisis) return <div className="cargando" aria-busy="true" />

  const visibles = analisis.filter(
    (a) =>
      (a.archivo ?? '').toLowerCase().includes(texto.toLowerCase()) &&
      (!clase || a.hojas.some((h) => h.clase === clase)),
  )
  const formato = new Intl.DateTimeFormat(idioma === 'es' ? 'es-CO' : 'en-US', { dateStyle: 'medium', timeStyle: 'short' })

  return (
    <section className="historial">
      <div className="historial-cabecera">
        <div>
          <h1>{t.historial.titulo}</h1>
          <p className="tenue pequeno">{t.historial.soloDispositivo}</p>
        </div>
        {analisis.length > 0 && (
          <button
            type="button"
            className="boton boton-peligro"
            onClick={() => {
              dialogo.current.showModal()
              cancelar.current.focus() // en una acción destructiva, el foco va a la opción segura
            }}
          >
            {t.historial.borrarTodo}
          </button>
        )}
      </div>
      <div className="filtros">
        <input type="search" placeholder={t.historial.buscar} value={texto} onChange={(e) => setTexto(e.target.value)} />
        <select value={clase} onChange={(e) => setClase(e.target.value)} aria-label={t.resultado.enfermedad}>
          <option value="">{t.historial.todas}</option>
          {(servidor?.clases ?? []).map((c) => (
            <option key={c} value={c}>
              {t.clases[c]}
            </option>
          ))}
        </select>
      </div>

      {visibles.length === 0 && (
        <div className="estado-vacio">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M4 6h16M6 6v13h12V6M9 10h6M9 14h4M9 3h6l1 3H8l1-3Z" />
          </svg>
          <strong>{analisis.length === 0 ? t.historial.vacio : t.historial.sinCoincidencias}</strong>
          {analisis.length > 0 && (
            <button className="boton" onClick={() => { setTexto(''); setClase('') }}>
              {t.historial.limpiar}
            </button>
          )}
        </div>
      )}
      <div className="rejilla">
        {visibles.map((a) => (
          <article key={a.id} className="tarjeta tarjeta-historial">
            <button className="miniatura" onClick={() => ir(`#/analisis/${a.id}`)} aria-label={t.historial.abrir}>
              <img src={a.urls.miniatura} alt={a.archivo} loading="lazy" />
            </button>
            <div className="tarjeta-historial-texto">
              <strong title={a.archivo}>{a.archivo}</strong>
              <span className="tenue pequeno">
                {formato.format(new Date(a.fecha))} · {t.resultado.modo[a.modo]}
              </span>
              <div className="chips">
                {a.hojas.length === 0 && <span className="chip">{t.resultado.hojas(0)}</span>}
                {a.hojas.map((h) => (
                  <span key={h.hoja} className={`chip nivel-${h.nivel}`}>
                    {h.hoja}. {t.clases[h.clase]} {h.clase !== 'Healthy' && `${h.severidad.toFixed(1)}%`}
                  </span>
                ))}
              </div>
            </div>
            <div className="acciones">
              <button className="boton" onClick={() => ir(`#/analisis/${a.id}`)}>
                {t.historial.abrir}
              </button>
              <button className="boton boton-peligro" onClick={() => eliminar(a.id)}>
                {t.resultado.eliminar}
              </button>
            </div>
          </article>
        ))}
      </div>

      <dialog ref={dialogo} className="dialogo" aria-labelledby="titulo-borrar-historial" onClose={alCerrarDialogo}>
        <h2 id="titulo-borrar-historial">{t.historial.confirmarTodoTitulo}</h2>
        <p>{t.historial.confirmarTodoTexto(analisis.length)}</p>
        <form method="dialog" className="acciones">
          <button className="boton boton-peligro" value="borrar">
            {t.historial.confirmarTodoBoton}
          </button>
          <button ref={cancelar} className="boton" value="cancelar">
            {t.historial.cancelar}
          </button>
        </form>
      </dialog>
    </section>
  )
}
