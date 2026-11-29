// Acerca del modelo: arquitectura, metricas en test, separación de las hojas (SAM), dónde se analiza,
// niveles, colores y eliminar los modelos guardados (con confirmación).
import { useRef, useState } from 'react'
import * as api from '../api'
import { useAvisar } from '../componentes/Avisos'
import { rgb } from '../colores'
import Icono from '../componentes/Icono'
import { useIdioma } from '../i18n'

export default function Modelo({ servidor, actualizarEstado }) {
  const { t } = useIdioma()
  const avisar = useAvisar()
  const dialogo = useRef(null)
  const cancelar = useRef(null)
  const [borrando, setBorrando] = useState(false)
  if (!servidor) return <div className="cargando" aria-busy="true" />
  const hayModelos = servidor.modelos.pvtv2 || servidor.modelos.sam

  // Al cerrar el diálogo: solo se borra si se eligió "Eliminar" (Esc o Cancelar no hacen nada)
  async function alCerrar() {
    const eleccion = dialogo.current.returnValue
    dialogo.current.returnValue = ''
    if (eleccion !== 'borrar') return
    setBorrando(true)
    try {
      await api.borrarModelos()
      avisar(t.modelo.borrados)
    } catch (e) {
      avisar(e.message, 'error')
    } finally {
      setBorrando(false)
      actualizarEstado()
    }
  }
  const m = servidor.metricas
  const tarjetas = [
    [t.modelo.accuracy, `${(100 * m.accuracy).toFixed(1)}%`],
    [t.modelo.f1, `${(100 * m.f1).toFixed(1)}%`],
    [t.modelo.miou, m.miou_lesiones.toFixed(3)],
    [t.modelo.mae, `${m.mae_severidad_pp.toFixed(2)} pp`],
    [t.modelo.score, m.score.toFixed(4)],
  ]
  // "Dónde se analiza": cada pieza con su etiqueta de estado (lista o pendiente)
  const estados = [
    [t.modelo.estadoPvtv2, servidor.modelos.pvtv2, t.modelo.guardado, t.modelo.noGuardado],
    [t.modelo.estadoSam, servidor.modelos.sam, t.modelo.guardado, t.modelo.noGuardado],
    [t.sinConexion.etiqueta, servidor.sinConexion?.lista, t.sinConexion.listaCorta, t.sinConexion.faltaCorta],
  ]
  // Cada nivel va desde el tope del anterior
  const niveles = servidor.niveles.map((n, i) => ({ ...n, desde: i ? servidor.niveles[i - 1].hasta : 0 }))

  return (
    <section className="modelo">
      <div className="modelo-intro">
        <div>
          <h1>{t.modelo.titulo}</h1>
          <p>{t.modelo.nombreTecnico}</p>
          <p className="tenue">{t.modelo.descripcion}</p>
        </div>
        <figure>
          <img src="/finca/instalaciones-finca.webp" crossOrigin="anonymous" alt={t.modelo.altFinca} width="1280" height="720" />
          <figcaption className="foto-meta">
            <span className="ubicacion-foto"><Icono nombre="ubicacion" />{t.inicio.ubicacion}</span>
            <span className="credito-foto">{t.inicio.credito}</span>
          </figcaption>
        </figure>
      </div>

      <h2>
        {t.modelo.metricas} <span className="tenue pequeno">({m.imagenes_test} {t.modelo.imagenes} · {m.modelo})</span>
      </h2>
      <div className="metricas">
        {tarjetas.map(([nombre, valor]) => (
          <div key={nombre} className="tarjeta metrica">
            <strong>{valor}</strong>
            <span className="tenue">{nombre}</span>
          </div>
        ))}
      </div>

      <div className="dos-columnas">
        <div className="tarjeta">
          <h2>{t.modelo.niveles}</h2>
          <ul className="niveles">
            <li>
              <span className="chip nivel-sana">{t.niveles.sana}</span> {t.clases.Healthy}
            </li>
            {niveles.map((n) => (
              <li key={n.nivel}>
                <span className={`chip nivel-${n.nivel}`}>{t.niveles[n.nivel]}</span>{' '}
                {n.hasta === null ? `≥ ${n.desde}%` : `${n.desde}–${n.hasta}%`}
              </li>
            ))}
          </ul>
          <p className="tenue pequeno">{t.modelo.nivelesNota}</p>
        </div>
        <div className="tarjeta">
          <h2>{t.modelo.leyenda}</h2>
          <ul className="composicion">
            {Object.entries(servidor.colores).map(([clase, color]) => (
              <li key={clase}>
                <span className="punto" style={{ background: rgb(color) }} /> {t.clases[clase]}
              </li>
            ))}
          </ul>
          <h2>{t.modelo.dondeAnaliza}</h2>
          <p className="tenue">{t.modelo.enDispositivo}</p>
          <ul className="estados">
            {estados.map(([nombre, listo, textoListo, textoFalta]) => (
              <li key={nombre}>
                <span>{nombre}</span>
                <span className={`estado ${listo ? 'estado-listo' : 'estado-pendiente'}`}>
                  <Icono nombre={listo ? 'verificar' : 'aviso'} />
                  {listo ? textoListo : textoFalta}
                </span>
              </li>
            ))}
          </ul>
          {estados.some(([, listo]) => !listo) && <p className="tenue pequeno">{t.modelo.estadoPendiente}</p>}
          <h2>{t.modelo.separacionTitulo}</h2>
          <p className="tenue">{t.modelo.separacion}</p>
        </div>
      </div>

      <div className="tarjeta liberar-espacio">
        <h2>{t.modelo.borrarTitulo}</h2>
        <p className="tenue">{hayModelos ? t.modelo.borrarTexto : t.modelo.sinModelos}</p>
        <button
          type="button"
          className="boton boton-peligro"
          disabled={!hayModelos || borrando}
          onClick={() => {
            dialogo.current.showModal()
            cancelar.current.focus() // en una acción destructiva, el foco va a la opción segura
          }}
        >
          {t.modelo.borrarBoton}
        </button>
      </div>

      <dialog ref={dialogo} className="dialogo" aria-labelledby="titulo-borrar-modelos" onClose={alCerrar}>
        <h2 id="titulo-borrar-modelos">{t.modelo.confirmarTitulo}</h2>
        <p>{t.modelo.confirmarTexto}</p>
        <form method="dialog" className="acciones">
          <button className="boton boton-peligro" value="borrar">
            {t.modelo.confirmarBorrar}
          </button>
          <button ref={cancelar} className="boton" value="cancelar">
            {t.modelo.cancelar}
          </button>
        </form>
      </dialog>
    </section>
  )
}
