// Carga de la foto (archivo, arrastrar o camara), opcion de fondo controlado y analisis.
// Por defecto las hojas las separa SAM 2; "fondo controlado" (laboratorio) lo desactiva.
// Analiza dentro del dispositivo: la primera vez pide descargar los modelos. Con una foto elegida, la
// foto ocupa la pantalla y los controles (cambiar, cámara, tipo de foto, Analizar) y el avance van
// encima de ella.
import { useCallback, useEffect, useRef, useState } from 'react'
import * as api from '../api'
import { useAvisar } from '../componentes/Avisos'
import Camara, { camaraDisponible } from '../componentes/Camara'
import Icono from '../componentes/Icono'
import { useIdioma } from '../i18n'

export default function Analizar({ servidor, ir, actualizarEstado }) {
  const { t } = useIdioma()
  const avisar = useAvisar()
  const [foto, setFoto] = useState(null)
  const [vista, setVista] = useState(null)
  const [controlado, setControlado] = useState(false)
  const [arrastrando, setArrastrando] = useState(false)
  const [conCamara, setConCamara] = useState(false)
  const [inicio, setInicio] = useState(null)
  const [segundos, setSegundos] = useState(0)
  const [fase, setFase] = useState(null)
  const [descarga, setDescarga] = useState(null) // {recibido, total} mientras baja los modelos
  const [errorDescarga, setErrorDescarga] = useState(false)
  const entradaArchivo = useRef(null)
  const entradaCamara = useRef(null)
  const escenario = useRef(null)
  const [preparandoSinConexion, setPreparandoSinConexion] = useState(false)
  const intentoSinConexion = useRef(false)
  const campo = !controlado
  // Sin los modelos guardados en el dispositivo, primero hay que descargarlos
  const faltanModelos = servidor && !(servidor.modelos.pvtv2 && servidor.modelos.sam)

  // La vista previa se libera al cambiar de foto o al salir
  useEffect(() => () => vista && URL.revokeObjectURL(vista), [vista])

  // Al elegir una foto, la pantalla baja hasta ella: foto, tipo de foto y botón quedan a la vista.
  // Si faltan los modelos no baja, para que se vea la tarjeta de descarga; baja cuando terminan de bajar.
  useEffect(() => {
    if (vista && !faltanModelos) escenario.current?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }, [vista, faltanModelos])

  useEffect(() => {
    if (!inicio) return undefined
    const reloj = setInterval(() => setSegundos(Math.floor((Date.now() - inicio) / 1000)), 500)
    return () => clearInterval(reloj)
  }, [inicio])

  function elegir(archivo) {
    if (!archivo) return
    if (!archivo.type.startsWith('image/')) {
      avisar(t.avisos.noImagen, 'error')
      return
    }
    setFoto(archivo)
    setVista(URL.createObjectURL(archivo))
  }

  function abrirCamara() {
    if (camaraDisponible()) setConCamara(true)
    else entradaCamara.current.click()
  }

  // Deja la app lista para usar sin internet y lo comprueba: modelos, service worker y todos los
  // archivos de la app en la caché. Devuelve si quedó lista.
  const prepararSinConexion = useCallback(async () => {
    setPreparandoSinConexion(true)
    try {
      return (await api.completarSinConexion()).lista
    } catch {
      return false
    } finally {
      setPreparandoSinConexion(false)
      await actualizarEstado()
    }
  }, [actualizarEstado])

  // Si ya están los modelos pero falta algo de la app y hay internet, se completa solo (una vez por visita)
  const sinConexion = servidor?.sinConexion
  useEffect(() => {
    if (!sinConexion || sinConexion.lista || !sinConexion.modelos || !navigator.onLine || intentoSinConexion.current) return
    intentoSinConexion.current = true
    prepararSinConexion()
  }, [sinConexion, prepararSinConexion]) // intentoSinConexion evita repetirlo

  async function descargar() {
    setErrorDescarga(false)
    setDescarga({ recibido: 0, total: 0 })
    try {
      await api.descargarModelos(setDescarga)
      setDescarga(null)
      intentoSinConexion.current = true
      const lista = await prepararSinConexion()
      avisar(lista ? `${t.sinConexion.lista} ✓` : t.sinConexion.falta, lista ? undefined : 'error')
    } catch (e) {
      setErrorDescarga(true)
      avisar(`${t.avisos.error}: ${t.avisos[e.message] ?? e.message}`, 'error')
    } finally {
      setDescarga(null)
    }
  }

  async function enviar() {
    setInicio(Date.now())
    setSegundos(0)
    setFase(null)
    try {
      const r = await api.analizar(foto, campo, setFase)
      avisar(`${t.avisos.listo}: ${t.resultado.hojas(r.hojas.length)}`)
      ir(`#/analisis/${r.id}`)
    } catch (e) {
      avisar(`${t.avisos.error}: ${t.avisos[e.message] ?? e.message}`, 'error')
    } finally {
      setInicio(null)
      setFase(null)
    }
  }

  const ocupado = inicio !== null || descarga !== null
  const mb = (bytes) => (bytes / 2 ** 20).toFixed(0)

  return (
    <>
      <section className="analizar-pagina">
        <div className="analizar">
          <h1>{t.analizar.titulo}</h1>
          <p className="introduccion-pagina">{t.analizar.intro}</p>
          {servidor && !faltanModelos && (
            <p
              className={`estado-sin-conexion${sinConexion?.lista && !preparandoSinConexion ? ' lista' : ''}`}
              role="status"
            >
              {preparandoSinConexion ? (
                <span className="indicador-carga" aria-hidden="true" />
              ) : (
                <Icono nombre={sinConexion?.lista ? 'verificar' : 'aviso'} />
              )}
              {preparandoSinConexion ? t.sinConexion.preparando : sinConexion?.lista ? t.sinConexion.lista : t.sinConexion.falta}
            </p>
          )}

          {faltanModelos && (
            <div className="tarjeta preparacion" role="region" aria-labelledby="titulo-preparacion">
              <h2 id="titulo-preparacion">{t.preparacion.titulo}</h2>
              <p>{t.preparacion.texto}</p>
              <p className="tenue pequeno">{t.preparacion.consejo}</p>
              {descarga ? (
                <div className="progreso-descarga">
                  <label htmlFor="barra-descarga">
                    {t.preparacion.descargando}
                    {descarga.total > 0 && `: ${mb(descarga.recibido)} / ${mb(descarga.total)} MB`}
                  </label>
                  <progress
                    id="barra-descarga"
                    className="barra"
                    max={descarga.total || undefined}
                    value={descarga.total ? descarga.recibido : undefined}
                  />
                </div>
              ) : (
                <button className="boton boton-primario boton-grande" onClick={descargar}>
                  <Icono nombre="archivo" />
                  {errorDescarga ? t.preparacion.reintentar : t.preparacion.boton}
                </button>
              )}
            </div>
          )}

          <div
            className={`zona-carga${arrastrando ? ' arrastrando' : ''}${vista ? ' con-foto' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setArrastrando(true)
            }}
            onDragLeave={() => setArrastrando(false)}
            onDrop={(e) => {
              e.preventDefault()
              setArrastrando(false)
              elegir(e.dataTransfer.files[0])
            }}
          >
            {vista ? (
              // Con foto: la foto es el escenario y los controles van encima de ella, para que la foto,
              // el tipo de foto, el botón y el avance se vean juntos sin bajar (pedido del usuario, 2026-11-18)
              <div className="escenario" ref={escenario}>
                <img src={vista} alt={foto.name} className="escenario-foto" />
                {!ocupado && (
                  <div className="escenario-arriba">
                    <button type="button" className="boton-foto" onClick={() => entradaArchivo.current.click()} aria-label={t.analizar.cambiar}>
                      <Icono nombre="archivo" />
                      <span aria-hidden="true">{t.analizar.cambiarCorto}</span>
                    </button>
                    <button type="button" className="boton-foto" onClick={abrirCamara} aria-label={t.analizar.camara}>
                      <Icono nombre="camara" />
                      <span aria-hidden="true">{t.analizar.camaraCorta}</span>
                    </button>
                  </div>
                )}
                <div className="escenario-panel">
                  {inicio !== null ? (
                    <div className="progreso-escenario">
                      <div className="progreso-estado" role="status" aria-live="polite">
                        <span className="indicador-carga" aria-hidden="true" />
                        <strong>{fase ? t.analizar.fases[fase.fase] : t.analizar.analizando}</strong>
                        <span>
                          {segundos} {t.analizar.segundos}
                        </span>
                      </div>
                      <progress className="barra" aria-label={t.analizar.progresoEtiqueta} max="1" value={fase?.avance} />
                      <p className="escenario-ayuda">{campo ? t.analizar.tiempoSamLocal : t.analizar.tiempoFondo}</p>
                    </div>
                  ) : (
                    <>
                      <fieldset className="selector-segmentado" disabled={ocupado}>
                        <legend className="solo-lector">{t.analizar.modoFoto}</legend>
                        <label className={campo ? 'activa' : ''}>
                          <input type="radio" name="modo-analisis" checked={campo} onChange={() => setControlado(false)} />
                          {t.analizar.fotoCampo}
                        </label>
                        <label className={!campo ? 'activa' : ''}>
                          <input type="radio" name="modo-analisis" checked={!campo} onChange={() => setControlado(true)} />
                          {t.analizar.fondoControlado}
                        </label>
                      </fieldset>
                      <p className="escenario-ayuda">
                        {faltanModelos ? t.avisos.faltanModelos : campo ? t.analizar.fotoCampoAyuda : t.analizar.fondoControladoAyuda}
                      </p>
                      <button
                        className="boton boton-primario boton-grande"
                        onClick={enviar}
                        disabled={ocupado || faltanModelos}
                      >
                        <Icono nombre="segmentar" />
                        {t.analizar.boton}
                      </button>
                    </>
                  )}
                </div>
              </div>
            ) : (
              <>
                <div className="zona-carga-texto">
                  <Icono nombre="analizar" className="icono-grande" />
                  <p>{t.analizar.soltar}</p>
                  <span className="tenue">{t.analizar.o}</span>
                </div>
                <div className="acciones">
                  <button className="boton" onClick={() => entradaArchivo.current.click()} disabled={ocupado}>
                    <Icono nombre="archivo" />
                    {t.analizar.elegir}
                  </button>
                  <button className="boton" onClick={abrirCamara} disabled={ocupado}>
                    <Icono nombre="camara" />
                    {t.analizar.camara}
                  </button>
                </div>
              </>
            )}
            <input ref={entradaArchivo} type="file" accept="image/*" hidden onChange={(e) => elegir(e.target.files[0])} />
            <input
              ref={entradaCamara}
              type="file"
              accept="image/*"
              capture="environment"
              hidden
              onChange={(e) => elegir(e.target.files[0])}
            />
          </div>
        </div>

        <aside className="analizar-contexto">
          <figure>
            <img src="/finca/cafeto-frutos.webp" crossOrigin="anonymous" alt={t.analizar.altCafeto} width="960" height="1280" />
            <figcaption className="foto-meta">
              <span className="ubicacion-foto"><Icono nombre="ubicacion" />{t.inicio.ubicacion}</span>
              <span className="credito-foto">{t.inicio.credito}</span>
            </figcaption>
          </figure>
          <h2>{t.analizar.contextoTitulo}</h2>
          <p>{t.analizar.contextoTexto}</p>
        </aside>
      </section>

      {conCamara && (
        <Camara
          onFoto={(archivo) => {
            setConCamara(false)
            elegir(archivo)
          }}
          onCerrar={() => setConCamara(false)}
        />
      )}
    </>
  )
}
