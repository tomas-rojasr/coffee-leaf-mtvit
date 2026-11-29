// Estructura de la app: cabecera con navegacion e idioma, y la vista segun la ruta (#/...).
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as api from './api'
import { ProveedorAvisos } from './componentes/Avisos'
import Icono from './componentes/Icono'
import { ContextoIdioma, IDIOMAS, idiomaInicial, textosDe } from './i18n'
import Analizar from './vistas/Analizar'
import Historial from './vistas/Historial'
import Inicio from './vistas/Inicio'
import Modelo from './vistas/Modelo'
import Resultado from './vistas/Resultado'

const ruta = () => window.location.hash || '#/'

const temaInicial = () => {
  try {
    return localStorage.getItem('tema') === 'oscuro' ? 'oscuro' : 'claro'
  } catch {
    return 'claro'
  }
}

export default function App() {
  const [actual, setActual] = useState(ruta)
  const [idioma, setIdioma] = useState(idiomaInicial)
  const [tema, setTema] = useState(temaInicial)
  const [servidor, setServidor] = useState(null)
  const [sinConexion, setSinConexion] = useState(false)
  const cabecera = useRef(null)

  // Alto real de la cabecera fija (cambia con el ancho: en el celular ocupa dos filas). Lo usan
  // scroll-padding-top y la foto de Analizar, para que la foto y sus controles quepan en una pantalla.
  useEffect(() => {
    const raiz = document.documentElement
    const medir = new ResizeObserver(([e]) => raiz.style.setProperty('--alto-cabecera', `${Math.round(e.borderBoxSize[0].blockSize)}px`))
    medir.observe(cabecera.current)
    return () => medir.disconnect()
  }, [])

  useEffect(() => {
    const cambio = () => {
      setActual(ruta())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', cambio)
    return () => window.removeEventListener('hashchange', cambio)
  }, [])

  useEffect(() => {
    document.documentElement.lang = idioma
  }, [idioma])

  useEffect(() => {
    document.documentElement.dataset.tema = tema
    document.documentElement.style.colorScheme = tema === 'oscuro' ? 'dark' : 'light'
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', tema === 'oscuro' ? '#111813' : '#f4f1e8')
    try {
      localStorage.setItem('tema', tema)
    } catch {
      // sin almacenamiento local: el tema se conserva durante la sesion
    }
  }, [tema])

  // El estado del motor (servidor o local: modelos guardados) se vuelve a pedir al cambiar de vista
  const actualizarEstado = useCallback(
    () =>
      api
        .estado()
        .then((e) => {
          setServidor(e)
          setSinConexion(false)
        })
        .catch(() => setSinConexion(true)),
    [],
  )
  useEffect(() => {
    actualizarEstado()
  }, [actual, actualizarEstado])

  const idiomaCtx = useMemo(
    () => ({
      idioma,
      t: textosDe(idioma),
      cambiar: (nuevo) => {
        setIdioma(nuevo)
        try {
          localStorage.setItem('idioma', nuevo)
        } catch {
          // sin almacenamiento local: el idioma no se recuerda
        }
      },
    }),
    [idioma],
  )
  const { t } = idiomaCtx
  const ir = useCallback((destino) => {
    window.location.hash = destino
  }, [])

  let vista
  const props = { servidor, ir, actualizarEstado }
  if (actual.startsWith('#/analisis/')) vista = <Resultado id={actual.split('/')[2]} {...props} />
  else if (actual === '#/analizar') vista = <Analizar {...props} />
  else if (actual === '#/historial') vista = <Historial {...props} />
  else if (actual === '#/modelo') vista = <Modelo {...props} />
  else vista = <Inicio {...props} />

  const enlaces = [
    ['#/', t.nav.inicio, 'inicio'],
    ['#/analizar', t.nav.analizar, 'analizar'],
    ['#/historial', t.nav.historial, 'historial'],
    ['#/modelo', t.nav.modelo, 'modelo'],
  ]
  const activo = (destino) =>
    destino === '#/' ? actual === '#/' : actual.startsWith(destino) || (destino === '#/historial' && actual.startsWith('#/analisis/'))

  return (
    <ContextoIdioma.Provider value={idiomaCtx}>
      <ProveedorAvisos>
        <header ref={cabecera} className="cabecera no-imprimir">
          <a href="#/" className="marca">
            {/* Logo: hoja de café con forma de ojo (misma geometría que scripts/generar_iconos.py) */}
            <svg className="logo" viewBox="48 48 416 416" aria-hidden="true">
              <g transform="rotate(-28 256 256)">
                <path d="M96 256Q78 262 60 276" style={{ fill: 'none', stroke: 'var(--primario)', strokeWidth: 14, strokeLinecap: 'round' }} />
                <path d="M96 256Q256 96 416 256Q256 416 96 256Z" style={{ fill: 'var(--primario)' }} />
                <path d="M136 256H182M330 256H392" style={{ stroke: 'var(--superficie)', strokeWidth: 10, strokeLinecap: 'round' }} />
              </g>
              <circle cx="256" cy="256" r="66" style={{ fill: '#e07b00' }} />
              <circle cx="256" cy="256" r="30" style={{ fill: '#173323' }} />
              <circle cx="238" cy="236" r="11" style={{ fill: '#f4f1e8' }} />
            </svg>
            <span className="marca-nombre">
              Café<em>Visión</em>
            </span>
          </a>
          <nav>
            {enlaces.map(([destino, nombre, icono]) => (
              <a
                key={destino}
                href={destino}
                className={activo(destino) ? 'activo' : ''}
                aria-current={activo(destino) ? 'page' : undefined}
              >
                <Icono nombre={icono} />
                {nombre}
              </a>
            ))}
          </nav>
          <div className="preferencias">
            <div className="selector-idioma" role="group" aria-label="Idioma / Language">
              {IDIOMAS.map((i) => (
                <button key={i} className={i === idioma ? 'activo' : ''} onClick={() => idiomaCtx.cambiar(i)}>
                  {i.toUpperCase()}
                </button>
              ))}
            </div>
            <button
              className="boton-tema"
              type="button"
              aria-pressed={tema === 'oscuro'}
              aria-label={tema === 'oscuro' ? t.tema.usarClaro : t.tema.usarOscuro}
              title={tema === 'oscuro' ? t.tema.usarClaro : t.tema.usarOscuro}
              onClick={() => setTema((valor) => (valor === 'claro' ? 'oscuro' : 'claro'))}
            >
              {tema === 'oscuro' ? (
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <circle cx="12" cy="12" r="4" />
                  <path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.66 6.34l1.41-1.41" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M20.35 15.35A9 9 0 0 1 8.65 3.65a9 9 0 1 0 11.7 11.7Z" />
                </svg>
              )}
              <span>{tema === 'oscuro' ? t.tema.claro : t.tema.oscuro}</span>
            </button>
          </div>
        </header>
        {sinConexion && <div className="banda-error no-imprimir">{t.avisos.sinConexion}</div>}
        <main>{vista}</main>
        <footer className="pie no-imprimir">
          {t.pie}
        </footer>
      </ProveedorAvisos>
    </ContextoIdioma.Provider>
  )
}
