// Portada: que hace la aplicacion, como funciona y sus funcionalidades.
import { rgb } from '../colores'
import Icono from '../componentes/Icono'
import { useIdioma } from '../i18n'

export default function Inicio({ servidor, ir }) {
  const { t } = useIdioma()
  const iconosPasos = ['archivo', 'segmentar', 'diagnostico']

  return (
    <section className="inicio">
      <div className="portada">
        {/* La vista aérea de la finca es el fondo de la portada (index.css, .portada) */}
        <img
          className="portada-fondo"
          src="/finca/vista-aerea-finca.webp"
          crossOrigin="anonymous"
          alt={t.inicio.altAerea}
          width="1280"
          height="720"
          fetchPriority="high"
        />
        <div className="portada-contenido">
          <h1>{t.inicio.titulo}</h1>
          <p>{t.inicio.subtitulo}</p>
          <div className="acciones">
            <button className="boton boton-primario boton-grande" onClick={() => ir('#/analizar')}>
              <Icono nombre="analizar" />
              {t.inicio.empezar}
            </button>
            <button className="boton boton-grande" onClick={() => ir('#/historial')}>
              <Icono nombre="historial" />
              {t.inicio.verHistorial}
            </button>
          </div>
          <p className="nota-orientativa">
            {t.inicio.nota} {t.inicio.privacidad}
          </p>
        </div>
        <p className="foto-meta">
          <span className="ubicacion-foto"><Icono nombre="ubicacion" />{t.inicio.ubicacion}</span>
          <span className="credito-foto">{t.inicio.credito}</span>
        </p>
      </div>

      <section className="relato-finca">
        <div className="mosaico-finca" aria-hidden="true">
          <figure className="foto-sendero">
            <img src="/finca/sendero-cafetales.webp" crossOrigin="anonymous" alt="" width="960" height="1280" loading="lazy" />
          </figure>
          <figure className="foto-cafeto">
            <img src="/finca/cafeto-frutos.webp" crossOrigin="anonymous" alt="" width="960" height="1280" loading="lazy" />
          </figure>
        </div>
        <div className="relato-contenido">
          <h2>{t.inicio.campoTitulo}</h2>
          <p>{t.inicio.campoTexto}</p>
          <div className="procedencia">
            <Icono nombre="ubicacion" />
            <div>
              <strong>{t.inicio.ubicacion}</strong>
              <span>{t.inicio.credito}</span>
            </div>
          </div>
        </div>
      </section>

      <div className="seccion-cabecera">
        <h2>{t.inicio.comoFunciona}</h2>
      </div>
      <ol className="pasos">
        {t.inicio.pasos.map(([titulo, texto], i) => (
          <li key={titulo}>
            <span className="icono-paso"><Icono nombre={iconosPasos[i]} /></span>
            <div>
              <strong>{titulo}</strong>
              <p className="tenue">{texto}</p>
            </div>
          </li>
        ))}
      </ol>

      <div className="seccion-cabecera">
        <h2>{t.inicio.enfermedades}</h2>
      </div>
      <ul className="enfermedades">
        {(servidor?.clases ?? []).map((c) => (
          <li key={c}>
            <span className="punto" style={{ background: c === 'Healthy' ? rgb(servidor.colores.hoja) : rgb(servidor.colores[c]) }} />
            <div>
              <strong>{t.clases[c]}</strong>
              <p className="tenue pequeno">{t.descripcionClase[c]}</p>
            </div>
          </li>
        ))}
      </ul>

      <div className="seccion-cabecera">
        <h2>{t.inicio.funcionalidades}</h2>
      </div>
      <ol className="funcionalidades">
        {t.inicio.lista.map((f) => (
          <li key={f}><Icono nombre="verificar" />{f}</li>
        ))}
      </ol>
    </section>
  )
}
