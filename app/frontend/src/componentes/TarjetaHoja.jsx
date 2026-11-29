// Resultado de una hoja: enfermedad, severidad, nivel, composicion de lesiones (de mayor a menor) y recomendacion.
// Sin "confianza" desde el 2026-11-29: era la pureza de la lesión y casi siempre daba 100 % (sigue en el CSV).
import { rgb } from '../colores'
import { useIdioma } from '../i18n'

const ESCALA_MAX = 30 // % de severidad que llena la barra (las severidades del dataset son casi todas < 20%)

export default function TarjetaHoja({ hoja, colores, niveles, activa, onSeleccionar }) {
  const { t } = useIdioma()
  const lesiones = Object.entries(hoja.lesiones)
    .filter(([, v]) => v > 0)
    .sort(([, a], [, b]) => b - a) // la que más área tiene, primero
  const sana = hoja.clase === 'Healthy'
  const detalle = t.detalleClase[hoja.clase]

  return (
    <article
      id={`hoja-${hoja.hoja}`}
      className={`tarjeta tarjeta-hoja${activa ? ' activa' : ''}`}
      onMouseEnter={() => onSeleccionar?.(hoja.hoja)}
      onClick={() => onSeleccionar?.(hoja.hoja)}
    >
      <header className="tarjeta-hoja-cabecera">
        <span className="numero-hoja">{hoja.hoja}</span>
        <div>
          <h3>{t.clases[hoja.clase]}</h3>
          <span className="nombre-comun">{detalle.nombreComun}</span>
        </div>
        <span className={`chip nivel-${hoja.nivel}`}>{t.niveles[hoja.nivel]}</span>
      </header>

      <div className="severidad">
        <div className="severidad-cifra">
          <strong>{hoja.severidad.toFixed(2)}%</strong>
          <span className="tenue">{t.resultado.severidad}</span>
        </div>
        <div className="barra" aria-hidden="true">
          <div
            className={`barra-relleno nivel-${hoja.nivel}`}
            style={{ width: `${Math.min(100, (100 * hoja.severidad) / ESCALA_MAX)}%` }}
          />
          {niveles
            ?.filter((n) => n.hasta !== null && n.hasta < ESCALA_MAX)
            .map((n) => (
              <span key={n.nivel} className="barra-marca" style={{ left: `${(100 * n.hasta) / ESCALA_MAX}%` }} />
            ))}
        </div>
      </div>

      {!sana && lesiones.length > 0 && (
        <div className="composicion">
          <span className="etiqueta">{t.resultado.composicion}</span>
          <p className="ayuda-composicion">{t.resultado.composicionAyuda}</p>
          <ul>
            {lesiones.map(([clase, v]) => (
              <li key={clase}>
                <span className="punto" style={{ background: rgb(colores?.[clase]) }} />
                {t.clases[clase]} <span className="tenue">{v.toFixed(2)}%</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <section className="explicacion-diagnostico" aria-labelledby={`diagnostico-${hoja.hoja}`}>
        <header>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <circle cx="12" cy="12" r="9" />
            <path d="M12 11v5M12 8h.01" />
          </svg>
          <h4 id={`diagnostico-${hoja.hoja}`}>{t.resultado.informacionDiagnostico}</h4>
        </header>
        <p className="lectura-diagnostico">{t.resultado.lecturaDiagnostico(t.clases[hoja.clase])}</p>
        <dl>
          <div>
            <dt>{t.resultado.queSignifica}</dt>
            <dd>{detalle.significado}</dd>
          </div>
          {detalle.condiciones && (
            <div>
              <dt>{t.resultado.condicionesAsociadas}</dt>
              <dd>{detalle.condiciones}</dd>
            </div>
          )}
        </dl>
      </section>
      <div className="recomendacion">
        <span className="etiqueta">{t.resultado.recomendacion}</span>
        <p>{t.recomendacionNivel[hoja.nivel]}</p>
      </div>
      <p className="tenue pequeno">
        {t.resultado.area}: {hoja.area_pct.toFixed(1)}%
      </p>
    </article>
  )
}
