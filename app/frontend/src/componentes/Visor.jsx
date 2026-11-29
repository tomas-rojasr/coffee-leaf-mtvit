// Foto original + capa de lesiones (PNG transparente) + contorno numerado de cada hoja (SVG).
// Las coordenadas de los contornos estan en la resolucion de trabajo del backend (ancho x alto).
// La foto se ajusta al alto de la pantalla (ver .visor en index.css).
import { useState } from 'react'
import { rgb } from '../colores'
import { useIdioma } from '../i18n'

export default function Visor({ resultado, colores, seleccionada, onSeleccionar }) {
  const { t } = useIdioma()
  const [verLesiones, setVerLesiones] = useState(true)
  const [verHojas, setVerHojas] = useState(true)
  const [opacidad, setOpacidad] = useState(0.7)
  const { ancho, alto, hojas, urls } = resultado
  const lado = Math.max(ancho, alto)
  const grosor = Math.max(2, lado / 300)
  const radio = lado / 32 // tamano de la etiqueta, igual para todas las hojas

  return (
    <div className="visor" style={{ '--proporcion': ancho / alto }}>
      <div className="visor-lienzo" style={{ aspectRatio: `${ancho} / ${alto}` }}>
        <img src={urls.original} alt={resultado.archivo} />
        {verLesiones && <img src={urls.lesiones} alt="" style={{ opacity: opacidad }} />}
        {verHojas && (
          <svg viewBox={`0 0 ${ancho} ${alto}`} preserveAspectRatio="none">
            {hojas.map((h) => {
              const activa = seleccionada === h.hoja
              // Analisis viejos sin `centro`: centro de la caja
              const [cx, cy] = h.centro ?? [(h.caja[0] + h.caja[2]) / 2, (h.caja[1] + h.caja[3]) / 2]
              return (
                <g key={h.hoja} className={`visor-hoja${activa ? ' activa' : ''}`} onClick={() => onSeleccionar?.(h.hoja, true)}>
                  {h.contornos.map((c, i) => (
                    <polygon key={i} points={c.map((p) => p.join(',')).join(' ')} strokeWidth={activa ? grosor * 2.2 : grosor} />
                  ))}
                  <circle cx={cx} cy={cy} r={radio} strokeWidth={grosor * 1.2} />
                  <text x={cx} y={cy} fontSize={radio * 1.15}>
                    {h.hoja}
                  </text>
                </g>
              )
            })}
          </svg>
        )}
      </div>
      {colores && (
        <ul className="leyenda" aria-label={t.modelo.leyenda}>
          <li>
            <span className="leyenda-contorno" /> {t.clases.hoja}
          </li>
          {Object.entries(colores)
            .filter(([clase]) => clase !== 'hoja')
            .map(([clase, color]) => (
              <li key={clase}>
                <span className="punto" style={{ background: rgb(color) }} /> {t.clases[clase]}
              </li>
            ))}
        </ul>
      )}
      <div className="visor-controles no-imprimir">
        <span className="etiqueta">{t.resultado.capas}</span>
        <label className="interruptor">
          <input type="checkbox" checked={verLesiones} onChange={(e) => setVerLesiones(e.target.checked)} />
          {t.resultado.lesiones}
        </label>
        <label className="interruptor">
          <input type="checkbox" checked={verHojas} onChange={(e) => setVerHojas(e.target.checked)} />
          {t.resultado.contornos}
        </label>
        <label className="deslizador">
          {t.resultado.opacidad}
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={opacidad}
            disabled={!verLesiones}
            onChange={(e) => setOpacidad(Number(e.target.value))}
          />
        </label>
      </div>
    </div>
  )
}
