// Captura desde la camara con getUserMedia (requiere https o localhost).
// Donde no esta disponible (p. ej. el celular por http en la red local), Analizar usa
// <input capture="environment">, que abre la camara nativa del telefono.
import { useEffect, useRef, useState } from 'react'
import { useIdioma } from '../i18n'

export const camaraDisponible = () => Boolean(window.isSecureContext && navigator.mediaDevices?.getUserMedia)

export default function Camara({ onFoto, onCerrar }) {
  const { t } = useIdioma()
  const video = useRef(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let flujo
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1920 } }, audio: false })
      .then((f) => {
        flujo = f
        if (video.current) video.current.srcObject = f
      })
      .catch((e) => setError(e.message))
    return () => flujo?.getTracks().forEach((pista) => pista.stop())
  }, [])

  function capturar() {
    const v = video.current
    const lienzo = document.createElement('canvas')
    lienzo.width = v.videoWidth
    lienzo.height = v.videoHeight
    lienzo.getContext('2d').drawImage(v, 0, 0)
    lienzo.toBlob(
      (blob) => onFoto(new File([blob], `camara_${Date.now()}.jpg`, { type: 'image/jpeg' })),
      'image/jpeg',
      0.92,
    )
  }

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={t.camara.titulo}>
      <div className="modal-caja">
        <h2>{t.camara.titulo}</h2>
        {error ? (
          <p className="error">
            {t.camara.error}: {error}
          </p>
        ) : (
          <video ref={video} autoPlay playsInline muted className="camara-video" />
        )}
        <div className="acciones">
          <button className="boton" onClick={onCerrar}>
            {t.camara.cancelar}
          </button>
          <button className="boton boton-primario" onClick={capturar} disabled={Boolean(error)}>
            {t.camara.capturar}
          </button>
        </div>
      </div>
    </div>
  )
}
