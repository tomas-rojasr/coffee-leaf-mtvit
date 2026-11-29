const iconos = {
  inicio: (
    <>
      <path d="M3 11.5 12 4l9 7.5" />
      <path d="M5.5 10v10h13V10M9.5 20v-6h5v6" />
    </>
  ),
  analizar: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="3" />
      <path d="m4 16 4.5-4.5a2 2 0 0 1 3 0L16 16M14 14l1.5-1.5a2 2 0 0 1 3 0L21 15" />
      <circle cx="16.5" cy="8.5" r="1.5" />
    </>
  ),
  historial: (
    <>
      <path d="M4 5v5h5" />
      <path d="M5.4 16.6A8 8 0 1 0 4 10" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  modelo: (
    <>
      <path d="M4 19V9M10 19V5M16 19v-7M22 19V8" />
      <path d="m3 15 7-6 6 2 6-6" />
    </>
  ),
  ubicacion: (
    <>
      <path d="M20 10c0 5-8 11-8 11S4 15 4 10a8 8 0 1 1 16 0Z" />
      <circle cx="12" cy="10" r="2.5" />
    </>
  ),
  camara: (
    <>
      <path d="M4 7h3l1.5-2h7L17 7h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2Z" />
      <circle cx="12" cy="13" r="4" />
    </>
  ),
  archivo: (
    <>
      <path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9Z" />
      <path d="M14 3v6h6M8 14h8M8 17h5" />
    </>
  ),
  hoja: (
    <>
      <path d="M5 21c.5-4.5 2.5-8 7-10" />
      <path d="M9 18c6.2 0 10.5-3.3 11-12V4h-4C7 4 4 8 4 13c0 1 0 3 2 5h3Z" />
    </>
  ),
  segmentar: (
    <>
      <path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M8 21H5a2 2 0 0 1-2-2v-3M16 21h3a2 2 0 0 0 2-2v-3" />
      <path d="M8 12c2.5-4 5.5-4 8 0-2.5 4-5.5 4-8 0Z" />
    </>
  ),
  diagnostico: (
    <>
      <path d="M9 4h6l1 3h3v14H5V7h3l1-3Z" />
      <path d="m8.5 14 2.2 2.2 4.8-5" />
    </>
  ),
  verificar: <path d="m5 12 4 4L19 6" />,
  aviso: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7.5v5.5M12 16.5h.01" />
    </>
  ),
}

export default function Icono({ nombre, className = '' }) {
  return (
    <svg className={`icono-interfaz ${className}`.trim()} viewBox="0 0 24 24" aria-hidden="true">
      {iconos[nombre]}
    </svg>
  )
}
