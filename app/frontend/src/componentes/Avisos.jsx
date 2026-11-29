// Notificaciones breves (toasts) en la esquina de la pantalla.
import { createContext, useCallback, useContext, useState } from 'react'

const ContextoAvisos = createContext(() => {})
let siguiente = 0

export const useAvisar = () => useContext(ContextoAvisos)

export function ProveedorAvisos({ children }) {
  const [avisos, setAvisos] = useState([])

  const avisar = useCallback((texto, tipo = 'ok') => {
    const id = ++siguiente
    setAvisos((a) => [...a, { id, texto, tipo }])
    setTimeout(() => setAvisos((a) => a.filter((x) => x.id !== id)), 4000)
  }, [])

  return (
    <ContextoAvisos.Provider value={avisar}>
      {children}
      <div className="avisos" role="status" aria-live="polite">
        {avisos.map((a) => (
          <div key={a.id} className={`aviso aviso-${a.tipo}`}>
            {a.texto}
          </div>
        ))}
      </div>
    </ContextoAvisos.Provider>
  )
}
