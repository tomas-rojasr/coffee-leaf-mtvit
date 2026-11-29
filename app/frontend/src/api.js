// Funciones de análisis que usan las vistas. La app analiza dentro del dispositivo, sin servidor ni
// internet, y guarda el historial en el teléfono (motor/local.js).
// El modo técnico y el motor "servidor" (backend FastAPI) se quitaron de la app del cliente el
// 2026-11-18; están en app/respaldo_modo_tecnico/ (ver su README para volver a integrarlos).
export {
  analizar,
  borrarHistorial,
  borrarModelos,
  completarSinConexion,
  descargarModelos,
  detalle,
  eliminar,
  estado,
  historial,
  MODELOS,
  urlCsv,
} from './motor/local'
