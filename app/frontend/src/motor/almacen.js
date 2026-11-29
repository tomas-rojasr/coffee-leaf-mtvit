// Historial en el teléfono (IndexedDB): un registro por análisis y sus imágenes como Blob
// (original, capa de lesiones y miniatura). Nada sale del teléfono.
const BD = 'coffee-leaf'
const VERSION = 1
const ANALISIS = 'analisis'
const ARCHIVOS = 'archivos'

let abierta = null

function abrir() {
  abierta ??= new Promise((resolver, rechazar) => {
    const pedido = indexedDB.open(BD, VERSION)
    pedido.onupgradeneeded = () => {
      const bd = pedido.result
      if (!bd.objectStoreNames.contains(ANALISIS)) bd.createObjectStore(ANALISIS, { keyPath: 'id' })
      if (!bd.objectStoreNames.contains(ARCHIVOS)) bd.createObjectStore(ARCHIVOS)
    }
    pedido.onsuccess = () => resolver(pedido.result)
    pedido.onerror = () => {
      abierta = null
      rechazar(pedido.error)
    }
  })
  return abierta
}

// Ejecuta `trabajo(almacenes)` en una transacción y espera a que termine
async function transaccion(almacenes, modo, trabajo) {
  const bd = await abrir()
  return new Promise((resolver, rechazar) => {
    const tx = bd.transaction(almacenes, modo)
    let resultado
    tx.oncomplete = () => resolver(resultado)
    tx.onerror = () => rechazar(tx.error)
    tx.onabort = () => rechazar(tx.error ?? new Error('transacción abortada'))
    const pedido = trabajo(...almacenes.map((a) => tx.objectStore(a)))
    if (pedido) pedido.onsuccess = () => (resultado = pedido.result)
  })
}

const NOMBRES = ['original', 'lesiones', 'miniatura']

/** Guarda un análisis y sus imágenes ({original, lesiones, miniatura}: Blob) en una sola transacción. */
export function guardar(registro, imagenes) {
  return transaccion([ANALISIS, ARCHIVOS], 'readwrite', (analisis, archivos) => {
    for (const n of NOMBRES) archivos.put(imagenes[n], `${registro.id}/${n}`)
    analisis.put(registro)
  })
}

export const todos = () => transaccion([ANALISIS], 'readonly', (a) => a.getAll())

export const uno = (id) => transaccion([ANALISIS], 'readonly', (a) => a.get(id))

export const imagen = (id, nombre) => transaccion([ARCHIVOS], 'readonly', (a) => a.get(`${id}/${nombre}`))

export function borrar(id) {
  return transaccion([ANALISIS, ARCHIVOS], 'readwrite', (analisis, archivos) => {
    for (const n of NOMBRES) archivos.delete(`${id}/${n}`)
    analisis.delete(id)
  })
}

/** Borra todos los análisis y sus imágenes de este dispositivo. */
export function borrarTodo() {
  return transaccion([ANALISIS, ARCHIVOS], 'readwrite', (analisis, archivos) => {
    archivos.clear()
    analisis.clear()
  })
}
