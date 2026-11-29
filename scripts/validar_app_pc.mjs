// Pruebas de aceptación PA-01…PA-21 del documento (más PA-13b, borrar todo el historial) de requerimientos de CaféVisión, en el PC (Chromium headless,
// 390×844, como un teléfono). Cada prueba sigue los pasos de las pruebas de aceptación de los requerimientos de la app
// y comprueba su resultado esperado en la interfaz real (la app compilada en app/frontend/dist).
//
// Requisitos:
//   - La app servida en http://localhost:8091 (contexto seguro por ser localhost, con COOP/COEP):
//       python3 app/nucleo/servir.py --app --http --puerto 8091
//   - Playwright 1.62.1 instalado en una carpeta aparte (no es dependencia del repo): npm i playwright@1.62.1
//     y la ruta de su index.mjs en la variable PW.
// Uso: PW=/ruta/node_modules/playwright/index.mjs node scripts/validar_app_pc.mjs
// Salida: project_context/reports/validacion_app_pc.json (resultado de cada prueba) y capturas en
// outputs/app/validacion_pc/ (no versionadas).
// Referencias de Python (BITÁCORA): probarrr.jpeg con SAM da 4 hojas (Sana, Sana, Roya 14,19 %, Sana);
// cercospora2hojass.jpeg sobre fondo liso da 2 hojas.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const { chromium } = await import(process.env.PW ?? 'playwright')
const RAIZ = join(dirname(fileURLToPath(import.meta.url)), '..')
const BASE = process.env.BASE ?? 'http://localhost:8091/'
// Contra la app publicada: BASE=https://tomasrr-cafevision.static.hf.space/ y SUFIJO=_publica, para no pisar el
// informe ni las capturas de la prueba local.
const SUFIJO = process.env.SUFIJO ?? ''
const SALIDA = join(RAIZ, `outputs/app/validacion_pc${SUFIJO}`)
const INFORME = join(RAIZ, `project_context/reports/validacion_app_pc${SUFIJO}.json`)
const FOTO_LISO = join(RAIZ, 'fotos_hojas_web/cercospora2hojass.jpeg')
const FOTO_CAMPO = join(RAIZ, 'Fotos_hojas_finca/probarrr.jpeg')
mkdirSync(SALIDA, { recursive: true })
mkdirSync(dirname(INFORME), { recursive: true })

const nav = await chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] })
const ctx = await nav.newContext({ viewport: { width: 390, height: 844 }, acceptDownloads: true, permissions: ['camera'] })
const resultados = []
const errores = []
let p = await ctx.newPage()
const vigilar = (pag) => pag.on('pageerror', (e) => errores.push(String(e)))
vigilar(p)

async function prueba(codigo, nombre, fn) {
  const t0 = Date.now()
  const detalle = []
  const anotar = (cond, texto) => {
    detalle.push(`${cond ? 'ok' : 'FALLA'}: ${texto}`)
    if (!cond) throw new Error(texto)
  }
  try {
    await fn(anotar, detalle)
    resultados.push({ codigo, nombre, resultado: 'aprobada', segundos: +((Date.now() - t0) / 1000).toFixed(1), detalle })
  } catch (e) {
    detalle.push(`error: ${String(e.message ?? e).split('\n')[0]}`)
    resultados.push({ codigo, nombre, resultado: 'fallida', segundos: +((Date.now() - t0) / 1000).toFixed(1), detalle })
  }
  await p.screenshot({ path: join(SALIDA, `${codigo}.png`) }).catch(() => {})
  console.log(codigo, resultados.at(-1).resultado, detalle.join(' | '))
}

const ir = async (ruta) => {
  await p.goto(BASE + ruta)
  await p.waitForTimeout(600)
}
const aviso = (texto) => p.locator('.aviso', { hasText: texto }).first()
const elegirFoto = (ruta) => p.locator('input[type=file]:not([capture])').setInputFiles(ruta)
async function analizar(ruta, modo) {
  await ir('#/analizar')
  await elegirFoto(ruta)
  await p.locator('.selector-segmentado label', { hasText: modo }).click()
  await p.getByRole('button', { name: 'Analizar', exact: true }).click()
}
const hojasDelResultado = () =>
  p.locator('.tarjeta-hoja').evaluateAll((ts) =>
    ts.map((t) => ({ clase: t.querySelector('h3').textContent, sev: t.querySelector('.severidad-cifra strong').textContent, nivel: t.querySelector('.tarjeta-hoja-cabecera .chip').textContent })),
  )

// Estado limpio: sin modelos ni historial de corridas anteriores
await ir('#/')
await p.evaluate(async () => {
  for (const k of await caches.keys()) await caches.delete(k)
  await new Promise((r) => { const q = indexedDB.deleteDatabase('coffee-leaf'); q.onsuccess = q.onerror = q.onblocked = r })
  localStorage.clear()
})

await prueba('PA-17', 'Navegar entre las ventanas', async (ok) => {
  await ir('#/')
  for (const [nombre, ruta] of [['Analizar', '#/analizar'], ['Historial', '#/historial'], ['Modelo', '#/modelo'], ['Inicio', '#/']]) {
    await p.locator('nav a', { hasText: nombre }).click()
    await p.waitForTimeout(300)
    ok(p.url().endsWith(ruta) && (await p.locator('nav a[aria-current=page]').innerText()).includes(nombre), `${nombre} abre ${ruta} y queda marcada`)
  }
  await p.getByRole('button', { name: 'Analizar una foto' }).click()
  ok(p.url().endsWith('#/analizar'), '“Analizar una foto” abre Analizar')
  await p.locator('a.marca').click()
  ok(p.url().endsWith('#/'), 'el logo vuelve a Inicio')
  await p.getByRole('button', { name: 'Ver historial' }).click()
  ok(p.url().endsWith('#/historial'), '“Ver historial” abre Historial')
})

await prueba('PA-15', 'Cambiar el idioma', async (ok) => {
  await ir('#/')
  await p.getByRole('button', { name: 'EN', exact: true }).click()
  ok((await p.locator('nav').innerText()).includes('Analyze'), 'la navegación pasa a inglés')
  await p.reload()
  await p.waitForTimeout(500)
  ok((await p.locator('nav').innerText()).includes('Analyze') && (await p.evaluate(() => document.documentElement.lang)) === 'en', 'el idioma se conserva al reabrir')
  await p.getByRole('button', { name: 'ES', exact: true }).click()
  ok((await p.locator('nav').innerText()).includes('Analizar'), 'vuelve a español')
})

await prueba('PA-16', 'Cambiar el tema', async (ok) => {
  await ir('#/')
  const antes = await p.evaluate(() => document.documentElement.dataset.tema)
  await p.locator('.boton-tema').click()
  const despues = await p.evaluate(() => document.documentElement.dataset.tema)
  ok(antes !== despues, `el tema cambia de ${antes} a ${despues}`)
  await p.reload()
  await p.waitForTimeout(500)
  ok((await p.evaluate(() => document.documentElement.dataset.tema)) === despues, 'el tema se conserva al reabrir')
  await p.locator('.boton-tema').click()
})

await prueba('PA-04', 'Descargar los modelos y preparar el uso sin conexión', async (ok) => {
  await ir('#/analizar')
  ok(await p.locator('.tarjeta.preparacion').isVisible(), 'sin modelos aparece la tarjeta de descarga')
  await elegirFoto(FOTO_LISO)
  ok(await p.getByRole('button', { name: 'Analizar', exact: true }).isDisabled(), '“Analizar” está deshabilitado sin modelos')
  await p.getByRole('button', { name: /Descargar modelos/ }).click()
  await p.locator('label[for=barra-descarga]', { hasText: 'MB' }).waitFor({ timeout: 60_000 })
  ok(true, `avance visible: ${await p.locator('label[for=barra-descarga]').innerText()}`)
  await p.locator('.estado-sin-conexion.lista').waitFor({ timeout: 300_000 })
  ok((await p.locator('.estado-sin-conexion').innerText()).includes('Lista para usar sin internet'), 'aparece “Lista para usar sin internet”')
})

await prueba('PA-01', 'Cargar una imagen desde el dispositivo', async (ok) => {
  await ir('#/analizar')
  await elegirFoto(FOTO_LISO)
  ok(await p.locator('.escenario-foto').isVisible(), 'la foto elegida aparece con sus controles')
  ok(await p.getByRole('button', { name: 'Cambiar imagen' }).isVisible() && await p.getByRole('button', { name: 'Usar cámara' }).isVisible(), '“Cambiar” y “Cámara” están sobre la foto')
  const nombre = await p.locator('.escenario-foto').getAttribute('alt')
  await elegirFoto({ name: 'nota.txt', mimeType: 'text/plain', buffer: Buffer.from('no soy una imagen') })
  await aviso('El archivo no es una imagen').waitFor({ timeout: 5000 })
  ok((await p.locator('.escenario-foto').getAttribute('alt')) === nombre, 'un archivo que no es imagen muestra el aviso y no cambia la foto')
  const b64 = readFileSync(FOTO_CAMPO).toString('base64')
  await p.evaluate(async (datos) => {
    const bytes = Uint8Array.from(atob(datos), (c) => c.charCodeAt(0))
    const dt = new DataTransfer()
    dt.items.add(new File([bytes], 'soltada.jpeg', { type: 'image/jpeg' }))
    document.querySelector('.zona-carga').dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }))
  }, b64)
  await p.waitForTimeout(300)
  ok((await p.locator('.escenario-foto').getAttribute('alt')) === 'soltada.jpeg', 'una imagen soltada en la zona de carga queda elegida')
})

await prueba('PA-02', 'Capturar una imagen con la cámara', async (ok) => {
  await ir('#/analizar')
  await p.getByRole('button', { name: 'Usar cámara' }).click()
  const modal = p.getByRole('dialog', { name: 'Tomar foto' })
  await modal.waitFor()
  await p.waitForFunction(() => document.querySelector('.camara-video')?.videoWidth > 0, null, { timeout: 15_000 })
  ok(true, 'la ventana “Tomar foto” muestra el video')
  await modal.getByRole('button', { name: 'Capturar' }).click()
  await p.waitForTimeout(500)
  const alt = await p.locator('.escenario-foto').getAttribute('alt')
  ok(/^camara_\d+\.jpg$/.test(alt), `la captura queda como foto (${alt})`)
  await p.getByRole('button', { name: 'Usar cámara' }).click()
  await modal.waitFor()
  await p.waitForFunction(() => document.querySelector('.camara-video')?.videoWidth > 0, null, { timeout: 15_000 })
  await modal.getByRole('button', { name: 'Cancelar' }).click()
  await p.waitForTimeout(300)
  ok((await p.locator('.camara-video').count()) === 0 && (await p.locator('.escenario-foto').getAttribute('alt')) === alt, '“Cancelar” cierra la cámara sin cambiar la foto')
})

await prueba('PA-03', 'Elegir el tipo de fotografía', async (ok) => {
  await ir('#/analizar')
  await elegirFoto(FOTO_LISO)
  ok(await p.locator('.selector-segmentado input').first().isChecked(), '“Foto de campo” está elegido por defecto')
  const ayuda1 = await p.locator('.escenario-ayuda').innerText()
  await p.locator('.selector-segmentado label', { hasText: 'Hoja sobre fondo liso' }).click()
  const ayuda2 = await p.locator('.escenario-ayuda').innerText()
  ok(ayuda1.includes('varias hojas') && ayuda2.includes('superficie lisa'), 'la ayuda cambia con la opción')
})

let idLiso
await prueba('PA-05', 'Ejecutar el análisis y mostrar su avance (fondo liso)', async (ok) => {
  await analizar(FOTO_LISO, 'Hoja sobre fondo liso')
  const t0 = Date.now()
  await p.locator('.progreso-estado').waitFor({ timeout: 10_000 })
  ok(await p.locator('.progreso-escenario progress').count() === 1, `fase visible: ${await p.locator('.progreso-estado strong').innerText().catch(() => '—')}`)
  ok((await p.locator('.progreso-escenario .escenario-ayuda').innerText()).includes('segundos'), 'avisa que tarda unos segundos')
  await p.waitForURL(/#\/analisis\//, { timeout: 120_000 })
  idLiso = p.url().split('/').at(-1)
  ok((await aviso('Análisis listo').innerText()).includes('2 hojas'), `aviso “Análisis listo: 2 hojas” en ${((Date.now() - t0) / 1000).toFixed(1)} s`)
  ok((await p.locator('.resultado-metadatos').innerText()).includes('Hoja sobre fondo liso'), 'el resultado muestra el modo')
})

await prueba('PA-06', 'Separar las hojas de una foto de campo (SAM 2.1)', async (ok, d) => {
  await analizar(FOTO_CAMPO, 'Foto de campo')
  await p.locator('.progreso-estado').waitFor({ timeout: 10_000 })
  ok((await p.locator('.progreso-escenario .escenario-ayuda').innerText()).includes('cerca de un minuto'), 'avisa que tarda cerca de un minuto')
  const t0 = Date.now()
  await p.waitForURL(/#\/analisis\//, { timeout: 300_000 })
  d.push(`análisis en ${((Date.now() - t0) / 1000).toFixed(1)} s`)
  const hojas = await hojasDelResultado()
  d.push(`hojas: ${hojas.map((h) => `${h.clase} ${h.sev}`).join('; ')}`)
  ok(hojas.length === 4, '4 hojas, como en Python')
  ok(await p.locator('.visor-hoja').count() === 4, 'cada hoja aparece numerada con su contorno')
})

await prueba('PA-07', 'Identificar la enfermedad de cada hoja', async (ok) => {
  const hojas = await hojasDelResultado()
  const clases = hojas.map((h) => h.clase).sort().join(',')
  ok(clases === 'Roya,Sana,Sana,Sana', `clases ${clases} = Python (Sana, Sana, Roya, Sana)`)
  // Desde el 2026-11-29 ni las tarjetas ni el resumen muestran confianza (la de la hoja era la pureza de la lesión)
  ok(!/Confianza/.test(await p.locator('.tarjeta-hoja').first().innerText()) && !/imagen completa/i.test(await p.locator('.resumen-imagen').innerText()), 'sin confianza por hoja ni clasificación de la imagen completa')
  const ordenadas = await p.locator('.composicion ul').evaluateAll((uls) => uls.every((ul) => {
    const v = [...ul.querySelectorAll('li .tenue')].map((e) => parseFloat(e.textContent))
    return v.every((x, i) => i === 0 || v[i - 1] >= x)
  }))
  ok(ordenadas, '“Qué encontró en la imagen” va de mayor a menor')
})

await prueba('PA-08', 'Calcular la severidad y el nivel de daño', async (ok) => {
  const roya = (await hojasDelResultado()).find((h) => h.clase === 'Roya')
  ok(roya.sev === '14.19%', `severidad de la roya ${roya.sev} = Python (14,19 %)`)
  ok(roya.nivel === 'Moderada', `nivel ${roya.nivel}: 14,19 % está entre 5 % y 15 %`)
})

await prueba('PA-09', 'Visualizar el resultado por hoja', async (ok) => {
  const capa = p.locator('.visor-lienzo img').nth(1)
  const [lesiones, hojas] = [p.locator('.interruptor input').nth(0), p.locator('.interruptor input').nth(1)]
  await lesiones.uncheck()
  ok(await p.locator('.visor-lienzo img').count() === 1, '“Lesiones” oculta la capa de lesiones')
  await lesiones.check()
  await hojas.uncheck()
  ok(await p.locator('.visor-lienzo svg').count() === 0, '“Hojas” oculta los contornos')
  await hojas.check()
  await p.locator('.deslizador input').fill('0.3')
  ok((await capa.evaluate((e) => e.style.opacity)) === '0.3', '“Opacidad” cambia la transparencia')
  await p.locator('.visor-hoja').nth(2).click()
  await p.waitForTimeout(400)
  ok(await p.locator('#hoja-3.activa').count() === 1, 'tocar la hoja 3 en la foto resalta su tarjeta')
})

await prueba('PA-10', 'Información del diagnóstico y recomendación', async (ok) => {
  // textContent: innerText aplica text-transform (las etiquetas se ven en mayúsculas)
  const tarjetas = await p.locator('.tarjeta-hoja').evaluateAll((ts) => ts.map((t) => t.textContent))
  ok(tarjetas.every((t) => t.includes('Qué significa') && t.includes('Qué hacer ahora')), 'cada tarjeta tiene “Qué significa” y “Qué hacer ahora”')
  ok(tarjetas.some((t) => t.includes('Daño moderado.')) && tarjetas.some((t) => t.includes('Continúe con el monitoreo periódico del lote.')), 'la recomendación corresponde al nivel (moderada y sana)')
  ok((await p.locator('.aviso-diagnostico').innerText()).includes('técnico agrónomo'), 'aviso orientativo en el encabezado')
})

await prueba('PA-14', 'Exportar los resultados', async (ok, d) => {
  const [csv] = await Promise.all([p.waitForEvent('download'), p.getByRole('button', { name: 'Exportar CSV' }).click()])
  const texto = readFileSync(await csv.path(), 'utf8').trim().split(/\r?\n/)
  ok(texto.length === 5 && texto[0].startsWith('id,fecha,archivo'), `CSV con encabezado y 4 filas (${csv.suggestedFilename()})`)
  const [pdf] = await Promise.all([p.waitForEvent('download', { timeout: 30_000 }), p.getByRole('button', { name: 'Reporte PDF' }).click()])
  const datos = readFileSync(await pdf.path())
  const paginas = (datos.toString('latin1').match(/\/Type \/Page[^s]/g) ?? []).length
  d.push(`PDF ${pdf.suggestedFilename()}, ${datos.length} bytes, ${paginas} páginas`)
  ok(datos.subarray(0, 5).toString() === '%PDF-' && paginas >= 1, 'se genera un PDF válido (sin hoja de compartir en el PC, se descarga)')
  writeFileSync(join(SALIDA, 'reporte.pdf'), datos)
})

await prueba('PA-11', 'Guardar el análisis en el dispositivo', async (ok) => {
  await p.close()
  p = await ctx.newPage()
  vigilar(p)
  await ir('#/historial')
  ok(await p.locator('.tarjeta-historial').count() === 2, 'los dos análisis siguen en el historial al reabrir')
})

await prueba('PA-12', 'Consultar el historial', async (ok) => {
  await ir('#/historial')
  await p.locator('input[type=search]').fill('cercospora')
  ok(await p.locator('.tarjeta-historial').count() === 1, 'la búsqueda “cercospora” deja un análisis')
  await p.locator('input[type=search]').fill('')
  await p.locator('.filtros select').selectOption('Rust')
  ok(await p.locator('.tarjeta-historial').count() === 1, 'el filtro Roya deja el análisis con roya')
  await p.locator('input[type=search]').fill('zzz')
  ok((await p.locator('.estado-vacio').innerText()).includes('No hay análisis que coincidan'), 'sin coincidencias aparece el mensaje')
  await p.getByRole('button', { name: 'Limpiar filtros' }).click()
  ok(await p.locator('.tarjeta-historial').count() === 2, '“Limpiar filtros” vuelve a mostrar todos')
  // la miniatura tiene la misma etiqueta accesible que el botón: se usa el botón de las acciones
  await p.locator('.tarjeta-historial').first().locator('.acciones').getByRole('button', { name: 'Ver detalle' }).click()
  await p.waitForURL(/#\/analisis\//, { timeout: 10_000 })
  await p.locator('.tarjeta-hoja').first().waitFor({ timeout: 10_000 })
  ok(/#\/analisis\//.test(p.url()) && (await p.locator('.tarjeta-hoja').count()) > 0, '“Ver detalle” abre el resultado guardado')
})

await prueba('PA-13', 'Eliminar un análisis', async (ok) => {
  await ir(`#/analisis/${idLiso}`)
  p.once('dialog', (dl) => dl.dismiss())
  await p.getByRole('button', { name: 'Eliminar', exact: true }).click()
  await p.waitForTimeout(400)
  ok(p.url().includes(idLiso), 'al cancelar, el análisis sigue')
  p.once('dialog', (dl) => dl.accept())
  await p.getByRole('button', { name: 'Eliminar', exact: true }).click()
  await p.waitForURL(/#\/historial/)
  await aviso('Análisis eliminado').waitFor({ timeout: 5000 })
  await p.reload()
  await p.waitForTimeout(600)
  ok(await p.locator('.tarjeta-historial').count() === 1, 'al confirmar desaparece, también al reabrir')
})

await prueba('PA-18', 'Consultar la información del modelo', async (ok) => {
  await ir('#/modelo')
  ok(await p.locator('.metrica').count() === 5, 'cinco métricas (exactitud, F1, mIoU, error de severidad, Score)')
  const texto = await p.locator('.modelo').innerText()
  const estados = await p.locator('.estados').innerText()
  ok(texto.includes('En este dispositivo (CPU), sin internet') && /Diagnóstico \(PVTv2\)\s*Guardado/.test(estados) && /Separación de hojas \(SAM 2\)\s*Guardado/.test(estados), '“Dónde se analiza” con los modelos guardados (etiquetas “Guardado”)')
  ok(/Uso sin internet\s*Lista/.test(estados) && (await p.locator('.estado-pendiente').count()) === 0, '“Uso sin internet” con la etiqueta “Lista”, nada pendiente')
})

await prueba('PA-21', 'Instalar y abrir sin conexión', async (ok, d) => {
  const manifiesto = await p.evaluate(async () => {
    const r = await fetch(document.querySelector('link[rel=manifest]').href)
    return r.json()
  })
  d.push(`manifiesto: ${manifiesto.name}, ${manifiesto.icons?.length ?? 0} íconos, display ${manifiesto.display}`)
  ok(manifiesto.icons?.length > 0 && Boolean(manifiesto.name), 'manifiesto con nombre e íconos (instalable)')
  ok(await p.evaluate(() => Boolean(navigator.serviceWorker.controller)), 'service worker activo')
  await p.close()
  await ctx.setOffline(true)
  p = await ctx.newPage()
  vigilar(p)
  await ir('#/historial')
  ok((await p.locator('.marca-nombre').innerText()).includes('Café') && (await p.locator('.tarjeta-historial').count()) === 1, 'sin conexión abre y muestra el historial')
  await analizar(FOTO_LISO, 'Hoja sobre fondo liso')
  await p.waitForURL(/#\/analisis\//, { timeout: 120_000 })
  ok((await hojasDelResultado()).length === 2, 'sin conexión analiza una foto (2 hojas)')
  await ctx.setOffline(false)
})

await prueba('PA-19', 'Eliminar los modelos guardados', async (ok) => {
  await ir('#/modelo')
  await p.getByRole('button', { name: 'Eliminar modelos' }).click()
  const dialogo = p.locator('dialog.dialogo')
  ok(await dialogo.isVisible() && (await p.evaluate(() => document.activeElement.textContent)) === 'Cancelar', 'el diálogo se abre con el foco en “Cancelar”')
  await dialogo.getByRole('button', { name: 'Cancelar' }).click()
  await p.waitForTimeout(400)
  ok(/Diagnóstico \(PVTv2\)\s*Guardado/.test(await p.locator('.estados').innerText()), 'al cancelar, los modelos siguen')
  await p.getByRole('button', { name: 'Eliminar modelos' }).click()
  await dialogo.getByRole('button', { name: 'Eliminar', exact: true }).click()
  await aviso('Modelos eliminados').waitFor({ timeout: 10_000 })
  await ir('#/analizar')
  ok(await p.locator('.tarjeta.preparacion').isVisible(), 'Analizar vuelve a pedir la descarga')
  await ir('#/historial')
  ok(await p.locator('.tarjeta-historial').count() === 2, 'el historial sigue completo')
  // se dejan los modelos como estaban, para el resto del uso
  await ir('#/analizar')
  await p.getByRole('button', { name: /Descargar modelos/ }).click()
  await p.locator('.estado-sin-conexion.lista').waitFor({ timeout: 300_000 })
})

await prueba('PA-20', 'Mostrar avisos del sistema', async (ok) => {
  const vistos = resultados.filter((r) => ['PA-01', 'PA-05', 'PA-13', 'PA-19'].includes(r.codigo) && r.resultado === 'aprobada').map((r) => r.codigo)
  ok(vistos.length === 4, `avisos de error (PA-01) y de confirmación (PA-05, PA-13, PA-19) aparecieron: ${vistos.join(', ')}`)
  const zona = p.locator('.avisos')
  ok((await zona.getAttribute('role')) === 'status' && (await zona.getAttribute('aria-live')) === 'polite', 'la zona de avisos se anuncia a los lectores de pantalla')
})

// No está en la Tabla 56 del documento: se agregó el 2026-11-29, con la app ya publicada. Va al final porque deja el
// historial vacío.
await prueba('PA-13b', 'Borrar todo el historial', async (ok) => {
  await ir('#/historial')
  ok((await p.locator('.historial-cabecera').innerText()).includes('solo se guarda en este dispositivo'), 'el historial dice que vive solo en este dispositivo')
  const antes = await p.locator('.tarjeta-historial').count()
  await p.getByRole('button', { name: 'Borrar todo el historial' }).click()
  const dialogo = p.locator('dialog.dialogo')
  ok(await dialogo.isVisible() && (await p.evaluate(() => document.activeElement.textContent)) === 'Cancelar', 'el diálogo se abre con el foco en “Cancelar”')
  await dialogo.getByRole('button', { name: 'Cancelar' }).click()
  await p.waitForTimeout(400)
  ok(antes > 0 && (await p.locator('.tarjeta-historial').count()) === antes, `al cancelar, siguen los ${antes} análisis`)
  await p.getByRole('button', { name: 'Borrar todo el historial' }).click()
  await dialogo.getByRole('button', { name: 'Borrar todo', exact: true }).click()
  await aviso('Historial borrado').waitFor({ timeout: 5000 })
  await p.reload()
  await p.waitForTimeout(600)
  ok((await p.locator('.tarjeta-historial').count()) === 0 && (await p.getByText('Todavía no hay análisis guardados.').isVisible()), 'al confirmar queda vacío, también al reabrir')
  ok((await p.getByRole('button', { name: 'Borrar todo el historial' }).count()) === 0, 'sin análisis no se muestra el botón')
})

await nav.close()
resultados.sort((a, b) => a.codigo.localeCompare(b.codigo))
const informe = {
  fecha: new Date().toISOString(),
  navegador: `Chromium headless (Playwright ${process.env.PW ? 'externo' : ''}), 390×844`,
  app: JSON.parse(readFileSync(join(RAIZ, 'app/frontend/dist/precache.json'), 'utf8')).version,
  aprobadas: resultados.filter((r) => r.resultado === 'aprobada').length,
  total: resultados.length,
  errores_de_pagina: errores,
  resultados,
}
writeFileSync(INFORME, JSON.stringify(informe, null, 1) + '\n')
console.log(`\n${informe.aprobadas} de ${informe.total} aprobadas; errores de página: ${errores.length}`)
