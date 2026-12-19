/**
 * Build one self-contained HTML file from the static export in out/ for showing the stand
 * from file:// without a network or a server.
 *
 * Usage: node scripts/offline.mjs [output.html] [export dir]
 * (defaults: offline/Priliv-offline.html and out/).
 *
 * - Data JSON, audio FLAC and the stylesheet become data: URIs; every hashed URL string is
 *   replaced in the HTML, in the React Server Components payload and in the JS chunks, and
 *   each replacement is counted so a missing asset stops the build.
 * - JS chunks are inlined at the end of <body>: first those of index.html in their original
 *   order, then the lazily loaded ones of the chunk folder. The Turbopack chunk header
 *   `document.currentScript` is replaced by the chunk path so the runtime registers the chunk
 *   under its usual URL; an inert `<script type="text/plain" async src=...>` in <head> keeps the
 *   URL discoverable for the runtime and for React, which therefore never fetch it. Every
 *   stylesheet of the chunk folder becomes a data: URI wherever its path appears; a stylesheet
 *   that only lazily loaded code requests is linked up front as a data: URI, next to an inert
 *   `<link rel="stylesheet" type="text/plain" href=...>` that the runtime finds instead of fetching.
 * - The upload worker source is passed in `window.__PRILIV_WORKER_SRC__` (blob: worker) and
 *   Data-Credits.txt in `window.__PRILIV_CREDITS__`.
 * - A Content-Security-Policy meta tag allows inline scripts only by their SHA-256 hashes and
 *   data:/blob: only where the offline file needs them; nothing may load from a network.
 */
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const out = resolve(process.argv[3] || join(root, 'out'))
const target = resolve(process.argv[2] || join(root, 'offline', 'Priliv-offline.html'))

const fail = (msg) => { console.error('offline: ' + msg); process.exit(1) }
if (!existsSync(join(out, 'index.html'))) fail('out/index.html is missing; run npm run build first')

const types = { '.json': 'application/json', '.flac': 'audio/flac', '.css': 'text/css', '.txt': 'text/plain;charset=utf-8' }
const dataUri = (file) => {
  const ext = file.slice(file.lastIndexOf('.'))
  if (!types[ext]) fail('no MIME type for ' + file)
  return `data:${types[ext]};base64,${readFileSync(file).toString('base64')}`
}
const replaceAll = (text, from, to) => {
  const parts = text.split(from)
  return [parts.join(to), parts.length - 1]
}

let html = readFileSync(join(out, 'index.html'), 'utf8')

const assets = new Map()
for (const dir of ['data', 'audio']) {
  const full = join(out, dir)
  if (!existsSync(full)) continue
  for (const name of readdirSync(full)) {
    if (/\.(br|gz)$/.test(name) || statSync(join(full, name)).isDirectory()) continue
    assets.set(`/${dir}/${name}`, dataUri(join(full, name)))
  }
}

const chunkDir = join(out, '_next', 'static', 'chunks')
const styles = new Map()
for (const name of readdirSync(chunkDir).filter(n => n.endsWith('.css'))) {
  const css = readFileSync(join(chunkDir, name), 'utf8')
  if (/url\(\s*['"]?\//.test(css)) fail('stylesheet ' + name + ' references other files')
  styles.set('/_next/static/chunks/' + name, `data:text/css;base64,${Buffer.from(css).toString('base64')}`)
}
if (!html.includes('rel="stylesheet"')) fail('no stylesheet link found')

const chunkTags = [...html.matchAll(/<script src="(\/_next\/static\/chunks\/[^"]+\.js)" async=""><\/script>/g)]
if (!chunkTags.length) fail('no chunk scripts found')
const polyfills = [...html.matchAll(/<script src="\/_next\/static\/chunks\/([^"]+\.js)" noModule="">/g)].map(m => m[1])
const lazy = readdirSync(chunkDir).filter(n => n.endsWith('.js') && !polyfills.includes(n) && !chunkTags.some(([, s]) => s.endsWith('/' + n))).sort()
const sources = [...chunkTags.map(([, s]) => s), ...lazy.map(n => '/_next/static/chunks/' + n)]
const used = new Map([...assets.keys(), ...styles.keys()].map(k => [k, 0]))
const header = '"object"==typeof document?document.currentScript:void 0'

const inline = []
for (const src of sources) {
  let code = readFileSync(join(out, src), 'utf8')
  for (const [url, uri] of [...assets, ...styles]) {
    const [next, n] = replaceAll(code, url, uri)
    code = next
    used.set(url, used.get(url) + n)
  }
  const [withPath, headers] = replaceAll(code, header, JSON.stringify(src.replace('/_next/', '')))
  if (!/turbopack-[^/]*\.js$/.test(src) && headers !== 1) fail(`chunk ${src} has ${headers} currentScript headers`)
  code = withPath.replace(/<\/script/gi, '<\\/script').replace(/<!--/g, '<\\!--')
  inline.push(code)
}

for (const [url, uri] of [...styles, ...assets]) {
  const [next, n] = replaceAll(html, url, uri)
  html = next
  used.set(url, used.get(url) + n)
}
const unused = [...used].filter(([k, n]) => n === 0 && !inline.some(c => c.includes(k.replace('/_next/', '')))).map(([k]) => k)
if (unused.length) console.warn('offline: not referenced by the app, not embedded: ' + unused.join(', '))
const left = [html, ...inline].flatMap(t => [...t.matchAll(/["'`](\/(?:data|audio)\/[^"'`]*)/g)].map(m => m[1]))
if (left.length) fail('asset URLs left without an embedded copy: ' + [...new Set(left)].join(', '))

html = html.replace(/<link rel="preload"[^>]*href="\/_next\/[^"]*"[^>]*\/?>/g, '')
html = html.replace(/<script src="\/_next\/static\/chunks\/[^"]+\.js" noModule=""><\/script>/g, '')
for (const [tag, src] of chunkTags) html = html.replace(tag, () => `<script type="text/plain" async="" src="${src}"></script>`)
const lazyCss = [...styles.keys()].filter(k => !html.includes(styles.get(k)))
html = html.replace('</head>', () => lazy.map(n => `<script type="text/plain" async="" src="/_next/static/chunks/${n}"></script>`).join('')
  + lazyCss.map(k => `<link rel="stylesheet" type="text/plain" href="${k}"/><link rel="stylesheet" href="${styles.get(k)}"/>`).join('') + '</head>')
if (/<script src=/.test(html) || /<link(?![^>]*type="text\/plain")[^>]+href="\/_next/.test(html)) fail('a network script or link is left in the HTML')

const workerName = readdirSync(out).find(n => /^worker\.[0-9a-f]{10}\.js$/.test(n))
const boot = []
if (workerName) boot.push(`window.__PRILIV_WORKER_SRC__=${JSON.stringify(readFileSync(join(out, workerName), 'utf8')).replace(/</g, '\\u003c')}`)
else console.warn('offline: no worker.<hash>.js in out/; "Мой файл" stays unavailable offline')
if (existsSync(join(out, 'Data-Credits.txt'))) boot.push(`window.__PRILIV_CREDITS__=${JSON.stringify(readFileSync(join(out, 'Data-Credits.txt'), 'utf8')).replace(/</g, '\\u003c')}`)
else fail('out/Data-Credits.txt is missing')
const bootScript = boot.join(';\n')

html = html.replace('</body>', () => inline.map(c => `<script>${c}</script>`).join('') + '</body>')
html = html.replace('<meta charSet="utf-8"/>', () => `<meta charSet="utf-8"/><!--CSP--><script>${bootScript}</script>`)

const hashes = new Set()
for (const m of html.matchAll(/<script(?![^>]*\bsrc=)(?![^>]*type="text\/plain")[^>]*>([\s\S]*?)<\/script>/g)) {
  hashes.add(`'sha256-${createHash('sha256').update(m[1], 'utf8').digest('base64')}'`)
}
const csp = [
  "default-src 'none'", `script-src ${[...hashes].join(' ')}`, "style-src 'unsafe-inline' data:", "img-src data: blob:",
  "media-src data: blob:", "connect-src data: blob:", "worker-src blob:", "font-src data:", "base-uri 'none'", "form-action 'none'",
].join('; ')
html = html.replace('<!--CSP-->', () => `<meta http-equiv="Content-Security-Policy" content="${csp}"/>`)

mkdirSync(dirname(target), { recursive: true })
writeFileSync(target, html)
const sha = createHash('sha256').update(html).digest('hex')
console.log(JSON.stringify({ file: target, bytes: Buffer.byteLength(html), sha256: sha, chunks: inline.length, lazyChunks: lazy, lazyCss, inlineScripts: hashes.size, assets: Object.fromEntries(used), worker: workerName || null }, null, 1))
