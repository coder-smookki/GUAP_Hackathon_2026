/**
 * Build the Content-Security-Policy for the static export: inline scripts that Next.js writes
 * into the HTML are allowed only by their SHA-256 hashes; the analysis worker of "Мой файл" is a
 * same-origin static file (worker-src 'self', no blob: and no eval). Fails when the worker bundle
 * in out/ is missing or stale. Writes deploy/csp.caddy and deploy/csp.txt.
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { isCurrent } from './worker.mjs'

const out = new URL('../out/', import.meta.url).pathname
const deploy = new URL('../deploy/', import.meta.url).pathname
if (!isCurrent()) { console.error('worker bundle is stale: run node scripts/worker.mjs before next build'); process.exit(1) }
const workerUrl = /WORKER_URL = '([^']+)'/.exec(readFileSync(new URL('../src/lib/upload/worker-manifest.ts', import.meta.url), 'utf8'))[1]
if (!existsSync(out + workerUrl.slice(1))) { console.error('worker file missing in out/: ' + workerUrl); process.exit(1) }
const hashes = new Set()
for (const name of readdirSync(out).filter(n => n.endsWith('.html'))) {
  const html = readFileSync(out + name, 'utf8')
  for (const m of html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)) {
    hashes.add("'sha256-" + createHash('sha256').update(m[1], 'utf8').digest('base64') + "'")
  }
}
const csp = ["default-src 'none'", "script-src 'self' " + [...hashes].join(' '), "style-src 'self' 'unsafe-inline'", "img-src 'self' data:",
  "media-src 'self' blob:", "connect-src 'self'", "worker-src 'self'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'"].join('; ')
writeFileSync(deploy + 'csp.txt', csp + '\n')
writeFileSync(deploy + 'csp.caddy', `header Content-Security-Policy "${csp}"\n`)
console.log('inline script hashes', hashes.size)
