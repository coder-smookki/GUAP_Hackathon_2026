/** Write Brotli (quality 11) and gzip (level 9) sidecars for text files of the static export in out/. */
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { brotliCompressSync, constants, gzipSync } from 'node:zlib'

const root = new URL('../out/', import.meta.url).pathname
const text = /\.(html|js|css|json|txt|svg)$/
let files = 0, raw = 0, br = 0
const walk = (dir) => {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) { walk(path); continue }
    if (!text.test(name)) continue
    const buf = readFileSync(path)
    const b = brotliCompressSync(buf, { params: { [constants.BROTLI_PARAM_QUALITY]: 11, [constants.BROTLI_PARAM_SIZE_HINT]: buf.length } })
    writeFileSync(path + '.br', b)
    writeFileSync(path + '.gz', gzipSync(buf, { level: 9 }))
    files++; raw += buf.length; br += b.length
  }
}
walk(root)
console.log(`compressed ${files} files: ${raw} -> ${br} bytes with Brotli`)
