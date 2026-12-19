/**
 * Build the analysis worker of "Мой файл" as one static, content-hashed script.
 * Transpiles src/workers/analysis.ts and every module it imports with the project's TypeScript,
 * wraps them in a small CommonJS-style module table and writes public/worker.<sha256:10>.js
 * (older worker files are removed) and src/lib/upload/worker-manifest.ts with WORKER_URL.
 * The same file is inlined by the offline build as window.__PRILIV_WORKER_SRC__.
 * Usage: node scripts/worker.mjs [--check]  (--check only verifies that the files are current).
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const entry = 'src/workers/analysis.ts'
const manifestPath = join(root, 'src/lib/upload/worker-manifest.ts')

/** Resolve an import specifier of one module to a project-relative .ts path. */
function resolveSpec(from, spec) {
  const base = spec.startsWith('@/') ? join(root, 'src', spec.slice(2)) : resolve(dirname(join(root, from)), spec)
  for (const cand of [base + '.ts', base + '.tsx', join(base, 'index.ts')]) if (existsSync(cand)) return relative(root, cand)
  throw new Error(`cannot resolve ${spec} from ${from}`)
}

/** Transpile the entry and its imports; returns the bundle text. */
export function bundle() {
  const modules = new Map(), queue = [entry]
  while (queue.length) {
    const id = queue.shift()
    if (modules.has(id)) continue
    const out = ts.transpileModule(readFileSync(join(root, id), 'utf8'), {
      fileName: id,
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, removeComments: true, esModuleInterop: false, isolatedModules: true },
    }).outputText
    const deps = {}
    for (const m of out.matchAll(/require\("([^"]+)"\)/g)) { deps[m[1]] = resolveSpec(id, m[1]); queue.push(deps[m[1]]) }
    modules.set(id, { code: out, deps })
  }
  const defs = [...modules].sort(([a], [b]) => a.localeCompare(b)).map(([id, m]) =>
    `${JSON.stringify(id)}: [function (exports, require) {\n${m.code}\n}, ${JSON.stringify(m.deps)}]`).join(',\n')
  return `"use strict";\n(() => {\nconst defs = {\n${defs}\n};\nconst cache = {};\nfunction load(id) {\n  if (cache[id]) return cache[id].exports;\n  const m = { exports: {} };\n  cache[id] = m;\n  const [fn, deps] = defs[id];\n  fn.call(m.exports, m.exports, (s) => load(deps[s]));\n  return m.exports;\n}\nload(${JSON.stringify(entry)});\n})();\n`
}

/** File name and manifest text for a bundle. */
export function names(code) {
  const hash = createHash('sha256').update(code).digest('hex').slice(0, 10)
  const file = `worker.${hash}.js`
  return { file, manifest: `/** URL of the analysis worker of "Мой файл", written by scripts/worker.mjs. */\nexport const WORKER_URL = '/${file}'\n` }
}

/** True when public/ and the manifest hold exactly the current bundle. */
export function isCurrent() {
  const code = bundle(), { file, manifest } = names(code)
  const pub = join(root, 'public', file)
  return existsSync(pub) && readFileSync(pub, 'utf8') === code && existsSync(manifestPath) && readFileSync(manifestPath, 'utf8') === manifest
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (process.argv.includes('--check')) {
    if (!isCurrent()) { console.error('worker bundle is stale: run node scripts/worker.mjs'); process.exit(1) }
    console.log('worker bundle is current')
  } else {
    const code = bundle(), { file, manifest } = names(code)
    for (const old of readdirSync(join(root, 'public')).filter(n => /^worker\.[0-9a-f]{10}\.js$/.test(n) && n !== file)) rmSync(join(root, 'public', old))
    writeFileSync(join(root, 'public', file), code)
    writeFileSync(manifestPath, manifest)
    console.log('worker', file, code.length, 'bytes')
  }
}
