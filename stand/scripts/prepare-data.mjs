/**
 * Copy the stand data into the Next.js app without editing it.
 * Reads the packed scripts of the original stand (window.SIGNALS, EVIDENCE, CASES, ENVELOPES),
 * writes content-hashed JSON to public/data (the combined signals file plus one file per record, so the
 * first frame waits only for the real record), copies the verified lossless FLAC tracks
 * to public/audio, copies the data credits byte for byte to public/Data-Credits.txt and writes src/generated/manifest.ts with the hashed URLs.
 *
 * The four original files are the competition evidence and stay byte-identical to the packed
 * scripts. Post-final experiment exports are a separate layer: every JSON listed in
 * RESEARCH_EXPORTS that exists in <IMPROVEMENTS_DIR>/stand is validated as a JSON object,
 * hash-copied to public/data and listed in RESEARCH_URLS. A missing or unreadable export is
 * reported and skipped, so the build and the page keep working without it.
 *
 * Locations, overridable through environment variables:
 * - STAND_DIR: folder with Source/ui (packed stand scripts, Data-Credits.txt) and Deploy/site/a
 *   (hashed FLAC tracks); default is the sibling folder ../Stand next to this project.
 * - IMPROVEMENTS_DIR: run root whose stand/ folder holds the experiment exports; default is
 *   ~/NeuroArt-build/improvements/20261219-1725 under the current user's home directory.
 * Strings inside the copied exports have the home directory replaced by "~".
 */
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import vm from 'node:vm'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const stand = resolve(process.env.STAND_DIR || join(root, '..', 'Stand'))
const ui = join(stand, 'Source', 'ui')
const flacDir = join(stand, 'Deploy', 'site', 'a')
for (const [dir, what] of [[ui, 'Source/ui'], [flacDir, 'Deploy/site/a']]) {
  if (!existsSync(dir)) throw new Error(`stand sources not found: ${what} is missing in ${stand}. Set STAND_DIR to the folder that contains Source/ui and Deploy/site/a (and IMPROVEMENTS_DIR to the run root with stand/*.json).`)
}
const tracks = ['real.wav', 'real-a.wav', 'real-b.wav', 'dream.wav', 'dream-a.wav', 'dream-b.wav']
const improvements = resolve(process.env.IMPROVEMENTS_DIR || join(homedir(), 'NeuroArt-build', 'improvements', '20261219-1725'))
const RESEARCH_EXPORTS = ['archive', 'states', 'forecast', 'synth', 'm1']
const RESEARCH_LIMIT = 8 * 1024 * 1024

const window = {}
for (const name of ['assets.js', 'data.js', 'evidence.js', 'cases.js']) {
  vm.runInNewContext(readFileSync(join(ui, name), 'utf8'), { window })
}
for (const key of ['SIGNALS', 'EVIDENCE', 'CASES', 'ENVELOPES']) {
  if (!window[key]) throw new Error(`missing window.${key}`)
}

const hash = (buf) => createHash('sha256').update(buf).digest('hex').slice(0, 10)
for (const dir of ['public/data', 'public/audio', 'src/generated']) {
  rmSync(join(root, dir), { recursive: true, force: true })
  mkdirSync(join(root, dir), { recursive: true })
}

const data = {}
for (const [key, value] of Object.entries({ signals: window.SIGNALS, evidence: window.EVIDENCE, cases: window.CASES, envelopes: window.ENVELOPES,
  signalReal: window.SIGNALS[0], signalSynthetic: window.SIGNALS[1] })) {
  if (value === undefined) throw new Error(`missing data for ${key}`)
  const buf = Buffer.from(JSON.stringify(value))
  const name = { signalReal: 'signal-real', signalSynthetic: 'signal-synthetic' }[key] ?? key
  const file = `${name}.${hash(buf)}.json`
  writeFileSync(join(root, 'public/data', file), buf)
  data[key] = `/data/${file}`
}

copyFileSync(join(ui, 'Data-Credits.txt'), join(root, 'public', 'Data-Credits.txt'))

const flacs = readdirSync(flacDir).filter((f) => f.endsWith('.flac'))
const audio = {}
for (const track of tracks) {
  const stem = track.replace('.wav', '')
  const match = flacs.filter((f) => f.startsWith(stem + '.') && /^[^.]+\.[0-9a-f]{10}\.flac$/.test(f))
  if (match.length !== 1) throw new Error(`expected one FLAC for ${track}, found ${match.length}; run Stand/Source/build_web.py`)
  copyFileSync(join(flacDir, match[0]), join(root, 'public/audio', match[0]))
  audio[track] = `/audio/${match[0]}`
}

/** Replace the absolute home directory inside a string by "~", so no personal path reaches the site. */
const home = homedir()
const stripHome = (s) => (home && s.includes(home) ? s.split(home).join('~') : s)

/**
 * Copy one post-final experiment export if it exists and parses as a JSON object.
 * Returns the hashed URL and a short record for the manifest, or null with the reason logged.
 */
function researchExport(name) {
  const file = join(improvements, 'stand', name + '.json')
  if (!existsSync(file)) { console.log(`research ${name}: not found, the page shows the fallback`); return null }
  const buf = readFileSync(file)
  if (buf.length > RESEARCH_LIMIT) { console.warn(`research ${name}: ${buf.length} bytes exceeds ${RESEARCH_LIMIT}, skipped`); return null }
  let parsed
  try { parsed = JSON.parse(buf.toString('utf8')) } catch (e) { console.warn(`research ${name}: invalid JSON (${e.message}), skipped`); return null }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) { console.warn(`research ${name}: not a JSON object, skipped`); return null }
  const compact = Buffer.from(JSON.stringify(parsed, (k, v) => (typeof v === 'string' ? stripHome(v) : v)))
  const out = `research-${name}.${hash(compact)}.json`
  writeFileSync(join(root, 'public/data', out), compact)
  return { url: `/data/${out}`, info: { bytes: compact.length, sha256: createHash('sha256').update(buf).digest('hex') } }
}

const research = {}
const researchInfo = {}
for (const name of RESEARCH_EXPORTS) {
  const r = researchExport(name)
  if (r) { research[name] = r.url; researchInfo[name] = r.info }
}

writeFileSync(join(root, 'src/generated/manifest.ts'),
  '/** Hashed URLs of the stand data, written by scripts/prepare-data.mjs. */\n' +
  `export const DATA_URLS = ${JSON.stringify(data, null, 1)} as const\n` +
  `export const AUDIO_URLS: Record<string, string> = ${JSON.stringify(audio, null, 1)}\n` +
  '/** Post-final experiment exports found at build time; a missing name means the export was not collected. */\n' +
  `export const RESEARCH_URLS: Partial<Record<'archive' | 'states' | 'forecast' | 'synth' | 'm1', string>> = ${JSON.stringify(research, null, 1)}\n` +
  '/** Size and SHA-256 of each source export, for the provenance line under the charts. */\n' +
  `export const RESEARCH_INFO: Partial<Record<string, { bytes: number; sha256: string }>> = ${JSON.stringify(researchInfo, null, 1)}\n`)
console.log('data', data, 'audio', Object.keys(audio).length, 'research', Object.keys(research))
