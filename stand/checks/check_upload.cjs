/**
 * Browser check of the "Мой файл" source of Stand-Next (Chrome via playwright-core).
 * Usage: node check_upload.cjs [perf]
 *   STAND_URL  stand to test; default: Stand-Next/out served here with the CSP of deploy/csp.txt
 *              on a free port 8790-8799 (the real header, so the worker runs under the real policy)
 *   STAND_BASE in perf mode, an old build to compare page-load timing with (optional)
 *   STAND_OUT  folder of the build under test (default Stand-Next/out), STAND_CSP its CSP file (default deploy/csp.txt)
 *   R          results folder (default ~/NeuroArt-build/improvements/20261219-1725/upload)
 * Normal mode: parity of the worker with the Python reference (R/reference.py) on the sample CSV
 * and the open validation NPZ 304d4d18aa91 (read-only), every CSV error class, valid and malicious
 * NPZ, cancel, rapid switching, reopening the same file, one sound at a time, exports, the blob
 * worker of the offline build, and that no request, storage, URL or console carries file data.
 * Perf mode: 1 cold + 30 warm analyses of the sample CSV, memory, network bytes, skipped frames
 * and page-load timing; writes R/perf.json. Screenshots go to R/shots.
 */
const { chromium } = require('playwright-core')
const http = require('node:http'), fs = require('node:fs'), path = require('node:path'), os = require('node:os')
const zlib = require('node:zlib'), { execFileSync } = require('node:child_process')

const HOME = os.homedir()
const NEXT = path.join(__dirname, '..', '..', 'Stand-Next')
const R = process.env.R || path.join(HOME, 'NeuroArt-build/improvements/20261219-1725/upload')
const NPZ = path.join(HOME, 'NeuroArt-review/raw/m1/01_Visual_Audio/data/304d4d18aa91.npz')
const PY = process.env.PY || path.join(HOME, 'NeuroArt-review/venv/bin/python')
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const PERF = process.argv[2] === 'perf'
const OUT = process.env.STAND_OUT || path.join(NEXT, 'out')
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'priliv-upload-'))
const SHOTS = path.join(R, 'shots')
fs.mkdirSync(SHOTS, { recursive: true })
const rows = [], fails = []
const MARK = 'secret-name-7f3a'

/** Record one checked requirement. */
function check(req, what, ok, result) {
  rows.push({ req, what, ok: !!ok, result: String(result) })
  console.log((ok ? 'PASS ' : 'FAIL ') + req + ': ' + result)
  if (!ok) fails.push(req + ': ' + result)
}

/** Static server of out/ with the deploy CSP, precompressed files and byte ranges. */
function serve(root, csp) {
  const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.txt': 'text/plain; charset=utf-8', '.flac': 'audio/flac', '.svg': 'image/svg+xml' }
  const server = http.createServer((req, res) => {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname)
    if (p.endsWith('/')) p += 'index.html'
    let file = path.normalize(path.join(root, p))
    if (!file.startsWith(path.normalize(root))) { res.writeHead(403); return res.end() }
    if (!fs.existsSync(file) && fs.existsSync(file + '.html')) file += '.html'
    if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end() }
    let body = fs.readFileSync(file)
    const h = { 'Content-Type': types[path.extname(file)] || 'application/octet-stream', 'Content-Security-Policy': csp, 'X-Content-Type-Options': 'nosniff', 'Accept-Ranges': 'bytes' }
    const range = /^bytes=(\d*)-(\d*)$/.exec(String(req.headers.range || ''))
    if (range) {
      const a = range[1] ? +range[1] : body.length - +range[2], b = range[1] && range[2] ? Math.min(+range[2], body.length - 1) : body.length - 1
      h['Content-Range'] = `bytes ${a}-${b}/${body.length}`; body = body.subarray(a, b + 1); res.writeHead(206, h); return res.end(body)
    }
    if (String(req.headers['accept-encoding']).includes('br') && fs.existsSync(file + '.br')) { body = fs.readFileSync(file + '.br'); h['Content-Encoding'] = 'br' }
    res.writeHead(200, h); res.end(body)
  })
  return new Promise((resolve, reject) => {
    const tryPort = (port) => {
      if (port > 8799) return reject(new Error('no free port 8790-8799'))
      server.once('error', () => tryPort(port + 1))
      server.listen(port, '127.0.0.1', () => resolve({ server, url: `http://127.0.0.1:${port}/` }))
    }
    tryPort(8790)
  })
}

/** CRC-32 of a buffer. */
const crc = (b) => zlib.crc32(b) >>> 0

/** Build a ZIP from members {name, data, method, usize, crc}; sizes and CRC may be overridden for attacks. */
function zip(members) {
  const locals = [], central = []
  let offset = 0
  for (const m of members) {
    const name = Buffer.from(m.name), raw = m.data
    const data = m.method === 8 ? zlib.deflateRawSync(raw) : raw
    const c = m.crc ?? crc(raw), usize = m.usize ?? raw.length
    const lh = Buffer.alloc(30); lh.writeUInt32LE(0x04034b50, 0); lh.writeUInt16LE(20, 4); lh.writeUInt16LE(m.method || 0, 8)
    lh.writeUInt32LE(c, 14); lh.writeUInt32LE(data.length, 18); lh.writeUInt32LE(usize, 22); lh.writeUInt16LE(name.length, 26)
    const ch = Buffer.alloc(46); ch.writeUInt32LE(0x02014b50, 0); ch.writeUInt16LE(20, 4); ch.writeUInt16LE(20, 6); ch.writeUInt16LE(m.method || 0, 10)
    ch.writeUInt32LE(c, 16); ch.writeUInt32LE(data.length, 20); ch.writeUInt32LE(usize, 24); ch.writeUInt16LE(name.length, 28); ch.writeUInt32LE(offset, 42)
    locals.push(lh, name, data); central.push(ch, name)
    offset += 30 + name.length + data.length
  }
  const cd = Buffer.concat(central), end = Buffer.alloc(22)
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(members.length, 8); end.writeUInt16LE(members.length, 10); end.writeUInt32LE(cd.length, 12); end.writeUInt32LE(offset, 16)
  return Buffer.concat([...locals, cd, end])
}

/** A .npy v1.0 file. */
function npy(descr, shape, data, fortran = false) {
  let head = `{'descr': '${descr}', 'fortran_order': ${fortran ? 'True' : 'False'}, 'shape': (${shape.join(', ')}${shape.length === 1 ? ',' : ''}), }`
  const total = 10 + head.length + 1, pad = (64 - (total % 64)) % 64
  head += ' '.repeat(pad) + '\n'
  const h = Buffer.alloc(10); Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]).copy(h); h.writeUInt16LE(head.length, 8)
  return Buffer.concat([h, Buffer.from(head, 'latin1'), data])
}

/** Members of a stored NPZ, located through the central directory (numpy writes ZIP64 sizes in the local headers). */
function members(buf) {
  const out = {}
  const eocd = buf.lastIndexOf(Buffer.from([0x50, 0x4b, 5, 6]))
  let p = buf.readUInt32LE(eocd + 16)
  for (let k = 0; k < buf.readUInt16LE(eocd + 10); k++) {
    const csize = buf.readUInt32LE(p + 20), nlen = buf.readUInt16LE(p + 28), xlen = buf.readUInt16LE(p + 30), clen = buf.readUInt16LE(p + 32), off = buf.readUInt32LE(p + 42)
    const name = buf.subarray(p + 46, p + 46 + nlen).toString()
    const start = off + 30 + buf.readUInt16LE(off + 26) + buf.readUInt16LE(off + 28)
    out[name] = buf.subarray(start, start + csize)
    p += 46 + nlen + xlen + clen
  }
  return out
}

/** UTF-32 fixed-width string array data. */
function u32(strings, width) {
  const b = Buffer.alloc(strings.length * width * 4)
  strings.forEach((s, i) => [...s].forEach((ch, k) => b.writeUInt32LE(ch.codePointAt(0), (i * width + k) * 4)))
  return b
}

/** Base64 of a Blob inside the page. */
const blobB64 = `async (blob) => { const b = new Uint8Array(await blob.arrayBuffer()); let s = ''; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode.apply(null, b.subarray(i, i + 32768)); return btoa(s) }`

/** Largest absolute and relative difference of two numeric arrays. */
function diff(a, b) {
  let abs = 0, rel = 0
  if (a.length !== b.length) return { abs: Infinity, rel: Infinity, n: [a.length, b.length] }
  for (let i = 0; i < b.length; i++) { const d = Math.abs(a[i] - b[i]); abs = Math.max(abs, d); rel = Math.max(rel, d / Math.max(Math.abs(b[i]), 1e-300)) }
  return { abs, rel, n: b.length }
}

/** Count of differing PCM samples and the largest difference. */
function pcmDiff(a, b) {
  let n = 0, max = 0
  if (a.length !== b.length) return { n: Infinity, max: Infinity }
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (d) { n++; max = Math.max(max, d) } }
  return { n, max }
}

/** Load the built worker bundle in Node and return its module loader (for the direct-vs-fast check). */
function workerModules() {
  const dir = OUT
  const file = fs.readdirSync(dir).find(n => /^worker\.[0-9a-f]{10}\.js$/.test(n))
  const code = fs.readFileSync(path.join(dir, file), 'utf8').replace(/load\("src\/workers\/analysis\.ts"\);/, 'globalThis.__load = load;')
  globalThis.self = {}
  new Function(code)()
  return { load: globalThis.__load, source: fs.readFileSync(path.join(dir, file), 'utf8') }
}

;(async () => {
  let server = null, url = process.env.STAND_URL
  const csp = fs.readFileSync(process.env.STAND_CSP || path.join(NEXT, 'deploy/csp.txt'), 'utf8').trim()
  if (!url) { const s = await serve(OUT, csp); server = s.server; url = s.url }
  const origin = new URL(url).origin
  console.log('stand', url, 'CSP', /worker-src 'self'(;|$)/.test(csp) ? "worker-src 'self'" : csp)
  const browser = await chromium.launch({ headless: !PERF, executablePath: CHROME, args: ['--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required'] })
  const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, acceptDownloads: true })
  const requests = [], errors = [], consoleText = []
  context.on('request', r => requests.push({ url: r.url(), method: r.method(), body: r.postData(), t: Date.now() }))
  await context.addInitScript(() => {
    window.__csp = []; window.__sessions = []
    document.addEventListener('securitypolicyviolation', e => window.__csp.push(e.violatedDirective + ' ' + e.blockedURI))
    window.addEventListener('priliv:session', e => window.__sessions.push(e.detail))
  })
  const p = await context.newPage()
  p.setDefaultTimeout(20000)
  p.on('pageerror', e => errors.push(e.message))
  p.on('console', m => { consoleText.push(m.text()); if (m.type() === 'error') errors.push('console: ' + m.text()) })
  const ev = (f, a) => p.evaluate(f, a)
  await p.goto(url)
  await p.waitForFunction(() => window.SIGNALS && window.ready)
  const startHref = await ev(() => location.href)

  if (PERF) { await perf(browser, p, url); await browser.close(); server?.close(); return }

  await p.click('#mine')
  await p.waitForSelector('#uploadPanel')
  await p.screenshot({ path: path.join(SHOTS, 'panel-idle.png') })
  const [dl] = await Promise.all([p.waitForEvent('download'), p.click('#sampleCsv')])
  const samplePath = path.join(tmp, 'sample.csv')
  await dl.saveAs(samplePath)
  const sample = fs.readFileSync(samplePath, 'utf8')
  const lines = sample.trimEnd().split('\n'), head = lines[0].split(','), body = lines.slice(1)
  check('sample CSV', 'download from the panel, 3750 rows, header t + 10 art channels, <= 2 MB', dl.suggestedFilename() === 'priliv-sample-304d4d18aa91.csv' && body.length === 3750 && head.join(',') === 't,Fz,F3,F4,C3,C4,P3,P4,O1,O2,Oz' && sample.length < 2 * 1024 * 1024, `${dl.suggestedFilename()}, ${body.length} rows, ${sample.length} bytes`)

  const refDir = path.join(tmp, 'ref')
  execFileSync(PY, [path.join(R, 'reference.py'), '--csv', samplePath, '--out', refDir], { env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', OMP_NUM_THREADS: '1', OPENBLAS_NUM_THREADS: '1', VECLIB_MAXIMUM_THREADS: '1', MKL_NUM_THREADS: '1' }, stdio: 'inherit' })
  const ref = { csv: JSON.parse(fs.readFileSync(path.join(refDir, 'csv.json'))), npz: JSON.parse(fs.readFileSync(path.join(refDir, 'npz.json'))) }
  fs.mkdirSync(path.join(R, 'reference'), { recursive: true })
  for (const n of ['csv', 'npz']) fs.copyFileSync(path.join(refDir, n + '.json'), path.join(R, 'reference', n + '.json'))
  const refPcm = (name, k) => new Int16Array(fs.readFileSync(path.join(refDir, `${name}-${k}.i16`)).buffer.slice(0))

  /** Upload a file through the hidden input and wait for ready or error of this job. */
  async function upload(name, data, mimeType = 'text/csv') {
    const n0 = await ev(() => (window.__uploadPerf || []).length)
    await p.setInputFiles('#uploadInput', { name, mimeType, buffer: Buffer.isBuffer(data) ? data : Buffer.from(data) })
    await p.waitForFunction(n0 => { const st = window.UPLOAD.state; return (st.phase === 'ready' && (window.__uploadPerf || []).length > n0) || st.phase === 'error' }, n0)
    return ev(() => { const st = window.UPLOAD.state; return { phase: st.phase, issue: st.issue, warnings: st.warnings } })
  }

  /** Curves, peaks and PCM of the current upload. */
  async function result() {
    const r = await ev(async (b64) => {
      const toB64 = eval(b64), cur = window.UPLOAD.current, s = window.SIGNALS[2]
      return { alpha: s.alpha, beta: s.beta, width: s.width, contrast: s.contrast, chord: s.chord, brightness: s.brightness, peaks: cur.result.peaks,
        wav: [await toB64(cur.blobs[0]), await toB64(cur.blobs[1]), await toB64(cur.blobs[2])], duration: s.duration }
    }, blobB64)
    r.pcm = r.wav.map(b => { const buf = Buffer.from(b, 'base64'); return new Int16Array(buf.buffer.slice(buf.byteOffset + 44, buf.byteOffset + buf.length)) })
    r.header = Buffer.from(r.wav[0], 'base64').subarray(0, 44)
    delete r.wav
    return r
  }

  /** Compare the current upload with a Python reference with the stated tolerances. */
  function parity(label, r, ref, name) {
    const out = {}
    for (const k of ['alpha', 'beta']) out[k] = diff(r[k], ref[k])
    for (const k of ['width', 'contrast', 'chord', 'brightness']) out[k] = diff(r[k], ref[k])
    const curvesOk = out.alpha.rel <= 1e-9 && out.beta.rel <= 1e-9 && ['width', 'contrast', 'chord', 'brightness'].every(k => out[k].abs <= 1e-9 * 255)
    check(`parity ${label}: curves`, 'all 750 frames of alpha, beta (rel <= 1e-9) and width, contrast, chord, brightness (abs <= 2.6e-7)', curvesOk,
      Object.entries(out).map(([k, v]) => `${k} n=${v.n} abs=${v.abs.toExponential(2)} rel=${v.rel.toExponential(2)}`).join('; '))
    const times = Array.from({ length: r.alpha.length }, (_, i) => i / 25)
    const tOk = times.length === ref.time_s.length && times.every((t, i) => t === ref.time_s[i]) && r.duration === 30
    check(`parity ${label}: timestamps`, 'frame times i/25 equal to time_s of the reference (exact), duration 30 s', tOk, `${times.length} frames, last ${times.at(-1)} s`)
    const pk = r.peaks, rp = ref.peaks
    const pOk = Math.round(pk.alpha.t * 25) === rp.alpha.frame && Math.round(pk.beta.t * 25) === rp.beta.frame && pk.alpha.t === rp.alpha.t && pk.beta.t === rp.beta.t &&
      Math.abs(pk.alpha.value - rp.alpha.value) <= 1e-9 * rp.alpha.value && Math.abs(pk.beta.value - rp.beta.value) <= 1e-9 * rp.beta.value
    check(`parity ${label}: peaks`, 'peak frames and times exact, values rel <= 1e-9', pOk, `alpha ${pk.alpha.t} s (${rp.alpha.t}), beta ${pk.beta.t} s (${rp.beta.t}), alpha value ${pk.alpha.value} vs ${rp.alpha.value}`)
    const d = ['mix', 'a', 'b'].map((k, i) => ({ k, ...pcmDiff(r.pcm[i], refPcm(name, k)), len: r.pcm[i].length }))
    check(`parity ${label}: audio`, 'all PCM16 samples of mix, alpha and beta layers: max |diff| <= 1 LSB and <= 10 differing samples per layer', d.every(x => x.len === 720000 && x.max <= 1 && x.n <= 10),
      d.map(x => `${x.k}: ${x.len} samples, ${x.n} differ, max ${x.max}`).join('; '))
    return out
  }

  const cleanCsv = await upload(MARK + '.csv', sample)
  check('CSV valid', 'sample CSV is accepted and opens in the scene as source 2', cleanCsv.phase === 'ready' && await ev(() => window.sourceKind === 'upload' && window.source === 2), JSON.stringify(cleanCsv))
  await p.waitForFunction(() => window.UPLOAD.state.audioReady)
  await p.screenshot({ path: path.join(SHOTS, 'ready-csv.png') })
  const csvRes = await result()
  parity('CSV (same file in Python)', csvRes, ref.csv, 'csv')
  const hdr = csvRes.header
  check('WAV format', '44-byte RIFF header, PCM16 mono 24 kHz, 720000 samples', hdr.toString('latin1', 0, 4) === 'RIFF' && hdr.readUInt16LE(22) === 1 && hdr.readUInt32LE(24) === 24000 && hdr.readUInt16LE(34) === 16 && hdr.readUInt32LE(40) === 1440000, `rate ${hdr.readUInt32LE(24)}, bits ${hdr.readUInt16LE(34)}, data ${hdr.readUInt32LE(40)} bytes`)
  const npzBuf = fs.readFileSync(NPZ)
  const npzRes0 = await upload(MARK + '.npz', npzBuf, 'application/octet-stream')
  check('NPZ valid (stored)', 'open record 304d4d18aa91 as shipped by the module (np.savez, float32)', npzRes0.phase === 'ready', JSON.stringify(npzRes0))
  const npzRes = await result()
  parity('NPZ 304d4d18aa91 (float32, same file in Python)', npzRes, ref.npz, 'npz')
  const mem = members(npzBuf)
  const deflated = zip(Object.entries(mem).map(([name, data]) => ({ name, data, method: 8 })))
  const defRes0 = await upload('deflate.npz', deflated, 'application/octet-stream')
  const defRes = defRes0.phase === 'ready' ? await result() : null
  check('NPZ valid (deflate)', 'np.savez_compressed layout, unpacked by DecompressionStream deflate-raw; identical curves and PCM to the stored file',
    defRes && diff(defRes.alpha, npzRes.alpha).abs === 0 && pcmDiff(defRes.pcm[0], npzRes.pcm[0]).n === 0, defRes0.phase + (defRes ? `, alpha max diff ${diff(defRes.alpha, npzRes.alpha).abs}` : ' ' + JSON.stringify(defRes0.issue)))
  const names = ['Fz', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'Oz'], perm = [9, 0, 8, 1, 7, 2, 6, 3, 5, 4]
  const x32 = new Float32Array(mem['x.npy'].buffer.slice(mem['x.npy'].byteOffset + 128, mem['x.npy'].byteOffset + mem['x.npy'].length))
  const x64 = Buffer.alloc(10 * 3750 * 8)
  perm.forEach((src, row) => { for (let i = 0; i < 3750; i++) x64.writeDoubleLE(x32[src * 3750 + i], (row * 3750 + i) * 8) })
  const perm64 = zip([{ name: 'x.npy', data: npy('<f8', [10, 3750], x64) }, { name: 'fs.npy', data: mem['fs.npy'] }, { name: 'units.npy', data: mem['units.npy'] }, { name: 'channels.npy', data: npy('<U2', [10], u32(perm.map(k => names[k]), 2)) }])
  const permRes0 = await upload('perm64.npz', perm64, 'application/octet-stream')
  const permRes = permRes0.phase === 'ready' ? await result() : null
  check('NPZ channel order and float64', 'rows permuted with matching channel names and stored as float64: order restored by names, identical result', permRes && diff(permRes.alpha, npzRes.alpha).rel <= 1e-12 && pcmDiff(permRes.pcm[0], npzRes.pcm[0]).n === 0, permRes0.phase + (permRes ? `, alpha rel diff ${diff(permRes.alpha, npzRes.alpha).rel.toExponential(2)}` : ''))
  const csvVsNpz = diff(csvRes.alpha, npzRes.alpha)
  check('CSV vs NPZ of the same record', 'sample CSV holds the shipped 7-decimal values; difference to the float32 NPZ only from that rounding (rel <= 1e-6)', csvVsNpz.rel <= 1e-6, `alpha rel ${csvVsNpz.rel.toExponential(2)}, max input diff ${ref.csv.meta.max_abs_diff_to_npz_uV.toExponential(2)} uV`)

  const { load } = workerModules()
  const dsp = load('src/lib/upload/dsp.ts'), npzMod = load('src/lib/upload/npz.ts')
  const rec = await npzMod.parseNpz(new Uint8Array(npzBuf))
  const fast = dsp.bandPower(rec.x), direct = dsp.bandPowerDirect(rec.x)
  const dd = [diff(fast.alpha, direct.alpha), diff(fast.beta, direct.beta)]
  const pyWin = [diff(fast.alpha, ref.npz.window_alpha), diff(fast.beta, ref.npz.window_beta)]
  check('method: fast vs literal DFT', 'prefix-sum Hann identity equals the literal per-window mean/Hann/DFT (701 windows, rel <= 1e-12) and the Python window powers (rel <= 1e-9)',
    dd.every(v => v.rel <= 1e-12) && pyWin.every(v => v.rel <= 1e-9), `vs literal: alpha ${dd[0].rel.toExponential(2)}, beta ${dd[1].rel.toExponential(2)}; vs Python windows: alpha ${pyWin[0].rel.toExponential(2)}, beta ${pyWin[1].rel.toExponential(2)}`)

  const flat = (() => { try { dsp.scalePositive(new Float64Array(750).fill(3), 'alpha'); return 'no error' } catch (e) { return e.issue?.code } })()
  const degenerate = await ev(() => {
    const keep = window.SIGNALS[1], s0 = window.SIGNALS[0]
    window.SIGNALS[1] = { ...s0, id: 'degenerate', kind: 'synthetic', segments: [], alpha: s0.alpha.map(() => 0), beta: s0.beta.map(() => 0), theta: s0.theta.map(() => 1), low: undefined, high: undefined }
    let err = ''
    try { window.changeSource(1); window.seek(5); window.render(true) } catch (e) { err = String(e) }
    const out = { err, alpha: window.$('alpha').innerText, frame: window.frame }
    window.SIGNALS[1] = keep
    window.changeSource(2)
    return out
  })
  check('flat and zero inputs', 'constant band power is refused (flatPower, no division by zero); a record with zero power and constant theta draws without errors',
    flat === 'flatPower' && !degenerate.err && degenerate.alpha === '0,00' && degenerate.frame === 125, `scalePositive: ${flat}; degenerate record: alpha ${degenerate.alpha}, frame ${degenerate.frame}, error ${degenerate.err || 'none'}`)

  const csv = (h, b) => h.join(',') + '\n' + b.join('\n') + '\n'
  const cell = (b, i, col, v) => { const r = b[i].split(','); r[head.indexOf(col)] = v; b[i] = r.join(','); return b }
  const mapCol = (b, col, f) => b.map((line, i) => { const r = line.split(','); r[head.indexOf(col)] = f(r[head.indexOf(col)], i); return r.join(',') })
  const allCh = (b, f) => b.map(line => line.split(',').map((v, j) => j ? f(v) : v).join(','))
  const big = sample.replace(/(\d\.\d+)/g, '$1' + '0'.repeat(50))
  const bad = Buffer.concat([Buffer.from(lines[0] + '\n'), Buffer.from([0xff, 0xfe, 0x41]), Buffer.from('\n' + body.join('\n'))])
  const csvCases = [
    ['wrong header', 'unknownColumn', csv(head.map(h => h === 'Fz' ? 'Fz_uV' : h), body), { row: 1, column: 'Fz_uV' }],
    ['duplicate channel', 'duplicate', csv(head.map(h => h === 'F3' ? 'Fz' : h), body), { row: 1, column: 'Fz' }],
    ['missing channel', 'missingChannel', csv(head.slice(0, -1), body.map(l => l.split(',').slice(0, -1).join(','))), { row: 1 }],
    ['NaN', 'nonFinite', csv(head, cell(body.slice(), 99, 'C3', 'NaN')), { row: 101, column: 'C3' }],
    ['not a number', 'value', csv(head, cell(body.slice(), 7, 'P4', '12.5uV')), { row: 9, column: 'P4' }],
    ['non-monotonic time', 'timeOrder', csv(head, mapCol(body, 't', (v, i) => i === 501 ? (500 / 125).toFixed(3) : v)), { row: 503, column: 't' }],
    ['wrong step (128 Hz)', 'timeStep', csv(head, mapCol(body, 't', (v, i) => (i / 128).toFixed(7))), { row: 3, column: 't' }],
    ['gap', 'gap', csv(head, mapCol(body, 't', (v, i) => i >= 2000 ? ((i + 2) / 125).toFixed(3) : v)), { row: 2002, column: 't' }],
    ['flat channel', 'flat', csv(head, mapCol(body, 'O2', () => '5')), { column: 'O2' }],
    ['too big', 'tooBig', big, {}],
    ['too few rows', 'rowsFew', csv(head, body.slice(0, 3000)), {}],
    ['too many rows', 'rowsMany', csv(head, [...body, body.at(-1)]), {}],
    ['semicolon and decimal comma', 'separator', csv(head, body).replace(/,/g, ';').replace(/\./g, ','), { row: 1 }],
    ['units in volts', 'units', csv(head, allCh(body, v => String(+v / 1e6))), {}],
    ['impossible value', 'range', csv(head, cell(body.slice(), 1000, 'P4', '5000')), { row: 1002, column: 'P4' }],
    ['invalid UTF-8', 'encoding', bad, {}],
    ['empty file', 'empty', '', {}],
  ]
  const before = await ev(() => window.SIGNALS[2].id)
  let shotErr = false
  for (const [label, code, data, where] of csvCases) {
    const r = await upload(MARK + '-' + code + '.csv', data)
    const texts = await ev(() => { const e = document.querySelector('#uploadPanel .upError'); return e ? [...e.querySelectorAll('p')].map(x => x.innerText) : [] })
    const ok = r.phase === 'error' && r.issue.code === code && (where.row === undefined || r.issue.row === where.row) && (where.column === undefined || r.issue.column === where.column) && texts.length >= 2 && texts.every(t => t.trim() && !/^(err|fix|up)\./.test(t))
    check('CSV error: ' + label, `code ${code}${where.row ? ', row ' + where.row : ''}${where.column ? ', column ' + where.column : ''}; message and fix shown`, ok, `${r.issue?.code} row ${r.issue?.row ?? '-'} column ${r.issue?.column ?? '-'} | ${texts.join(' | ')}`)
    if (!shotErr && code === 'timeStep') { await p.screenshot({ path: path.join(SHOTS, 'error-step.png') }); shotErr = true }
  }
  check('no partial data in the scene', 'after every rejected file the scene keeps the previous record', await ev(b => window.SIGNALS[2].id === b && window.sourceKind === 'upload', before), 'record id unchanged')
  const artefact = await upload('artefact.csv', csv(head, mapCol(body, 'O1', (v, i) => i >= 100 && i < 110 ? String(+v + 300) : v)))
  check('artefact warning', 'deviations > 150 uV are reported as a warning and the record still opens', artefact.phase === 'ready' && artefact.warnings.some(w => w.code === 'artefact'), JSON.stringify(artefact.warnings))

  const x = Buffer.from(mem['x.npy']), mk = (list) => zip(list.map(([name, data, extra]) => ({ name, data, ...(extra || {}) })))
  const base = [['x.npy', x], ['fs.npy', mem['fs.npy']], ['units.npy', mem['units.npy']], ['channels.npy', mem['channels.npy']]]
  const replace = (name, data, extra) => base.map(e => e[0] === name ? [name, data, extra] : e)
  const pickle = Buffer.from([0x80, 0x04, 0x95, 0x10, 0, 0, 0, 0, 0, 0, 0, 0x8c, 0x02, 0x6f, 0x73, 0x94, 0x2e])
  const objNpy = npy('|O', [10, 3750], pickle)
  const inner = deflated
  const npzCases = [
    ['object dtype', 'dtype', mk(replace('x.npy', objNpy))],
    ['pickle magic', 'pickle', mk(replace('x.npy', pickle))],
    ['nested zip inside x.npy', 'zipNested', mk(replace('x.npy', inner))],
    ['nested archive member', 'zipNested', mk([...base, ['inner.npz', inner]])],
    ['oversized member (declared 50 MB)', 'zipSize', mk(replace('x.npy', x, { usize: 50 * 1024 * 1024 }))],
    ['deflate bomb (inflates past declared size)', 'zipSize', mk(replace('x.npy', Buffer.alloc(5 * 1024 * 1024), { method: 8, usize: x.length, crc: crc(x) }))],
    ['unknown member', 'zipMember', mk([...base, ['evil.py', Buffer.from('import os')]])],
    ['big-endian x', 'endian', mk(replace('x.npy', npy('>f4', [10, 3750], Buffer.alloc(150000))))],
    ['wrong shape', 'shape', mk(replace('x.npy', npy('<f4', [10, 3000], Buffer.alloc(120000))))],
    ['fs 250', 'fs', mk(replace('fs.npy', npy('<i8', [], Buffer.from([250, 0, 0, 0, 0, 0, 0, 0]))))],
    ['units mV', 'npzUnits', mk(replace('units.npy', npy('<U2', [], u32(['mV'], 2))))],
    ['HBN channels', 'npzChannels', mk(replace('channels.npy', npy('<U4', [10], u32(['E11', 'E24', 'E124', 'E36', 'E104', 'E52', 'E92', 'E70', 'E83', 'E75'], 4))))],
    ['bad CRC', 'zipCrc', mk(replace('fs.npy', mem['fs.npy'], { crc: 1 }))],
  ]
  for (const [label, code, data] of npzCases) {
    const r = await upload(MARK + '.npz', data, 'application/octet-stream')
    check('NPZ rejected: ' + label, `code ${code}, nothing executed or allocated beyond limits`, r.phase === 'error' && r.issue.code === code, `${r.issue?.code} ${JSON.stringify(r.issue?.params ?? {})} ${r.issue?.column ?? ''}`)
  }

  const reversed = csv(head, body.map((l, i) => { const own = l.split(','), src = body[body.length - 1 - i].split(','); return [own[0], ...src.slice(1)].join(',') }))
  const revState = await upload('reversed.csv', reversed)
  const revPeaks = await ev(() => window.UPLOAD.state.peaks)
  await upload('sample.csv', sample)
  const samplePeaks = await ev(() => window.UPLOAD.state.peaks)
  const n0 = await ev(() => window.__uploadPerf.length)
  await ev(([a, b]) => { const A = new File([a], 'a.csv'), B = new File([b], 'b.csv'); window.UPLOAD.open(A); window.UPLOAD.open(B); window.UPLOAD.open(A); window.UPLOAD.open(B) }, [sample, reversed])
  await p.waitForFunction(n0 => window.UPLOAD.state.phase === 'ready' && window.__uploadPerf.length > n0, n0)
  await p.waitForTimeout(1500)
  const rapid = await ev(() => ({ n: window.__uploadPerf.length, peaks: window.UPLOAD.state.peaks, kind: window.sourceKind }))
  check('rapid switching', '4 files opened in a row: only the last result is installed, earlier jobs are terminated and their late results ignored',
    revState.phase === 'ready' && rapid.n === n0 + 1 && rapid.peaks.alpha.t === revPeaks.alpha.t && rapid.peaks.beta.t === revPeaks.beta.t && (revPeaks.alpha.t !== samplePeaks.alpha.t || revPeaks.beta.t !== samplePeaks.beta.t),
    `results installed ${rapid.n - n0}, peaks ${rapid.peaks.alpha.t}/${rapid.peaks.beta.t} s (last file ${revPeaks.alpha.t}/${revPeaks.beta.t}, first ${samplePeaks.alpha.t}/${samplePeaks.beta.t})`)

  const c0 = await ev(() => ({ n: window.__uploadPerf.length, id: window.SIGNALS[2].id }))
  await ev((a) => { window.UPLOAD.open(new File([a], 'c.csv')); window.UPLOAD.cancel() }, sample)
  await p.waitForTimeout(1500)
  const c1 = await ev(() => ({ n: window.__uploadPerf.length, id: window.SIGNALS[2].id, phase: window.UPLOAD.state.phase, text: document.querySelector('#uploadPanel .upNote')?.innerText }))
  const midway = await ev(async (a) => {
    window.UPLOAD.open(new File([a], 'd.csv'))
    return new Promise(res => { const iv = setInterval(() => { const ph = window.UPLOAD.state.phase; if (ph === 'computing') { window.UPLOAD.cancel(); clearInterval(iv); res('computing') } else if (ph === 'ready') { clearInterval(iv); res('ready') } }, 0) })
  }, sample)
  await p.waitForTimeout(1500)
  const c2 = await ev(() => ({ n: window.__uploadPerf.length, phase: window.UPLOAD.state.phase }))
  check('cancel', 'cancel during checking and during computing: phase cancelled, no late result installed, scene unchanged',
    c1.n === c0.n && c1.id === c0.id && c1.phase === 'cancelled' && !!c1.text && (midway === 'ready' || (c2.n === c0.n && c2.phase === 'cancelled')),
    `after early cancel: results ${c1.n - c0.n}, phase ${c1.phase}; cancel reached ${midway} stage, results ${c2.n - c0.n}, phase ${c2.phase}`)

  const r0 = await ev(() => window.__uploadPerf.length)
  await upload('same.csv', sample)
  await upload('same.csv', sample)
  const r1 = await ev(() => window.__uploadPerf.length)
  check('same file reopened', 'choosing the same file twice through the input runs the analysis twice (input value reset)', r1 - r0 === 2, `${r1 - r0} analyses`)

  await ev(() => { window.changeSource(0); window.start() })
  await p.waitForFunction(() => !window.au.paused && window.au.currentTime > 0.2)
  const nPerf = await ev(() => window.__uploadPerf.length)
  const atSelect = await ev((a) => { window.UPLOAD.open(new File([a], 'e.csv')); return { paused: window.au.paused, media: document.querySelectorAll('audio,video').length } }, sample)
  await p.waitForFunction(n => window.__uploadPerf.length > n && window.UPLOAD.state.audioReady, nPerf)
  const afterInstall = await ev(() => ({ paused: window.au.paused, kind: window.sourceKind, blob: window.au.src.startsWith('blob:'), media: document.querySelectorAll('audio,video').length }))
  await ev(() => window.start())
  await p.waitForFunction(() => !window.au.paused && window.au.currentTime > 0.2)
  await ev(() => window.changeSource(0))
  await p.waitForFunction(() => window.ready)
  const back = await ev(() => ({ media: document.querySelectorAll('audio,video').length, src: window.au.src.startsWith('blob:') ? 'blob' : 'file', kind: window.sourceKind }))
  check('one sound at a time', 'choosing a file stops the playing record at once; one media element; upload plays from a local Blob; switching back replaces it',
    atSelect.paused && atSelect.media === 1 && afterInstall.paused && afterInstall.kind === 'upload' && afterInstall.blob && back.media === 1 && back.kind === 'real',
    `at selection paused=${atSelect.paused}, after result paused=${afterInstall.paused} kind=${afterInstall.kind} blob=${afterInstall.blob}, media elements ${back.media}`)
  await ev(() => { window.au.pause(); window.changeSource(2) })

  await p.click('#mine').catch(() => undefined)
  if (!(await p.$('#uploadPanel'))) await p.click('#mine')
  const [csvDl] = await Promise.all([p.waitForEvent('download'), p.click('#exportCsv')])
  const curves = fs.readFileSync(await csvDl.path(), 'utf8').trimEnd().split('\n')
  const sigNow = await ev(() => ({ alpha: window.SIGNALS[2].alpha }))
  const exportAlpha = curves.slice(1).map(l => +l.split(',')[1])
  const [wavDl] = await Promise.all([p.waitForEvent('download'), p.click('#exportWav')])
  const wav = fs.readFileSync(await wavDl.path())
  const cur = await result()
  const wavPcm = new Int16Array(wav.buffer.slice(wav.byteOffset + 44, wav.byteOffset + wav.length))
  check('export CSV and WAV', 'curves CSV: header + 750 rows, alpha exact; WAV: mix, identical PCM',
    curves.length === 751 && curves[0].startsWith('time_s,alpha_uV2,beta_uV2') && diff(exportAlpha, sigNow.alpha).abs === 0 && pcmDiff(wavPcm, cur.pcm[0]).n === 0 && csvDl.suggestedFilename() === 'priliv-curves.csv' && wavDl.suggestedFilename() === 'priliv-mix.wav',
    `${curves.length - 1} rows, ${csvDl.suggestedFilename()}, ${wavDl.suggestedFilename()} ${wavPcm.length} samples`)

  const sessions = await ev(() => window.__sessions)
  const keysOk = sessions.length > 0 && sessions.every(d => JSON.stringify(Object.keys(d).sort()) === JSON.stringify(['channels', 'durationS', 'peaks', 'version']) && JSON.stringify(Object.keys(d.peaks).sort()) === '["alpha","beta"]')
  check('session event', "priliv:session carries only {durationS, peaks, version, channels}", keysOk && !JSON.stringify(sessions).includes(MARK), `${sessions.length} events, keys ${Object.keys(sessions[0] || {}).join(',')}`)

  const store = await ev(async () => {
    const out = { local: { ...localStorage }, session: { ...sessionStorage }, cookie: document.cookie, href: location.href, idb: [] }
    if (indexedDB.databases) {
      for (const d of await indexedDB.databases()) {
        const db = await new Promise((res, rej) => { const r = indexedDB.open(d.name); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error) })
        for (const name of db.objectStoreNames) {
          const all = await new Promise(res => { const r = db.transaction(name).objectStore(name).getAll(); r.onsuccess = () => res(r.result); r.onerror = () => res([]) })
          out.idb.push({ db: d.name, store: name, values: JSON.stringify(all).slice(0, 200000) })
        }
        db.close()
      }
    }
    return out
  })
  const dump = JSON.stringify(store), firstRow = body[0]
  check('nothing stored', 'localStorage, sessionStorage, cookies, IndexedDB and the URL hold no file name, sample values or curves (history is off by default)',
    !dump.includes(MARK) && !dump.includes(firstRow) && !dump.includes(String(csvRes.alpha[100])) && store.href === startHref && !store.cookie,
    `local keys [${Object.keys(store.local)}], session keys [${Object.keys(store.session)}], idb stores ${store.idb.length}, url unchanged ${store.href === startHref}`)
  const foreign = requests.filter(r => !(r.url.startsWith(origin + '/') || r.url.startsWith('blob:' + origin) || r.url.startsWith('data:')))
  const withBody = requests.filter(r => r.method !== 'GET' || r.body)
  const named = requests.filter(r => r.url.includes(MARK) || r.url.includes('?'))
  const paths = [...new Set(requests.filter(r => r.url.startsWith(origin)).map(r => new URL(r.url).pathname.replace(/\.[0-9a-f]{10}\./, '.<hash>.').replace(/\/_next\/static\/.*/, '/_next/static/*')))]
  check('no file data on the network', 'every request is a GET of a static same-origin file or a local blob:, without body or query; no file name in any URL',
    !foreign.length && !withBody.length && !named.length, `${requests.length} requests; foreign ${foreign.length}, with body ${withBody.length}, with name/query ${named.length}; paths ${paths.join(' ')}`)
  const leaked = consoleText.filter(t => t.includes(MARK) || t.includes(firstRow))
  check('no file data in the console', 'console output has no file name or values', !leaked.length, `${consoleText.length} console messages, ${leaked.length} with file data`)
  const cspV = await ev(() => window.__csp)
  check('real CSP', "worker loads under the deploy CSP (worker-src 'self', script-src without blob: or unsafe-eval), no violations", /worker-src 'self'(;|$)/.test(csp) && !/script-src[^;]*(blob:|unsafe-eval)/.test(csp) && !cspV.length && requests.some(r => /\/worker\.[0-9a-f]{10}\.js$/.test(r.url)),
    `violations ${cspV.length}; worker requested ${requests.filter(r => /\/worker\./.test(r.url)).length}x`)
  check('page errors', 'no page errors or console errors', !errors.length, errors.slice(0, 5).join(' | ') || 'none')

  const { source } = workerModules()
  const offline = await browser.newContext({ viewport: { width: 1366, height: 768 } })
  await offline.route('**/*', async route => {
    const resp = await route.fetch()
    const headers = { ...resp.headers(), 'content-security-policy': csp.replace("worker-src 'self'", "worker-src 'self' blob:") }
    delete headers['content-encoding']; delete headers['content-length']
    await route.fulfill({ response: resp, headers })
  })
  await offline.addInitScript(src => { window.__PRILIV_WORKER_SRC__ = src; window.__csp = []; document.addEventListener('securitypolicyviolation', e => window.__csp.push(e.violatedDirective)) }, source)
  const op = await offline.newPage()
  const offReq = []
  op.on('request', r => offReq.push(r.url()))
  await op.goto(url)
  await op.waitForFunction(() => window.SIGNALS && window.ready)
  await op.setInputFiles('#uploadInput', { name: 'offline.csv', mimeType: 'text/csv', buffer: Buffer.from(sample) })
  await op.waitForFunction(() => ['ready', 'error'].includes(window.UPLOAD.state.phase))
  const off = await op.evaluate(() => ({ phase: window.UPLOAD.state.phase, peaks: window.UPLOAD.state.peaks, csp: window.__csp }))
  check('offline worker from Blob URL', 'with window.__PRILIV_WORKER_SRC__ (offline build) the worker starts from a blob: URL and gives the same result; no worker file is fetched',
    off.phase === 'ready' && off.peaks.alpha.t === samplePeaks.alpha.t && !offReq.some(u => /\/worker\.[0-9a-f]{10}\.js$/.test(u)), `${off.phase}, peaks ${off.peaks?.alpha.t}/${off.peaks?.beta.t}`)
  await offline.close()
  const strict = await browser.newContext()
  await strict.addInitScript(src => { window.__PRILIV_WORKER_SRC__ = src; window.__csp = []; document.addEventListener('securitypolicyviolation', e => window.__csp.push(e.violatedDirective)) }, source)
  const sp = await strict.newPage()
  await sp.goto(url)
  await sp.waitForFunction(() => window.SIGNALS && window.ready)
  await sp.setInputFiles('#uploadInput', { name: 'strict.csv', mimeType: 'text/csv', buffer: Buffer.from(sample) })
  await sp.waitForFunction(() => ['ready', 'error'].includes(window.UPLOAD.state.phase))
  const st = await sp.evaluate(() => ({ phase: window.UPLOAD.state.phase, issue: window.UPLOAD.state.issue, csp: window.__csp }))
  check('site CSP blocks blob workers', "under the deploy CSP a blob: worker is refused (worker-src 'self' only) and the panel shows an error instead", st.phase === 'error' && st.csp.some(d => d.startsWith('worker-src')), `${st.phase} ${st.issue?.code}, violations ${st.csp.join(',')}`)
  await strict.close()

  for (const [w, h, name] of [[390, 844, 'mobile-390'], [844, 390, 'landscape-844']]) {
    await p.setViewportSize({ width: w, height: h })
    await p.waitForTimeout(300)
    await p.screenshot({ path: path.join(SHOTS, name + '.png') })
    const over = await ev(() => document.documentElement.scrollWidth > innerWidth)
    check('layout ' + name, 'panel open, no horizontal scroll', !over, over ? 'horizontal scroll' : 'ok')
  }
  await p.setViewportSize({ width: 1366, height: 768 })
  const en = await browser.newContext({ viewport: { width: 1366, height: 768 } })
  await en.addInitScript(() => localStorage.setItem('priliv.prefs', JSON.stringify({ lang: 'en', theme: 'contrast', reducedMotion: true })))
  const ep = await en.newPage()
  await ep.goto(url)
  await ep.waitForFunction(() => window.SIGNALS && window.ready)
  await ep.setInputFiles('#uploadInput', { name: 'en.csv', mimeType: 'text/csv', buffer: Buffer.from(csv(head, mapCol(body, 't', (v, i) => (i / 128).toFixed(7)))) })
  await ep.waitForFunction(() => window.UPLOAD.state.phase === 'error')
  const enText = await ep.evaluate(() => document.querySelector('#uploadPanel')?.innerText || '')
  await ep.screenshot({ path: path.join(SHOTS, 'error-en-contrast.png') })
  check('English texts', 'with lang=en the panel and the error are in English', /Time step/.test(enText) && /How to fix/.test(enText) && !/[А-Яа-я]/.test(enText.replace(/«|»/g, '')), enText.split('\n').slice(0, 4).join(' / '))
  await en.close()

  await browser.close()
  server?.close()
  fs.rmSync(tmp, { recursive: true, force: true })
  const tsv = rows.map(r => [r.req, 'Stand-Next src/lib/upload, src/workers/analysis.ts, src/components/upload', r.what, (r.ok ? 'pass: ' : 'FAIL: ') + r.result].map(v => v.replace(/[\t\n]/g, ' ')).join('\t'))
  fs.writeFileSync(path.join(R, 'check_upload.tsv'), 'requirement\twhere implemented\twhat to check\tresult\n' + tsv.join('\n') + '\n')
  fs.writeFileSync(path.join(R, 'check_upload.json'), JSON.stringify({ stand: url, date: new Date().toISOString(), passed: rows.filter(r => r.ok).length, failed: fails.length, rows }, null, 1))
  console.log(`\n${rows.length - fails.length}/${rows.length} checks passed`)
  if (fails.length) { console.log('failures:\n' + fails.join('\n')); process.exit(1) }
})().catch(e => { console.error(e); process.exit(1) })

/** Percentile of a sorted copy. */
function pct(a, q) { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.ceil(q * s.length) - 1)] }

/** Perf mode: analysis timing over 30 warm repetitions, cold runs, memory, network, frames and page load. */
async function perf(browser, page, url) {
  const ev = (f, a) => page.evaluate(f, a)
  const out = { date: new Date().toISOString(), device: { cpu: os.cpus()[0].model, cores: os.cpus().length, memGB: +(os.totalmem() / 2 ** 30).toFixed(1), loadavg: os.loadavg().map(v => +v.toFixed(1)), chrome: browser.version(), os: `${os.type()} ${os.release()}`, headless: false }, stand: url }
  const sample = await ev(() => { const r = window.SIGNALS[0]; const lines = ['t,' + r.channels.join(',')]; for (let i = 0; i < r.raw[0].length; i++) { let l = (i / 125).toFixed(3); for (let c = 0; c < 10; c++) l += ',' + r.raw[c][i]; lines.push(l) } return lines.join('\n') + '\n' })
  const cdp = await page.context().newCDPSession(page)
  await cdp.send('Performance.enable'); await cdp.send('Network.enable')
  let bytes = 0
  const during = []
  cdp.on('Network.loadingFinished', e => { bytes += e.encodedDataLength })
  cdp.on('Network.requestWillBeSent', e => during.push(e.request.method + ' ' + e.request.url.replace(/^https?:\/\/[^/]+/, '')))
  await page.waitForFunction(() => Object.values(window.WAVS).filter(u => u.startsWith('blob:')).length >= 6, null, { timeout: 60000 }).catch(() => undefined)
  const heap = async () => { await cdp.send('HeapProfiler.collectGarbage').catch(() => undefined); const m = await cdp.send('Performance.getMetrics'); return +(m.metrics.find(x => x.name === 'JSHeapUsedSize').value / 2 ** 20).toFixed(1) }
  /** One analysis through the file input. */
  const once = async () => {
    const n = await ev(() => (window.__uploadPerf || []).length)
    await page.setInputFiles('#uploadInput', { name: 'perf.csv', mimeType: 'text/csv', buffer: Buffer.from(sample) })
    await page.waitForFunction(n => window.__uploadPerf && window.__uploadPerf.length > n && window.__uploadPerf[n].audio > 0 && window.__uploadPerf[n].chart > 0, n)
    return ev(n => window.__uploadPerf[n], n)
  }
  const heap0 = await heap()
  const fullyCold = await once()
  const runs = []
  bytes = 0; during.length = 0
  for (let k = 0; k < 30; k++) runs.push(await once())
  const netBytes = bytes, netRequests = [...during]
  const heap1 = await heap()
  const f = k => runs.map(r => r[k])
  out.upload = {
    file: 'sample CSV of 304d4d18aa91 (3750 rows, ' + sample.length + ' bytes)', repetitions: runs.length,
    note: 'times from the input change event (file chosen) to: result posted by the worker; first useful chart (next animation frame after the scene drew the new curves); audio ready (canplay of the new WAV Blob); waiting for the play click excluded',
    cold_first_analysis_in_fresh_page: fullyCold,
    chart_ms: { p50: +pct(f('chart'), .5).toFixed(1), p95: +pct(f('chart'), .95).toFixed(1), max: +Math.max(...f('chart')).toFixed(1) },
    audio_ms: { p50: +pct(f('audio'), .5).toFixed(1), p95: +pct(f('audio'), .95).toFixed(1), max: +Math.max(...f('audio')).toFixed(1) },
    result_ms: { p50: +pct(f('result'), .5).toFixed(1), p95: +pct(f('result'), .95).toFixed(1) },
    worker_ms: Object.fromEntries(['read', 'parse', 'bands', 'audio', 'total'].map(k => [k, { p50: +pct(runs.map(r => r.worker[k]), .5).toFixed(1), p95: +pct(runs.map(r => r.worker[k]), .95).toFixed(1) }])),
    targets: { chart_p95_ms: 300, audio_p95_ms: 1000 },
    heap_mb: { before: heap0, after_31_analyses: heap1 },
    network_bytes_during_30_analyses: netBytes,
    network_requests_during_30_analyses: netRequests,
    raw: runs,
  }
  out.upload.pass = out.upload.chart_ms.p95 <= 300 && out.upload.audio_ms.p95 <= 1000
  await ev(() => { window.au.pause(); window.changeSource(2); window.seek(2) })
  await page.waitForFunction(() => window.ready)
  await ev(() => { window.__f = []; const orig = window.render; window.__orig = orig; window.render = function (force) { const before = window.frame; orig(force); if (window.frame !== before) window.__f.push([performance.now(), window.frame]) } })
  await ev(() => window.au.play()); await page.waitForFunction(() => !window.au.paused)
  await page.waitForTimeout(6000)
  out.upload.playback = await ev(() => { window.au.pause(); window.render = window.__orig; const f = window.__f; let skips = 0, gap = 0; for (let i = 1; i < f.length; i++) { if (f[i][1] - f[i - 1][1] > 1) skips++; gap = Math.max(gap, f[i][0] - f[i - 1][0]) } const span = (f.at(-1)[0] - f[0][0]) / 1000; return { seconds: +span.toFixed(2), frames: f.length, fps: +((f.length - 1) / span).toFixed(1), skippedFrames: skips, maxGapMs: +gap.toFixed(1) } })
  /** Cold page loads in fresh contexts: first scene frame, audio ready and bytes. */
  async function loads(target, n = 5, throttle = null) {
    const res = []
    for (let k = 0; k < n; k++) {
      const ctx = await browser.newContext({ viewport: { width: 1366, height: 768 } })
      const pg = await ctx.newPage(), c = await ctx.newCDPSession(pg)
      await c.send('Network.enable'); await c.send('Network.setCacheDisabled', { cacheDisabled: true })
      if (throttle) await c.send('Network.emulateNetworkConditions', { offline: false, ...throttle })
      let b = 0, firstFrameBytes = null
      const urls = []
      c.on('Network.loadingFinished', e => { b += e.encodedDataLength })
      c.on('Network.requestWillBeSent', e => urls.push([e.request.url.replace(/^https?:\/\/[^/]+/, ''), e.timestamp]))
      await pg.goto(target)
      await pg.waitForFunction(() => window.frame >= 0, null, { polling: 'raf', timeout: 120000 })
      const tFrame = await pg.evaluate(() => performance.now()); firstFrameBytes = b
      const reqBefore = urls.length
      await pg.waitForFunction(() => window.au && window.au.readyState >= 2, null, { timeout: 120000 })
      const tAudio = await pg.evaluate(() => performance.now())
      await pg.waitForTimeout(5000)
      res.push({ firstFrameMs: +tFrame.toFixed(0), audioReadyMs: +tAudio.toFixed(0), bytesAtFirstFrame: firstFrameBytes, bytesAfter5s: b, requestsAtFirstFrame: reqBefore, requestsAfter5s: urls.length, flacRequestsAtFirstFrame: urls.slice(0, reqBefore).filter(u => u[0].endsWith('.flac')).length, requestedBeforeFirstFrame: urls.slice(0, reqBefore).map(u => u[0].replace(/\.[0-9a-f]{10}\./, '.<hash>.').replace(/\/_next\/static\/.*/, '/_next/static/*')) })
      await ctx.close()
    }
    const med = k => pct(res.map(r => r[k]), .5)
    return { runs: res, median: { firstFrameMs: med('firstFrameMs'), audioReadyMs: med('audioReadyMs'), bytesAtFirstFrame: med('bytesAtFirstFrame'), bytesAfter5s: med('bytesAfter5s') } }
  }
  const slow = { latency: 150, downloadThroughput: 1.6e6 / 8, uploadThroughput: 0.75e6 / 8 }
  out.pageLoad = { note: 'fresh context, cache disabled; localhost, and throttled 1.6 Mbit/s down with 150 ms latency (CDP emulation)', new: await loads(url), newThrottled: await loads(url, 3, slow) }
  if (process.env.STAND_BASE) { out.pageLoad.baseline = await loads(process.env.STAND_BASE); out.pageLoad.baselineThrottled = await loads(process.env.STAND_BASE, 3, slow) }
  fs.writeFileSync(path.join(R, 'perf.json'), JSON.stringify(out, null, 1))
  console.log(JSON.stringify({ upload: { ...out.upload, raw: undefined }, pageLoad: Object.fromEntries(Object.entries(out.pageLoad).filter(([k]) => k !== 'note').map(([k, v]) => [k, { ...v.median, before: v.runs[0].requestedBeforeFirstFrame }])) }, null, 1))
}
