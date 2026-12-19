/**
 * Stability check of the sound timeline (#bars) of Stand-Next during playback.
 * Usage: STAND_URL=http://127.0.0.1:PORT/ node check_timeline.cjs [outdir]
 * For device pixel ratios 1, 1.25, 2 and viewports 1366x768, 1920x1080, 390x844, 844x390:
 * plays the real record, reads the canvas pixels at two moments about 1 s apart and checks that
 * the played part left of the earlier playhead and the unplayed part right of the later playhead
 * are byte-identical, that every bar has the same device-pixel width and one exact colour, and that
 * neither the canvas bitmap nor the timeline box changes size while playing. Writes
 * check_timeline.json and footer screenshots to outdir (default: current folder).
 */
const { chromium } = require('playwright-core')
const fs = require('node:fs'), path = require('node:path')

const out = process.argv[2] || process.cwd()
fs.mkdirSync(out, { recursive: true })

/** Pixels of #bars and the drawn geometry, read right after an animation frame. */
const grab = () => new Promise(res => requestAnimationFrame(() => {
  const c = document.getElementById('bars'), g = window.BARS
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data
  let s = ''
  for (let i = 0; i < d.length; i += 32768) s += String.fromCharCode.apply(null, d.subarray(i, i + 32768))
  res({ g: { ...g }, w: c.width, h: c.height, t: window.au.currentTime, px: btoa(s) })
}))

;(async () => {
  const url = process.env.STAND_URL
  const b = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', args: ['--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required'] })
  const report = [], fails = []
  for (const dpr of [1, 1.25, 2]) {
    for (const [vw, vh] of [[1366, 768], [1920, 1080], [390, 844], [844, 390]]) {
      const ctx = await b.newContext({ viewport: { width: vw, height: vh }, deviceScaleFactor: dpr })
      const p = await ctx.newPage()
      const errs = []
      p.on('pageerror', e => errs.push(e.message))
      await p.goto(url)
      await p.waitForFunction(() => window.SIGNALS && window.ready)
      await p.evaluate(() => { window.seek(5); window.start() })
      await p.waitForFunction(() => !window.au.paused && window.au.currentTime > 5.3)
      await p.evaluate(() => {
        window.__sizes = []
        const orig = window.render
        window.render = function (force) { orig(force); const c = document.getElementById('bars'), r = document.getElementById('timeline').getBoundingClientRect(); window.__sizes.push([c.width, c.height, +r.width.toFixed(3), +r.left.toFixed(3)]) }
      })
      const A = await p.evaluate(grab)
      await p.waitForTimeout(1000)
      const B = await p.evaluate(grab)
      const sizes = await p.evaluate(() => window.__sizes)
      if (dpr === 1.25 && vw === 1366) await p.locator('footer').screenshot({ path: path.join(out, 'after-footer-dpr1.25.png') })
      if (dpr === 2 && vw === 1366) await p.locator('footer').screenshot({ path: path.join(out, 'after-footer-dpr2.png') })
      if (dpr === 1 && vw === 390) await p.locator('footer').screenshot({ path: path.join(out, 'after-footer-390.png') })
      await ctx.close()
      const a = Buffer.from(A.px, 'base64'), bb = Buffer.from(B.px, 'base64'), g = A.g, W = A.w, H = A.h
      const col = (buf, x, y) => buf.readUInt32BE((y * W + x) * 4)
      const left = Math.min(A.g.head, A.g.done ? (A.g.done - 1) * g.pitch + g.bar : 0)
      const right = Math.max(B.g.head + B.g.headWidth, B.g.done ? (B.g.done - 1) * g.pitch + g.bar : 0)
      let changed = 0
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < left; x++) if (col(a, x, y) !== col(bb, x, y)) changed++
        for (let x = right; x < W; x++) if (col(a, x, y) !== col(bb, x, y)) changed++
      }
      const y = Math.floor(H / 2), near = x => g.marks.some(m => x >= m - 1 && x < m + g.mark + 1) || (x >= A.g.head - 1 && x < A.g.head + A.g.headWidth + 1)
      let widthErrors = 0
      const colours = { done: new Set(), rest: new Set() }
      for (let k = 0; k < g.count; k++) {
        const x0 = k * g.pitch
        if ([...Array(g.pitch).keys()].some(i => near(x0 + i))) continue
        for (let i = 0; i < g.pitch && x0 + i < W; i++) {
          const v = col(a, x0 + i, y), alpha = v & 255
          if (i < g.bar ? alpha === 0 : alpha !== 0) widthErrors++
          if (i < g.bar) colours[k < A.g.done ? 'done' : 'rest'].add(v)
        }
      }
      const stable = sizes.length > 10 && sizes.every(s => s[0] === sizes[0][0] && s[1] === sizes[0][1] && s[2] === sizes[0][2] && s[3] === sizes[0][3])
      const ok = !changed && !widthErrors && colours.done.size <= 1 && colours.rest.size === 1 && stable && W === A.g.W && B.w === W && !errs.length && B.t - A.t > 0.8
      const row = { dpr, viewport: `${vw}x${vh}`, bitmap: `${W}x${H}`, pitch: g.pitch, bar: g.bar, bars: g.count, seconds: [+A.t.toFixed(2), +B.t.toFixed(2)], comparedColumns: left + (W - right), changedPixels: changed, barWidthErrors: widthErrors, doneColours: colours.done.size, restColours: colours.rest.size, framesSampled: sizes.length, sizeStable: stable, errors: errs, ok }
      report.push(row)
      console.log((ok ? 'PASS ' : 'FAIL ') + JSON.stringify(row))
      if (!ok) fails.push(row)
    }
  }
  await b.close()
  fs.writeFileSync(path.join(out, 'check_timeline.json'), JSON.stringify({ stand: url, date: new Date().toISOString(), passed: report.length - fails.length, failed: fails.length, report }, null, 1))
  console.log(`${report.length - fails.length}/${report.length} timeline checks passed`)
  if (fails.length) process.exit(1)
})().catch(e => { console.error(e); process.exit(1) })
