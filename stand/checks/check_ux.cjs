/**
 * Browser check of the W-ux layer of the Next.js stand: languages, palettes, reduced motion,
 * keyboard path, sources and licences, the device profile with the optional history (opt-in,
 * 20 summaries / 30 days, delete, clear, blocked storage) and the jury tour, at four screen sizes.
 * Usage: STAND_URL=http://127.0.0.1:8793/ UX_OUT=<dir> node check_ux.cjs
 * STAND_URL may be a file:// URL of the offline single file; then the context runs offline.
 * Screenshots and ux-report.json go to UX_OUT (default: current directory).
 */
const { chromium } = require('playwright-core')
const fs = require('node:fs')
const path = require('node:path')

const url = process.env.STAND_URL || 'http://127.0.0.1:8793/'
const outDir = process.env.UX_OUT || process.cwd()
const offline = url.startsWith('file:')
const origin = offline ? null : new URL(url).origin
const credits = fs.readFileSync(path.join(__dirname, 'ui', 'Data-Credits.txt'), 'utf8')
fs.mkdirSync(outDir, { recursive: true })

const results = []
const errors = []
const leftovers = {}
const CYR = /[А-Яа-яЁё]/

/** Record one check. */
function check(name, ok, detail) {
  results.push({ name, ok: !!ok, detail })
  console.log((ok ? 'ok   ' : 'FAIL ') + name + (detail !== undefined ? ' ' + JSON.stringify(detail).slice(0, 400) : ''))
}

/** Open a page with error and network logging. */
async function open(browser, opts = {}) {
  const ctx = await browser.newContext({ viewport: opts.viewport || { width: 1366, height: 768 }, offline, reducedMotion: opts.reducedMotion || 'no-preference' })
  if (opts.init) await ctx.addInitScript(opts.init)
  const page = await ctx.newPage()
  page.setDefaultTimeout(10000)
  const tag = opts.tag || 'main'
  page.on('pageerror', e => errors.push(tag + ' pageerror ' + e.message))
  page.on('console', m => { if (m.type() === 'error') errors.push(tag + ' console ' + m.text().slice(0, 300)) })
  page.on('request', r => {
    const u = r.url()
    if (u.startsWith('data:') || u.startsWith('blob:')) return
    if (offline ? u !== url : !(origin && u.startsWith(origin + '/'))) errors.push(tag + ' external request ' + u.slice(0, 160))
  })
  if (opts.clock) await page.clock.setFixedTime(opts.clock)
  await page.goto(url)
  await page.waitForFunction(() => window.SIGNALS && document.querySelector('audio').readyState >= 2, null, { timeout: 20000 })
  return { ctx, page }
}

const shot = (page, name) => page.screenshot({ path: path.join(outDir, name + '.png') })
const ev = (page, fn, arg) => page.evaluate(fn, arg)
const session = (page, d) => ev(page, d => window.dispatchEvent(new CustomEvent('priliv:session', { detail: d })), d)
const sample = (k, extra = {}) => ({ durationS: 30, peaks: { alpha: { t: 19.28 + k / 100, value: 35.01 + k }, beta: { t: 2.4, value: 12.5 + k / 10 } }, version: 'upload-1', channels: 10, ...extra })

/** Open the profile dialog through the header button. */
async function openProfile(page) {
  await page.click('#profileBtn')
  await page.waitForSelector('#profile')
}

/** Close the shared dialog. */
async function closeDialog(page) {
  await page.click('#closeDialog')
  await page.waitForFunction(() => !document.getElementById('dialog').open)
}

/** Rows of the session list. */
const rows = page => ev(page, () => [...document.querySelectorAll('.sessionRow')].map(r => ({ id: r.dataset.id, saved: r.dataset.saved === '1', text: r.innerText })))

/** Status of the history panel. */
const status = page => ev(page, () => { const s = document.getElementById('profileStatus'); return s ? { mode: s.dataset.mode, reason: s.dataset.reason, text: s.innerText } : null })

/** Records currently stored in IndexedDB (empty when the database does not exist). */
const stored = page => ev(page, async () => {
  const names = indexedDB.databases ? (await indexedDB.databases()).map(d => d.name) : []
  if (!names.includes('priliv-history')) return { exists: false, records: [] }
  return await new Promise(res => {
    const req = indexedDB.open('priliv-history')
    req.onsuccess = () => {
      const db = req.result
      if (!db.objectStoreNames.contains('sessions')) { db.close(); res({ exists: true, records: [] }); return }
      const all = db.transaction('sessions').objectStore('sessions').getAll()
      all.onsuccess = () => { db.close(); res({ exists: true, records: all.result }) }
    }
    req.onerror = () => res({ exists: true, records: [], error: String(req.error) })
  })
})

/** Russian text left in an element, ignoring data IDs, units and code-like tokens. */
const cyr = (page, sel) => ev(page, sel => {
  const out = []
  for (const el of document.querySelectorAll(sel)) {
    const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT)
    let n
    while ((n = w.nextNode())) { const t = n.textContent.trim(); if (/[А-Яа-яЁё]/.test(t) && n.parentElement && n.parentElement.closest('[hidden]') === null) out.push(t.slice(0, 80)) }
    for (const a of el.querySelectorAll('[aria-label],[title]')) for (const k of ['aria-label', 'title']) { const v = a.getAttribute(k); if (v && /[А-Яа-яЁё]/.test(v)) out.push('@' + k + ': ' + v.slice(0, 60)) }
  }
  return [...new Set(out)]
}, sel)

/** Playback state used to prove that preferences do not reset time, volume or the source. */
const playback = page => ev(page, () => ({ t: au.currentTime, paused: au.paused, volume: au.volume, source, solo, page, mark: au.dataset.uxMark || null, media: document.querySelectorAll('audio,video').length }))

/** Hash of the pixels of a canvas. */
const canvasHash = (page, id) => ev(page, id => { const c = document.getElementById(id); if (!c) return null; const d = c.toDataURL(); let h = 0; for (let i = 0; i < d.length; i += 7) h = (h * 31 + d.charCodeAt(i)) | 0; return h }, id)

;(async () => {
  const browser = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', args: ['--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required'] })

  {
    const { ctx, page } = await open(browser, { tag: 'prefs' })
    const root = await ev(page, () => ({ theme: document.documentElement.dataset.theme, motion: document.documentElement.dataset.motion, lang: document.documentElement.lang, stored: localStorage.getItem('priliv.prefs'), history: localStorage.getItem('priliv.history'), h: document.body.scrollHeight }))
    check('defaults: mint, full motion, ru, nothing stored', root.theme === 'mint' && root.motion === 'full' && root.lang === 'ru' && root.stored === null && root.history === null, root)
    check('1366x768 keeps the one-screen layout', root.h === 768, root.h)
    await shot(page, 'ux-1366-ru-mint')

    await page.click('#play')
    await page.waitForFunction(() => !au.paused && au.currentTime > .6)
    await ev(page, () => { const g = document.getElementById('gain'); g.value = '37'; g.dispatchEvent(new Event('input', { bubbles: true })); au.dataset.uxMark = 'same-element' })
    await page.click('.alpha .solo')
    await page.waitForFunction(() => ready && solo === 1 && !au.paused && au.currentTime > .3)
    const before = await playback(page)
    await page.click('#lang button[data-lang=en]')
    await page.waitForTimeout(400)
    const after = await playback(page)
    const en = await ev(page, () => ({ lang: document.documentElement.lang, title: document.title, nav: [...document.querySelectorAll('nav button')].map(b => b.innerText) }))
    check('language switch to EN', en.lang === 'en' && en.title === 'Priliv - NeuroArt' && en.nav.join('|') === 'Installation|Algorithms|Error analysis', en)
    check('language switch keeps time, volume, solo, source and the audio element', after.mark === 'same-element' && after.t >= before.t && !after.paused && Math.abs(after.volume - .37) < 1e-6 && after.solo === 1 && after.source === before.source && after.media === 1, { before, after })
    leftovers.header = await cyr(page, 'header')
    check('no Russian left in the EN header', leftovers.header.length === 0, leftovers.header)

    await page.click('#info')
    await page.waitForSelector('#credits')
    leftovers.help = await cyr(page, '#dialog')
    check('no Russian left in the EN help', leftovers.help.length === 0, leftovers.help)
    await page.click('#credits summary')
    const cred = await ev(page, () => ({ open: document.getElementById('credits').open, text: document.getElementById('credits').innerText, href: document.getElementById('creditsFile').getAttribute('href'), download: document.getElementById('creditsFile').getAttribute('download') }))
    const needed = ['CC0', 'CC BY-SA 4.0', 'ds004148', 'ds005507', 'Yulin Wang', 'Healthy Brain Network', 'Prichard', '10.1038/s41597-022-01607-9', '10.1101/2024.10.03.615261', '10.1038/sdata.2017.181', '10.1103/PhysRevLett.73.951']
    check('licences expand with authors, terms, DOIs and modifications', cred.open && needed.every(k => cred.text.includes(k)), needed.filter(k => !cred.text.includes(k)))
    if (offline) {
      check('offline: Data-Credits.txt is a local download', /^blob:/.test(cred.href) && cred.download === 'Data-Credits.txt', cred)
      const text = await ev(page, () => window.__PRILIV_CREDITS__)
      check('offline: embedded Data-Credits.txt equals Stand/Source/ui/Data-Credits.txt', text === credits, text && text.length)
    } else {
      const body = await ev(page, async h => (await fetch(h)).text(), cred.href)
      check('web: /Data-Credits.txt is served and equals the source file', cred.href === '/Data-Credits.txt' && body === credits, { href: cred.href, bytes: body.length })
    }
    await shot(page, 'ux-help-en')
    await closeDialog(page)

    const lab = await cyr(page, '#lab')
    leftovers.lab = lab
    await ev(page, () => navigate(1))
    await page.waitForTimeout(600)
    leftovers.research1 = await cyr(page, '#research')
    await ev(page, () => navigate(2))
    await page.waitForTimeout(600)
    leftovers.research2 = await cyr(page, '#research')
    await ev(page, () => navigate(0))

    const hashes = {}
    for (const th of ['mint', 'iris', 'contrast']) {
      await page.click('#look')
      await page.waitForSelector('#lookMenu:popover-open')
      await page.click(`#lookMenu [data-theme-option=${th}]`)
      await page.keyboard.press('Escape')
      await page.waitForTimeout(250)
      await ev(page, () => window.render && window.render(true))
      const st = await ev(page, () => ({ theme: document.documentElement.dataset.theme, a: getComputedStyle(document.documentElement).getPropertyValue('--a').trim(), bg: getComputedStyle(document.body).backgroundColor, stored: JSON.parse(localStorage.getItem('priliv.prefs') || '{}').theme }))
      hashes[th] = { alpha: await canvasHash(page, 'alphaGraph'), bars: await canvasHash(page, 'bars'), traces: await canvasHash(page, 'traces'), ...st }
      check('palette ' + th + ' applied and stored', st.theme === th && st.stored === th, st)
      await shot(page, 'ux-theme-' + th)
    }
    check('palettes differ in CSS', new Set(Object.values(hashes).map(h => h.a + h.bg)).size === 3, hashes)
    check('canvas curves re-colour with the palette', new Set(Object.values(hashes).map(h => h.alpha)).size === 3 && new Set(Object.values(hashes).map(h => h.bars)).size === 3, hashes)
    const afterTheme = await playback(page)
    check('palette switch keeps the audio element and volume', afterTheme.mark === 'same-element' && Math.abs(afterTheme.volume - .37) < 1e-6 && afterTheme.media === 1, afterTheme)

    const tBefore = await playback(page)
    for (const [w, h] of [[844, 390], [390, 844], [1920, 1080], [1366, 768]]) { await page.setViewportSize({ width: w, height: h }); await page.waitForTimeout(150) }
    const tAfter = await playback(page)
    check('window size changes keep time and state', tAfter.mark === 'same-element' && tAfter.t >= tBefore.t && tAfter.solo === tBefore.solo && tAfter.source === tBefore.source, { tBefore, tAfter })

    await page.click('#look')
    await page.waitForSelector('#lookMenu:popover-open')
    await page.click('#lookMenu [data-theme-option=mint]')
    await page.click('#lookMenu [data-motion-toggle]')
    const rm = await ev(page, () => ({ motion: document.documentElement.dataset.motion, stored: JSON.parse(localStorage.getItem('priliv.prefs')).reducedMotion }))
    check('reduced motion toggle', rm.motion === 'reduce' && rm.stored === true, rm)
    await page.keyboard.press('Escape')
    await page.click('#lang button[data-lang=ru]')
    await page.reload()
    await page.waitForFunction(() => window.SIGNALS)
    const kept = await ev(page, () => ({ motion: document.documentElement.dataset.motion, theme: document.documentElement.dataset.theme, lang: document.documentElement.lang }))
    check('preferences survive a reload', kept.motion === 'reduce' && kept.theme === 'mint' && kept.lang === 'ru', kept)
    await ctx.close()
  }

  {
    const { ctx, page } = await open(browser, { tag: 'motion', reducedMotion: 'reduce' })
    const m = await ev(page, () => document.documentElement.dataset.motion)
    check('prefers-reduced-motion is the default', m === 'reduce', m)
    await ctx.close()
  }

  {
    const { ctx, page } = await open(browser, { tag: 'keys' })
    const seen = []
    for (let k = 0; k < 16; k++) {
      await page.keyboard.press('Tab')
      seen.push(await ev(page, () => { const a = document.activeElement; const cs = getComputedStyle(a); return { id: a.id || a.closest('[id]')?.id || a.tagName, text: (a.innerText || a.getAttribute('aria-label') || '').slice(0, 30), outline: cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) >= 2 } }))
    }
    const ids = seen.map(s => s.id)
    check('Tab reaches brand, sections, language, appearance, tour, profile, help and fullscreen', ['brand', 'menu', 'lang', 'look', 'tourBtn', 'profileBtn', 'info', 'full'].every(id => ids.includes(id)), ids)
    check('focused controls show a visible outline', seen.filter(s => ['lang', 'look', 'tourBtn', 'profileBtn', 'info', 'full'].includes(s.id)).every(s => s.outline), seen)
    await page.focus('#info')
    await page.keyboard.press('Enter')
    await page.waitForSelector('#credits')
    for (let k = 0; k < 30; k++) { await page.keyboard.press('Tab'); if (await ev(page, () => document.activeElement.tagName === 'SUMMARY')) break }
    await page.keyboard.press('Enter')
    check('keyboard opens help and expands the licences', await ev(page, () => document.getElementById('credits').open))
    await page.keyboard.press('Escape')
    check('Escape closes the dialog', await ev(page, () => !document.getElementById('dialog').open))
    await page.focus('#profileBtn')
    await page.keyboard.press('Enter')
    await page.waitForSelector('#historyToggle')
    await page.focus('#historyToggle')
    await page.keyboard.press('Enter')
    await page.waitForSelector('#consentOk')
    await page.focus('#consentOk')
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => document.getElementById('profileStatus')?.dataset.mode === 'idb')
    check('keyboard turns the history on', true)
    await page.keyboard.press('Escape')
    await page.focus('#tourBtn')
    await page.keyboard.press('Enter')
    await page.waitForSelector('#tourShort')
    check('tour opens with focus on the first route', await ev(page, () => document.activeElement.id === 'tourShort'))
    await page.keyboard.press('Enter')
    for (let k = 0; k < 3; k++) { await page.waitForSelector('#tourNext'); await ev(page, () => document.getElementById('tourNext').focus()); await page.keyboard.press('Enter'); await page.waitForTimeout(200) }
    await page.waitForSelector('#tourFree')
    await ev(page, () => document.getElementById('tourFree').focus())
    await page.keyboard.press('Enter')
    check('keyboard walks the 60-second route to free mode', await ev(page, () => document.getElementById('tour').hidden))
    await ctx.close()
  }

  {
    const { ctx, page } = await open(browser, { tag: 'history' })
    await session(page, sample(1, { fileName: 'secret-name.csv', raw: [[1, 2, 3]], audio: 'AAAA' }))
    await openProfile(page)
    let st = await status(page), list = await rows(page), db = await stored(page)
    check('history is off by default; a session lives only in this tab', st.mode === 'off' && list.length === 1 && !list[0].saved && !db.exists, { st, list, db })
    check('profile explains device-only storage, no sync, clearing and shared computers', await ev(page, () => { const t = document.getElementById('privacy').innerText; return /только в этом браузере/.test(t) && /синхронизац/.test(t) && /Очистка данных сайта/.test(t) && /общем компьютере/.test(t) }))
    check('nothing is persisted without consent', await ev(page, () => localStorage.getItem('priliv.history') === null))
    await shot(page, 'ux-profile-off')
    await page.click('#historyToggle')
    await page.waitForSelector('#consentBox')
    await shot(page, 'ux-profile-consent')
    await page.click('#consentOk')
    await page.waitForFunction(() => document.getElementById('profileStatus').dataset.mode === 'idb')
    await session(page, sample(2))
    await session(page, sample(3, { version: 'upload-2' }))
    await page.waitForTimeout(300)
    list = await rows(page); db = await stored(page)
    check('with consent new summaries are stored, the earlier one stays tab-only', db.records.length === 2 && list.length === 3 && list.filter(r => r.saved).length === 2, { list, n: db.records.length })
    const keys = [...new Set(db.records.flatMap(r => Object.keys(r)))].sort()
    check('stored records hold only id, n, date, duration, version, channels, peaks', keys.join(',') === 'channels,createdAt,durationS,id,n,peaks,version', keys)
    check('no file name, raw EEG or audio in storage', !JSON.stringify(db.records).includes('secret-name') && !JSON.stringify(db.records).includes('AAAA'))
    const memRow = list.find(r => !r.saved)
    await page.click(`.sessionRow[data-id="${memRow.id}"] .save`)
    await page.waitForTimeout(300)
    db = await stored(page)
    check('a tab-only session can be saved afterwards', db.records.length === 3, db.records.length)
    list = await rows(page)
    await page.click(`.sessionRow[data-id="${list[0].id}"] .open`)
    await page.waitForSelector('#summary')
    const sum = await ev(page, () => document.getElementById('summary').innerText)
    check('summary shows date, duration, version, channels, peaks and asks to choose the file again', /Длительность/.test(sum) && /Пик альфа/.test(sum) && /выберите тот же файл/.test(sum) && !/secret/.test(sum), sum.slice(0, 300))
    await ev(page, () => { window.__picked = 0; window.addEventListener('priliv:pick', () => { window.__picked++ }) })
    await shot(page, 'ux-profile-summary')
    await page.click('#pickFile')
    check('"choose the file again" asks the upload panel', await ev(page, () => window.__picked === 1 && !document.getElementById('dialog').open))
    await openProfile(page)
    list = await rows(page)
    const byVersion = await ev(page, () => [...document.querySelectorAll('.sessionRow')].map(r => r.dataset.id))
    const recs = (await stored(page)).records
    const versionOf = id => recs.find(r => r.id === id)?.version
    const sameA = byVersion.filter(id => versionOf(id) === 'upload-1')
    const other = byVersion.find(id => versionOf(id) === 'upload-2')
    await page.click(`.sessionRow[data-id="${sameA[0]}"] .pick input`)
    await page.click(`.sessionRow[data-id="${other}"] .pick input`)
    check('incompatible pair cannot be compared', await ev(page, () => document.getElementById('compareBtn').disabled && /нельзя сравнить/.test(document.getElementById('compareHint').innerText)))
    await page.click(`.sessionRow[data-id="${other}"] .pick input`)
    await page.click(`.sessionRow[data-id="${sameA[1]}"] .pick input`)
    await page.click('#compareBtn')
    await page.waitForSelector('#compareView svg')
    const cmp = await ev(page, () => ({ rows: document.querySelectorAll('#compareView tbody tr').length, dashed: !!document.querySelector('#compareView line[stroke-dasharray]'), markers: document.querySelectorAll('#compareView .mA,#compareView .mB').length }))
    check('two compatible sessions compare side by side with a chart (dash style and marker shape differ)', cmp.rows === 6 && cmp.dashed && cmp.markers === 4, cmp)
    await shot(page, 'ux-profile-compare')
    await page.click('#profileBack')
    await page.click(`.sessionRow[data-id="${sameA[0]}"] .del`)
    await page.waitForTimeout(300)
    check('delete one summary', (await stored(page)).records.length === 2 && (await rows(page)).length === 2)
    await closeDialog(page)
    await page.reload()
    await page.waitForFunction(() => window.SIGNALS)
    await openProfile(page)
    list = await rows(page)
    check('saved summaries survive a reload, tab-only ones do not', list.length === 2 && list.every(r => r.saved), list.length)
    await page.click('#clearBtn')
    await page.click('#clearOk')
    await page.waitForTimeout(300)
    check('clear history removes every summary', (await stored(page)).records.length === 0 && (await rows(page)).length === 0)
    await session(page, sample(4))
    await page.waitForTimeout(300)
    await page.click('#historyToggle')
    await page.waitForSelector('#offBox')
    check('turning history off offers to delete, checked by default', await ev(page, () => document.getElementById('eraseBox').checked))
    await page.click('#offOk')
    await page.waitForTimeout(400)
    db = await stored(page)
    st = await status(page)
    check('history off with erase deletes the database and the consent', !db.exists && st.mode === 'off' && await ev(page, () => localStorage.getItem('priliv.history') === null), { db, st })
    await ctx.close()
  }

  {
    const { ctx, page } = await open(browser, { tag: 'upload-path' })
    const hasInput = await ev(page, () => !!document.getElementById('uploadInput'))
    if (!hasInput) check('own file to saved summary: upload input present', false, 'no #uploadInput in this build')
    else {
      await openProfile(page)
      await page.click('#historyToggle'); await page.click('#consentOk')
      await page.waitForFunction(() => document.getElementById('profileStatus').dataset.mode === 'idb')
      await closeDialog(page)
      await ev(page, () => { window.__sessions = []; window.addEventListener('priliv:session', e => window.__sessions.push(e.detail)) })
      const csv = await ev(page, () => {
        const r = window.SIGNALS[0], n = r.raw[0].length
        const lines = ['t,' + r.channels.join(',')]
        for (let i = 0; i < n; i++) lines.push((i / 125).toFixed(3) + ',' + r.channels.map((_, c) => r.raw[c][i].toFixed(4)).join(','))
        return lines.join('\n') + '\n'
      })
      const t0 = Date.now()
      await page.setInputFiles('#uploadInput', { name: 'private-person-name.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) })
      await page.waitForFunction(() => window.__sessions.length === 1, null, { timeout: 30000 })
      const detail = await ev(page, () => window.__sessions[0])
      check('own file: the analysis emits one session summary', detail && detail.channels === 10 && Math.abs(detail.durationS - 30) < .05, { detail, ms: Date.now() - t0 })
      await page.waitForTimeout(300)
      const db = await stored(page)
      check('own file: the summary is saved with consent and holds no file name or samples', db.records.length === 1 && !JSON.stringify(db.records).includes('private-person') && JSON.stringify(db.records).length < 600, db.records)
      await page.reload()
      await page.waitForFunction(() => window.SIGNALS)
      await openProfile(page)
      const list = await rows(page)
      await page.click('.sessionRow .open')
      await page.waitForSelector('#summary')
      const text = await ev(page, () => document.getElementById('summary').innerText)
      const num = v => v.toFixed(2).replace('.', ',')
      check('own file: after a reload the saved summary opens with the same peaks', list.length === 1 && list[0].saved && text.includes(num(detail.peaks.alpha.value)) && text.includes(num(detail.peaks.beta.value)), text.slice(0, 260))
      await shot(page, 'ux-own-file-summary')
    }
    await ctx.close()
  }

  {
    const T0 = new Date('2026-12-19T12:00:00+03:00').getTime(), DAY = 86400000
    const { ctx, page } = await open(browser, { tag: 'limits', clock: T0 })
    await openProfile(page)
    await page.click('#historyToggle'); await page.click('#consentOk')
    await page.waitForFunction(() => document.getElementById('profileStatus').dataset.mode === 'idb')
    for (let k = 0; k < 5; k++) await session(page, sample(k))
    await page.clock.setFixedTime(T0 + 20 * DAY)
    for (let k = 5; k < 10; k++) await session(page, sample(k))
    await page.waitForTimeout(300)
    check('ten summaries over 20 days are kept', (await stored(page)).records.length === 10)
    await page.clock.setFixedTime(T0 + 31 * DAY)
    await page.reload()
    await page.waitForFunction(() => window.SIGNALS)
    await page.waitForTimeout(400)
    let recs = (await stored(page)).records
    check('summaries older than 30 days expire automatically', recs.length === 5 && recs.every(r => r.createdAt === T0 + 20 * DAY), recs.map(r => (r.createdAt - T0) / DAY))
    for (let k = 10; k < 35; k++) { await page.clock.setFixedTime(T0 + 31 * DAY + k * 1000); await session(page, sample(k)) }
    await page.waitForTimeout(400)
    recs = (await stored(page)).records
    const newest = Math.max(...recs.map(r => r.createdAt)), oldest = Math.min(...recs.map(r => r.createdAt))
    check('at most 20 summaries, the newest are kept', recs.length === 20 && newest === T0 + 31 * DAY + 34000 && oldest === T0 + 31 * DAY + 15000, { n: recs.length, newest: newest - T0, oldest: oldest - T0 })
    await openProfile(page)
    check('profile lists the 20 stored summaries', (await rows(page)).filter(r => r.saved).length === 20)
    await ctx.close()
  }

  const blockers = {
    blocked: () => { const deny = () => { throw new DOMException('denied', 'SecurityError') }; Object.defineProperty(window, 'indexedDB', { configurable: true, get: () => ({ open: deny, deleteDatabase: deny, databases: async () => [] }) }) },
    missing: () => { Object.defineProperty(window, 'indexedDB', { configurable: true, get: () => undefined }) },
    quota: () => { const put = IDBObjectStore.prototype.put; IDBObjectStore.prototype.put = function (v, k) { if (this.name === 'sessions') throw new DOMException('full', 'QuotaExceededError'); return put.call(this, v, k) } },
    localStorage: () => { const s = Storage.prototype.setItem; Storage.prototype.setItem = function (k, v) { if (String(k).startsWith('priliv')) throw new DOMException('denied', 'SecurityError'); return s.call(this, k, v) } },
  }
  for (const [name, init] of Object.entries(blockers)) {
    const { ctx, page } = await open(browser, { tag: 'storage-' + name, init })
    await openProfile(page)
    await page.click('#historyToggle'); await page.click('#consentOk')
    await page.waitForFunction(() => ['idb', 'memory'].includes(document.getElementById('profileStatus').dataset.mode))
    await session(page, sample(7))
    await page.waitForTimeout(300)
    const st = await status(page), list = await rows(page)
    const expect = { blocked: 'blocked', missing: 'unavailable', quota: 'quota', localStorage: 'blocked' }[name]
    check(`storage ${name}: honest memory-only status, the session stays in this tab`, st.mode === 'memory' && st.reason === expect && list.length === 1 && !list[0].saved, { st, list: list.length })
    if (name === 'localStorage') {
      await closeDialog(page)
      await page.click('#lang button[data-lang=en]')
      check('storage localStorage: language still switches in this tab', await ev(page, () => document.documentElement.lang === 'en'))
    }
    if (name === 'quota') await shot(page, 'ux-profile-quota')
    await ctx.close()
  }

  {
    const { ctx, page } = await open(browser, { tag: 'tour' })
    await page.click('#tourBtn')
    await page.click('#tourShort')
    const visits = []
    for (let k = 0; k < 4; k++) {
      await page.waitForTimeout(350)
      visits.push(await ev(page, () => ({ step: document.getElementById('tour').dataset.step, page, source, paused: au.paused, missing: !!document.getElementById('tourMissing') })))
      if (k === 0) {
        check('tour step 1 does not start sound by itself', visits[0].paused && visits[0].page === 0 && visits[0].source === 0, visits[0])
        await shot(page, 'ux-tour-short-1')
        await page.click('[data-act=listen]')
        await page.waitForFunction(() => !au.paused)
        check('sound starts from the presenter action', true)
      }
      if (k === 2) { await page.click('[data-act=synth]'); await page.waitForFunction(() => source === 1 && !au.paused); await shot(page, 'ux-tour-short-synth') }
      if (k < 3) await page.click('#tourNext')
    }
    check('60-second route visits scene, peaks, synthesis and analytics', visits.map(v => v.step).join(',') === 'listen,peaks,synth,check' && visits[3].page === 1, visits)
    await page.click('#tourFree')
    await page.click('#tourBtn')
    await page.click('#tourFull')
    const full = []
    for (let k = 0; k < 7; k++) {
      await page.waitForTimeout(450)
      full.push(await ev(page, () => ({ step: document.getElementById('tour').dataset.step, page, topic, missing: !!document.getElementById('tourMissing') })))
      if (k === 2) await shot(page, 'ux-tour-full-model')
      if (k === 4) { await page.click('[data-act=h10]'); await page.waitForTimeout(300); await shot(page, 'ux-tour-full-forecast') }
      if (k === 5) { await page.click('[data-act=prototype]'); await page.waitForTimeout(400); await shot(page, 'ux-tour-full-archive') }
      if (k < 6) await page.click('#tourNext')
    }
    const expected = [['record', 0], ['synth', 0], ['model', 1], ['error', 2], ['forecast', 2], ['archive', 1], ['dream', 1]]
    check('5-minute route follows page 14 of the audit', expected.every(([s, p], k) => full[k].step === s && full[k].page === p), full)
    check('research sections accept the tour focus (no manual fallback needed)', full.every(f => !f.missing), full.filter(f => f.missing).map(f => f.step))
    await page.click('#tourFree')
    check('exit to free mode hides the tour', await ev(page, () => document.getElementById('tour').hidden))
    await ctx.close()
  }

  for (const [w, h] of [[1366, 768], [1920, 1080], [390, 844], [844, 390]]) {
    const { ctx, page } = await open(browser, { tag: `size-${w}x${h}`, viewport: { width: w, height: h } })
    const lay = await ev(page, () => {
      const box = s => { const e = document.querySelector(s); if (!e || !e.getClientRects().length) return null; const r = e.getBoundingClientRect(); return { l: r.left, r: r.right, t: r.top, b: r.bottom } }
      const overlap = (a, b) => a && b && a.l < b.r - 1 && b.l < a.r - 1 && a.t < b.b - 1 && b.t < a.b - 1
      const brand = box('#brand'), nav = box('nav'), tools = box('.tools')
      const hidden = ['#lang', '#look', '#tourBtn', '#profileBtn', '#info'].filter(s => !box(s))
      const offscreen = [...document.querySelectorAll('.tools > *')].filter(e => e.getClientRects().length).filter(e => { const r = e.getBoundingClientRect(); return r.right > innerWidth + .5 || r.left < -.5 }).map(e => e.id)
      return { sw: document.documentElement.scrollWidth, iw: innerWidth, sh: document.body.scrollHeight, brandTools: overlap(brand, tools), navTools: overlap(nav, tools), hidden, offscreen }
    })
    check(`${w}x${h}: header tools visible, no overlap, no horizontal scroll`, lay.sw <= lay.iw && !lay.brandTools && !lay.navTools && !lay.hidden.length && !lay.offscreen.length && (w !== 1366 || lay.sh === 768), lay)
    await shot(page, `ux-${w}x${h}`)
    await page.click('#info'); await page.waitForSelector('#credits'); await shot(page, `ux-${w}x${h}-help`)
    const dlg = await ev(page, () => { const r = document.getElementById('dialog').getBoundingClientRect(); return { l: r.left, r: r.right, iw: innerWidth } })
    check(`${w}x${h}: help dialog fits the width`, dlg.l >= 0 && dlg.r <= dlg.iw, dlg)
    await closeDialog(page)
    await session(page, sample(1)); await session(page, sample(2))
    await openProfile(page); await shot(page, `ux-${w}x${h}-profile`)
    const prof = await ev(page, () => { const d = document.getElementById('dialog'); return { sw: d.scrollWidth, cw: d.clientWidth } })
    check(`${w}x${h}: profile has no horizontal overflow`, prof.sw <= prof.cw + 1, prof)
    await closeDialog(page)
    await page.click('#tourBtn'); await page.click('#tourFull'); await page.waitForTimeout(300)
    const tour = await ev(page, () => { const r = document.getElementById('tour').getBoundingClientRect(); return { l: r.left, r: r.right, t: r.top, b: r.bottom, iw: innerWidth, ih: innerHeight } })
    check(`${w}x${h}: tour panel inside the viewport`, tour.l >= 0 && tour.r <= tour.iw && tour.t >= 0 && tour.b <= tour.ih, tour)
    await shot(page, `ux-${w}x${h}-tour`)
    await ctx.close()
  }

  await browser.close()
  check('no page errors, console errors or external requests', errors.length === 0, errors)
  const report = { url, offline, when: new Date().toISOString(), passed: results.filter(r => r.ok).length, failed: results.filter(r => !r.ok).length, results, leftovers, errors }
  fs.writeFileSync(path.join(outDir, 'ux-report.json'), JSON.stringify(report, null, 1))
  console.log('leftovers (Russian text in EN mode):', JSON.stringify(leftovers))
  console.log(`passed ${report.passed} failed ${report.failed}`)
  if (report.failed) process.exit(1)
})().catch(e => { console.error(e); process.exit(1) })
