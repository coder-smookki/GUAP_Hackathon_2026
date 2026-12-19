/**
 * Browser check of the analytics pages (Research.tsx) of the Next.js stand.
 *
 * Usage: STAND_URL=http://127.0.0.1:PORT/ node check_research.cjs [mode]
 *   mode "full" (default): every section renders charts, numbers equal R/stand/*.json,
 *     the archive has 6 queries x 10 neighbours x 2 versions, every matrix cell of every model
 *     opens its real windows, a permuted model order keeps the selected model, a failed export
 *     shows its fallback, the tour event works, both languages and four viewports.
 *   mode "missing": a build made without experiment exports shows "not collected" fallbacks
 *     while the competition charts and the scene still work.
 * IMPROVEMENTS_DIR selects the run root (default ~/NeuroArt-build/improvements/20261219-1725).
 * Exit code 1 on any failed check, console error, page error or external request.
 */
const { chromium } = require('playwright-core')
const fs = require('node:fs'), path = require('node:path'), os = require('node:os')

const url = process.env.STAND_URL, origin = url && new URL(url).origin
const mode = process.argv[2] || 'full'
const R = process.env.IMPROVEMENTS_DIR || path.join(os.homedir(), 'NeuroArt-build/improvements/20261219-1725')
const read = n => { const f = path.join(R, 'stand', n + '.json'); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf8')) : null }
const fails = [], notes = [], errs = []
const ok = (cond, msg) => { if (!cond) fails.push(msg); return !!cond }
const ru = (n, d) => Number(n).toLocaleString('ru-RU', { minimumFractionDigits: d, maximumFractionDigits: d })

;(async () => {
  if (!url) throw new Error('STAND_URL is required')
  const b = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', args: ['--enable-unsafe-swiftshader'] })

  /** New page with error and network tracking; `routes` intercept data files. */
  async function open(w = 1366, h = 768, routes = null, lang = 'ru') {
    const ctx = await b.newContext({ viewport: { width: w, height: h } })
    await ctx.addInitScript(l => { try { localStorage.setItem('priliv.prefs', JSON.stringify({ lang: l, theme: 'mint', reducedMotion: true })) } catch (e) {} }, lang)
    const p = await ctx.newPage()
    p.setDefaultTimeout(15000)
    p.on('pageerror', e => errs.push(`${w}x${h} ${e.message}`))
    p.on('console', m => { if (m.type() === 'error' && !(routes && /404|Failed to load resource/.test(m.text()))) errs.push(`${w}x${h} console ${m.text()}`) })
    p.on('request', r => { if (r.url().startsWith('http') && !r.url().startsWith(origin + '/')) errs.push('External request ' + r.url()) })
    if (routes) await routes(p)
    await p.goto(url)
    await p.waitForFunction(() => window.SIGNALS && window.ready, null, { timeout: 30000 })
    return p
  }
  /** Open analytics page `pg` (1 or 2) on section index `tp` and wait for the charts. */
  async function section(p, pg, tp) {
    await p.evaluate(([pg, tp]) => { window.navigate(pg); window.topic = tp }, [pg, tp])
    await p.waitForFunction(() => !document.querySelector('#research .rx-fallback.loading'), null, { timeout: 15000 }).catch(() => {})
    await p.waitForTimeout(400)
  }
  const sectionStats = p => p.evaluate(() => ({
    charts: document.querySelectorAll('#research svg.rx-chart').length,
    missing: document.querySelectorAll('#research .rx-fallback[data-status=missing]').length,
    error: document.querySelectorAll('#research .rx-fallback[data-status=error]').length,
    badgesExp: document.querySelectorAll('#research .rx-badge.exp').length,
    badgesComp: document.querySelectorAll('#research .rx-badge.comp').length,
    overflow: document.documentElement.scrollWidth > innerWidth,
    keys: (document.querySelector('#research').innerText.match(/\b(arc|fc|syn|spd|states|err|chain|diff|abl|split|col|unit|class|eyes)\.[a-zA-Z]+/g) || []).slice(0, 5),
  }))

  const SECTIONS = [[1, 0, 'states'], [1, 1, 'forecast'], [1, 2, 'archive'], [1, 3, 'synth'], [1, 4, 'm1'], [2, 0, 'states'], [2, 1, 'forecast'], [2, 2, 'archive']]

  if (mode === 'missing') {
    const p = await open()
    for (const [pg, tp, name] of SECTIONS) {
      await section(p, pg, tp)
      const s = await sectionStats(p)
      ok(s.missing > 0, `missing: section ${pg}/${tp} (${name}) shows no "not collected" fallback`)
      ok(s.error === 0, `missing: section ${pg}/${tp} shows an error fallback`)
      if (name !== 'm1') ok(s.charts > 0, `missing: section ${pg}/${tp} lost its competition charts`)
      const txt = await p.evaluate(() => document.querySelector('#research .rx-fallback[data-status=missing]')?.innerText || '')
      ok(/Данные эксперимента не собраны/.test(txt), `missing: fallback text on ${pg}/${tp} is "${txt.slice(0, 60)}"`)
      notes.push(`missing ${pg}/${tp} ${name}: charts ${s.charts}, fallbacks ${s.missing}`)
    }
    await p.evaluate(() => window.navigate(0))
    ok(await p.evaluate(() => window.ready && !!window.SIGNALS), 'missing: scene not ready after visiting analytics')
    await p.context().close()
  } else {
    const A = read('archive'), S = read('states'), F = read('forecast'), Y = read('synth'), M = read('m1')
    const p = await open()

    for (const [pg, tp, name] of SECTIONS) {
      await section(p, pg, tp)
      const s = await sectionStats(p)
      ok(s.charts > 0, `section ${pg}/${tp} (${name}) has no charts`)
      ok(s.missing === 0 && s.error === 0, `section ${pg}/${tp} (${name}) shows a fallback (${s.missing}/${s.error})`)
      ok(s.badgesExp > 0, `section ${pg}/${tp} (${name}) has no experiment badge`)
      ok(!s.keys.length, `section ${pg}/${tp} shows raw dictionary keys ${s.keys}`)
      notes.push(`section ${pg}/${tp} ${name}: charts ${s.charts}, exp badges ${s.badgesExp}, comp badges ${s.badgesComp}`)
    }

    /** The team choice is shown as selected by default, whatever the order of the lists. */
    async function selectedDefaults(pg, label) {
      if (A) { await section(pg, 1, 2); const on = await pg.$eval('[data-rx=version][aria-checked=true]', x => x.dataset.id); ok(on === A.methods.find(m => m.selected).id, `${label}: archive default version ${on}`) }
      if (S) {
        await section(pg, 1, 0)
        const act = await pg.$$eval('#research .rx-panel[data-layer=exp] g.rx-hit[aria-pressed=true]', gs => gs.map(g => g.getAttribute('aria-label')))
        const sName = S.models.find(m => m.selected).name
        ok(act.some(a => a && a.startsWith(sName)), `${label}: experiment states selection ${act} instead of ${sName}`)
      }
      if (Y) { await section(pg, 1, 3); const t = await pg.evaluate(() => document.querySelector('#research').textContent); ok(t.includes(Y.fixed[Y.methods.find(m => m.selected).id].seed + ''), `${label}: fixed seed of the selected generator not shown`) }
    }
    await selectedDefaults(p, 'default order')

    if (A) {
      await section(p, 1, 2)
      let rows = 0
      for (const m of A.methods) {
        await p.click(`[data-rx=version][data-id="${m.id}"]`)
        const card = await p.locator(`[data-rx=version][data-id="${m.id}"]`).innerText()
        const t = A.totals[m.id]
        ok(card.includes(`${t.hits}/${t.of}`) && card.includes(`${t.top1}/${t.n}`), `archive card ${m.id} "${card.replace(/\s+/g, ' ')}" lacks ${t.hits}/${t.of} or ${t.top1}/${t.n}`)
        for (const q of A.queries) {
          await p.click(`[data-rx=query][data-id="${q.id}"]`)
          const run = q.by_method[m.id]
          const chip = await p.locator(`[data-rx=query][data-id="${q.id}"]`).innerText()
          ok(chip.includes(`${run.hits}/10`), `archive chip ${m.id}/${q.id} "${chip}" lacks ${run.hits}/10`)
          const got = await p.$$eval('[data-rx=neighbours] tbody tr', trs => trs.map(tr => ({ id: tr.querySelector('[data-rx=neighbour]')?.dataset.id, rank: +tr.querySelector('[data-rx=neighbour]')?.dataset.rank, cells: [...tr.children].map(td => td.innerText.trim()) })))
          ok(got.length === run.neighbours.length && got.length === 10, `archive ${m.id}/${q.id}: ${got.length} rows`)
          run.neighbours.forEach((n, i) => {
            const g = got[i] || { cells: [] }
            const hitTxt = g.cells[5] || ''
            ok(g.id === n.id && g.rank === n.rank && g.cells[2] === n.code && g.cells[4] === ru(n.score, 3) && (n.hit ? /Верно/.test(hitTxt) : /Ошибка/.test(hitTxt)),
              `archive ${m.id}/${q.id} row ${i + 1}: ${JSON.stringify(g)} vs ${JSON.stringify(n)}`)
            rows++
          })
          const tb = await p.locator('[data-rx=neighbours]').getAttribute('data-query')
          ok(tb === q.id, `archive table shows ${tb} instead of ${q.id}`)
        }
      }
      ok(rows === 120, `archive verified ${rows} rows instead of 120`)
      notes.push(`archive rows verified: ${rows}`)
      await p.click(`[data-rx=neighbour][data-rank="4"]`)
      const legend = await p.locator('#rx-archive .rx-legend').first().innerText()
      ok(/№ 4|no\. 4/.test(legend), `archive neighbour 4 not shown in the spectrum legend: ${legend}`)
    }

    if (S) {
      await section(p, 1, 0)
      const txt = await p.evaluate(() => [...document.querySelectorAll('#research .rx-panel')].map(x => x.textContent).join('\n'))
      for (const m of S.models) {
        const r = S.results[m.id]
        ok(txt.includes(ru(r.loso.f1, 3)) && txt.includes(ru(r.validation.f1, 3)), `states ${m.id}: LOSO ${ru(r.loso.f1, 3)} or validation ${ru(r.validation.f1, 3)} not shown`)
        if (r.triples) ok(txt.includes(ru(r.triples.mean, 3)), `states ${m.id}: triples mean ${ru(r.triples.mean, 3)} not shown`)
      }
      await section(p, 2, 0)
      const classes = S.classes.map(c => c.id)
      const truth = Object.fromEntries(S.windows.map(w => [w.id, w.truth]))
      const options = await p.$$eval('[data-rx=errModel] option', os => os.map(o => o.value))
      let cells = 0, windows = 0
      for (const id of options) {
        await p.selectOption('[data-rx=errModel]', id)
        const pred = S.results[id] ? Object.fromEntries(S.windows.map((w, i) => [w.id, classes[S.results[id].validation.pred[i]]])) : null
        for (let i = 0; i < classes.length ** 2; i++) {
          await p.click(`[data-cmd=cell][data-index="${i}"]`)
          const n = +(await p.locator(`[data-cmd=cell][data-index="${i}"]`).innerText())
          const ids = await p.$$eval('#research [data-rx=window]', bs => bs.map(x => x.dataset.id))
          ok(ids.length === n, `states model ${id} cell ${i}: ${ids.length} windows listed, cell says ${n}`)
          const a = classes[Math.floor(i / classes.length)], g = classes[i % classes.length]
          for (const w of ids) { ok(truth[w] === a && (!pred || pred[w] === g), `states model ${id} cell ${i}: window ${w} is ${truth[w]}/${pred && pred[w]}`); windows++ }
          if (n) {
            await p.click('#research [data-cmd=next]')
            const lab = await p.locator('#research .counter span').innerText()
            ok(lab.includes(`${n > 1 ? 2 : 1} из ${n}`), `states model ${id} cell ${i}: counter "${lab}" after next`)
          }
          cells++
        }
      }
      notes.push(`states: ${options.length} models, ${cells} cells, ${windows} windows checked`)
    }

    if (F) {
      await section(p, 1, 1)
      const txt = await p.evaluate(() => document.querySelector('#research').textContent)
      for (const m of F.methods) { const s = F.loso.by_method[m.id]; ok(txt.includes(ru(s.mae, 4)), `forecast ${m.id}: LOSO MAE ${ru(s.mae, 4)} not shown`) }
      ok(txt.includes(ru(F.largest_errors[0].abs_err, 3)), 'forecast: largest error not shown')
      await section(p, 2, 1)
      const sel = await p.$eval('#research select[data-cmd=query]', s => s.options[s.selectedIndex].text)
      ok(sel === F.jump.id, `forecast error page opens ${sel} instead of the largest error ${F.jump.id}`)
    }

    if (Y) {
      await section(p, 1, 3)
      const txt = await p.evaluate(() => document.querySelector('#research').textContent)
      for (const m of Y.methods) { const s = Y.summary[m.id]; ok(txt.includes(ru(s.jsd_mean, 4)) && txt.includes(ru(s.df1_median, 4)), `synth ${m.id}: JSD ${ru(s.jsd_mean, 4)} or Me dF1 ${ru(s.df1_median, 4)} not shown`) }
      ok(txt.includes(ru(Y.fixed.submitted.jsd, 4)), 'synth: fixed-seed JSD not shown')
      const accepted = Y.methods.filter(m => m.accepted && !m.selected).length
      ok(accepted > 0 || /Ни один из/.test(txt), 'synth: verdict that no generator passed is not shown')
    }

    if (M) {
      await section(p, 1, 4)
      const txt = await p.evaluate(() => document.querySelector('#research').textContent)
      ok(txt.includes(ru(M.speed.speedup_median, 2) + 'x'), `m1: speed-up ${ru(M.speed.speedup_median, 2)}x not shown`)
      ok(txt.includes(String(M.pcm.diff)) && txt.includes(ru(M.pcm.total, 0)), 'm1: PCM parity not shown')
    }

    await section(p, 1, 0)
    await p.evaluate(() => window.dispatchEvent(new CustomEvent('priliv:tour', { detail: { page: 2, topic: 'archive', focus: '470754fcbd95', variant: 'prototype', handled: false } })))
    await p.waitForTimeout(800)
    if (A) {
      const on = await p.$eval('[data-rx=version][aria-checked=true]', x => x.dataset.id)
      const proto = A.methods.find(m => m.experimental).id
      ok(on === proto, `tour: version ${on} instead of ${proto}`)
      const q = await p.locator('[data-rx=neighbours]').getAttribute('data-query')
      ok(q === '470754fcbd95', `tour: query ${q}`)
    }
    const ev = await p.evaluate(() => { const d = { page: 2, topic: 'forecast', focus: '16d650efe936', variant: 'h10', handled: false }; window.dispatchEvent(new CustomEvent('priliv:tour', { detail: d })); return d.handled })
    ok(ev === true, 'tour: event not marked handled')
    await p.waitForTimeout(500)
    ok(await p.$eval('#research [data-cmd=hz][data-index="1"]', x => x.classList.contains('on')), 'tour: +10 s horizon not selected')
    await p.context().close()

    const reverse = o => Object.fromEntries(Object.entries(o).reverse())
    const perm = async pg => {
      await pg.route(/\/data\/evidence\.[0-9a-f]+\.json$/, async r => {
        const j = await (await r.fetch()).json()
        j.states.models.reverse(); j.forecast.methods.reverse(); j.archive.methods.reverse(); j.synthesis.methods.reverse()
        await r.fulfill({ json: j })
      })
      await pg.route(/\/data\/research-states\.[0-9a-f]+\.json$/, async r => { const j = await (await r.fetch()).json(); j.models.reverse(); j.results = reverse(j.results); await r.fulfill({ json: j }) })
      await pg.route(/\/data\/research-archive\.[0-9a-f]+\.json$/, async r => { const j = await (await r.fetch()).json(); j.methods.reverse(); await r.fulfill({ json: j }) })
      await pg.route(/\/data\/research-forecast\.[0-9a-f]+\.json$/, async r => { const j = await (await r.fetch()).json(); j.methods.reverse(); await r.fulfill({ json: j }) })
      await pg.route(/\/data\/research-synth\.[0-9a-f]+\.json$/, async r => { const j = await (await r.fetch()).json(); j.methods.reverse(); await r.fulfill({ json: j }) })
    }
    const q = await open(1366, 768, perm)
    await section(q, 1, 0)
    const picked = await q.$$eval('#research .model', bs => bs.map(x => ({ id: x.dataset.id, pick: !!x.querySelector('.pick'), active: x.classList.contains('active') })))
    const evSel = JSON.parse(fs.readFileSync(path.join(__dirname, 'ui', 'evidence.js'), 'utf8').replace(/^window\.EVIDENCE=/, '').replace(/;\s*$/, '')).states.models.find(m => m.selected).id
    ok(picked[0] && picked[0].id !== evSel || picked.length < 2, 'permutation: list order did not change')
    ok(picked.filter(x => x.pick).map(x => x.id).join() === evSel && picked.filter(x => x.active).map(x => x.id).join() === evSel, `permutation: selected ${JSON.stringify(picked)} instead of ${evSel}`)
    await section(q, 2, 0)
    const evAll = JSON.parse(fs.readFileSync(path.join(__dirname, 'ui', 'evidence.js'), 'utf8').replace(/^window\.EVIDENCE=/, '').replace(/;\s*$/, ''))
    const selM = evAll.states.models.find(m => m.selected), mat = selM.validation.matrix
    const right = mat.reduce((s, r, i) => s + r[i], 0), total = mat.flat().reduce((a, b) => a + b, 0)
    const lead = await q.locator('#research .two > div p').first().innerText()
    ok(lead.includes(`${right} из ${total}`), `permutation: error page lead "${lead}" lacks ${right} из ${total}`)
    const selName = await q.$eval('[data-rx=errModel]', s => s.options[s.selectedIndex].text)
    ok(/\*/.test(selName), `permutation: error page model "${selName}" is not the team choice`)
    if (S) {
      await section(q, 1, 0)
      const activeExp = await q.$$eval('#research .rx-panel[data-layer=exp] g.rx-hit[aria-pressed=true]', gs => gs.map(g => g.getAttribute('aria-label')))
      const sName = S.models.find(m => m.selected).name
      ok(activeExp.some(a => a && a.startsWith(sName)), `permutation: experiment selection ${activeExp} instead of ${sName}`)
    }
    if (A) {
      await section(q, 1, 2)
      const on = await q.$eval('[data-rx=version][aria-checked=true]', x => x.dataset.id)
      ok(on === A.methods.find(m => m.selected).id, `permutation: archive default version ${on}`)
    }
    await section(q, 1, 1)
    const fAct = await q.$eval('#research .model.active', x => x.dataset.id)
    const fSel = JSON.parse(fs.readFileSync(path.join(__dirname, 'ui', 'evidence.js'), 'utf8').replace(/^window\.EVIDENCE=/, '').replace(/;\s*$/, '')).forecast.methods.find(m => m.selected).id
    ok(fAct === fSel, `permutation: forecast active ${fAct} instead of ${fSel}`)
    notes.push(`permutation: selected states model ${evSel}, forecast ${fSel} kept`)
    await q.context().close()

    const broken = async pg => { await pg.route(/\/data\/research-[a-z0-9]+\.[0-9a-f]+\.json$/, r => r.fulfill({ status: 404, body: 'not found' })) }
    const r404 = await open(1366, 768, broken)
    for (const [pg, tp, name] of SECTIONS) {
      await section(r404, pg, tp)
      const s = await sectionStats(r404)
      ok(s.error > 0, `404: section ${pg}/${tp} (${name}) shows no error fallback`)
      if (name !== 'm1') ok(s.charts > 0, `404: section ${pg}/${tp} lost its competition charts`)
    }
    await r404.evaluate(() => window.navigate(0))
    ok(await r404.evaluate(() => window.ready), '404: scene not ready')
    await r404.context().close()

    const en = await open(1366, 768, null, 'en')
    for (const [pg, tp, name] of SECTIONS) {
      await section(en, pg, tp)
      const s = await sectionStats(en)
      ok(!s.keys.length, `en: section ${pg}/${tp} shows raw keys ${s.keys}`)
      if (pg === 1 && tp === 0) ok(/Algorithm comparison/.test(await en.locator('#research h1').innerText()), 'en: heading not translated')
      const cyr = await en.evaluate(() => [...new Set((document.querySelector('#research').innerText.match(/[А-Яа-яЁё][А-Яа-яЁё ,.+-]{2,}/g) || []))].slice(0, 8))
      ok(!cyr.length, `en: Russian text on ${pg}/${tp} (${name}): ${cyr.join(' | ')}`)
    }
    await en.context().close()

    for (const [w, h] of [[1366, 768], [1920, 1080], [390, 844], [844, 390]]) {
      const v = await open(w, h)
      for (const [pg, tp, name] of SECTIONS) {
        await section(v, pg, tp)
        const s = await sectionStats(v)
        ok(!s.overflow, `${w}x${h}: horizontal scroll on ${pg}/${tp} (${name})`)
      }
      await v.context().close()
    }
  }
  await b.close()
  console.log(notes.join('\n'))
  console.log('failed checks', fails.length, fails.slice(0, 40))
  console.log('errors', errs)
  if (fails.length || errs.length) process.exit(1)
})().catch(e => { console.error(e); process.exit(1) })
