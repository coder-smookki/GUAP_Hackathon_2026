'use client'
/**
 * Top bar: brand, the three sections, the RU / EN switch, the appearance menu (palette and
 * reduced motion), the jury tour, the device profile, the help and the fullscreen button.
 */
import { useEffect } from 'react'
import { engine } from '@/lib/engine'
import { useT, usePrefs } from '@/lib/i18n'
import { dict } from '@/lib/i18n/ui'
import { Icon } from '@/lib/icons'
import { setStand, useStand } from '@/lib/store'
import { closeTour, openTour } from './Tour'
import { UxIcon } from './ux/icons'
import { LangSwitch, LookOptions } from './ux/Look'
import { setUx, useUx } from './ux/state'

const sections = ['nav.lab', 'nav.algo', 'nav.errors']

/** Header of the stand. */
export default function Header() {
  const t = useT(dict)
  const lang = usePrefs(s => s.lang)
  const page = useStand(st => st.page)
  const tourOpen = useUx(s => s.tourOpen)
  useEffect(() => { document.title = t('doc.title') }, [lang])
  const profile = () => { setStand({ dialog: null }); setUx({ panel: 'profile' }) }
  return (
    <header>
      <button id="brand" aria-label={t('hdr.home')} onClick={() => engine.navigate(0)}>
        <svg width="48" height="42" viewBox="0 0 48 42" stroke="currentColor" fill="none" strokeWidth="1.85" strokeLinecap="round" aria-hidden="true"><path d="M2 25Q9 25 15 13T28 9T45 17M3 30Q11 30 18 18T31 14T46 22M6 34Q14 34 21 23T34 19T45 27M12 37Q19 37 25 28T37 25T43 31" /></svg><span>{t('hdr.brand')}</span>
      </button>
      <nav id="menu" aria-label={t('nav.label')}>
        {sections.map((key, k) => <button key={k} className={page === k ? 'on' : ''} aria-pressed={page === k} onClick={() => engine.navigate(k)}>{t(key)}</button>)}
      </nav>
      <div className="tools">
        <LangSwitch id="lang" />
        <button id="look" className="tool" popoverTarget="lookMenu" aria-label={t('hdr.look')} title={t('hdr.look')}><UxIcon name="palette" /></button>
        <button id="tourBtn" className="tool" aria-pressed={tourOpen} aria-label={t('hdr.tour')} title={t('hdr.tour')} onClick={() => (tourOpen ? closeTour() : openTour())}><UxIcon name="tour" /><span>{t('hdr.tour')}</span></button>
        <button id="profileBtn" className="tool" aria-label={t('hdr.profileLong')} title={t('hdr.profileLong')} onClick={profile}><UxIcon name="user" /><span>{t('hdr.profile')}</span></button>
        <button id="info" className="tool" title={t('hdr.help')} aria-label={t('hdr.help')} onClick={() => { setUx({ panel: null }); setStand({ dialog: 'about' }) }}><Icon name="question" /><span>{t('hdr.help')}</span></button>
        <button id="full" aria-label={t('hdr.full')} title={t('hdr.full')} onClick={() => engine.fullscreen()}><Icon name="full" /></button>
      </div>
      <div id="lookMenu" popover="auto" role="dialog" aria-labelledby="lookTitle">
        <div className="row"><b id="lookTitle">{t('look.title')}</b><button type="button" className="close" popoverTarget="lookMenu" popoverTargetAction="hide" aria-label={t('look.close')} title={t('look.close')}><UxIcon name="close" /></button></div>
        <LookOptions name="themeHeader" />
        <small>{t('look.stored')}</small>
      </div>
    </header>
  )
}
