'use client'
/**
 * Compact "Sources and licences" block of the help: one summary line that expands to the
 * authorship, licence terms, modification notes and links from the organisers' LICENSES.txt
 * and Stand/Source/ui/Data-Credits.txt. The full original text is the static file
 * /Data-Credits.txt; the offline build passes it in `window.__PRILIV_CREDITS__` instead.
 */
import { useEffect, useState, type ReactNode } from 'react'
import { useT } from '@/lib/i18n'
import { dict } from '@/lib/i18n/ui'
import { UxSvg } from './icons'

const CREDITS_URL = '/Data-Credits.txt'

/** External link that opens in a new tab without a referrer. */
function Ext({ href, children }: { href: string; children: ReactNode }) {
  return <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>
}

/** Link to the full Data-Credits.txt: the static file on the site, a local download offline. */
function FullText() {
  const t = useT(dict)
  const [offline, setOffline] = useState<string | null>(null)
  useEffect(() => {
    const text = (window as unknown as { __PRILIV_CREDITS__?: unknown }).__PRILIV_CREDITS__
    if (typeof text !== 'string') return
    const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }))
    setOffline(url)
    return () => URL.revokeObjectURL(url)
  }, [])
  return offline
    ? <a id="creditsFile" href={offline} download="Data-Credits.txt">{t('cred.full')}</a>
    : <a id="creditsFile" href={CREDITS_URL} target="_blank" rel="noopener noreferrer">{t('cred.full')}</a>
}

/** Expandable sources and licences block. */
export default function Credits() {
  const t = useT(dict)
  return (
    <details className="credits" id="credits">
      <summary><i className="ic" aria-hidden="true"><UxSvg name="book" /></i><b>{t('cred.title')}</b><span>{t('cred.line')}</span></summary>
      <div className="credBody">
        <section>
          <h4>{t('cred.wangT')}</h4>
          <p>Yulin Wang, Wei Duan, Lihong Ding, Debo Dong, Xu Lei. A test-retest resting and cognitive state EEG dataset.</p>
          <p className="links">
            <Ext href="https://doi.org/10.18112/openneuro.ds004148.v1.0.0">doi:10.18112/openneuro.ds004148.v1.0.0</Ext>
            <Ext href="https://doi.org/10.1038/s41597-022-01607-9">doi:10.1038/s41597-022-01607-9</Ext>
          </p>
          <p>{t('cred.licence')}: <Ext href="https://creativecommons.org/publicdomain/zero/1.0/">CC0 1.0</Ext></p>
        </section>
        <section>
          <h4>{t('cred.hbnT')}</h4>
          <p>Healthy Brain Network (HBN) EEG Release 3, Child Mind Institute. Seyed Yahya Shirazi, Alexandre Franco, Mauricio Scopel Hoffmann, Nathalia B. Esper, Dung Truong, Arnaud Delorme, Michael Milham, Scott Makeig.</p>
          <p className="links">
            <Ext href="https://doi.org/10.18112/openneuro.ds005507.v1.0.1">doi:10.18112/openneuro.ds005507.v1.0.1</Ext>
            <Ext href="https://doi.org/10.1101/2024.10.03.615261">doi:10.1101/2024.10.03.615261</Ext>
            <Ext href="https://doi.org/10.1038/sdata.2017.181">doi:10.1038/sdata.2017.181</Ext>
          </p>
          <p>{t('cred.licence')}: <Ext href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</Ext>. {t('cred.hbnTerms')}</p>
        </section>
        <section>
          <h4>{t('cred.orgT')}</h4>
          <p>{t('cred.org')}</p>
        </section>
        <section>
          <h4>{t('cred.teamT')}</h4>
          <p>{t('cred.team')} <Ext href="https://doi.org/10.1103/PhysRevLett.73.951">doi:10.1103/PhysRevLett.73.951</Ext></p>
        </section>
        <p>{t('cred.ids')}</p>
        <p className="credFoot"><small>{t('cred.checked')}</small><FullText /></p>
      </div>
    </details>
  )
}
