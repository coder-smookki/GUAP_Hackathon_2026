'use client'
/** Language switch, palette choice and reduced-motion toggle shared by the header and the profile. */
import { setPrefs, useT, usePrefs, type Lang, type Theme } from '@/lib/i18n'
import { dict } from '@/lib/i18n/ui'

const themes: Theme[] = ['mint', 'iris', 'contrast']
const langs: Lang[] = ['ru', 'en']

/** Two-button RU / EN switch; the pressed button is the current language. */
export function LangSwitch({ id }: { id?: string }) {
  const t = useT(dict)
  const lang = usePrefs(s => s.lang)
  return (
    <div id={id} className="langSwitch" role="group" aria-label={t('hdr.lang')}>
      {langs.map(l => (
        <button key={l} type="button" lang={l} data-lang={l} aria-pressed={lang === l} onClick={() => setPrefs({ lang: l })}>{l.toUpperCase()}</button>
      ))}
    </div>
  )
}

/** Palette radio buttons with swatches and the reduced-motion checkbox. */
export function LookOptions({ name }: { name: string }) {
  const t = useT(dict)
  const { theme, reducedMotion } = usePrefs()
  return (
    <div className="lookOptions">
      <fieldset>
        <legend>{t('look.palette')}</legend>
        <div className="themes">
          {themes.map(th => (
            <label key={th} className={'themeOpt' + (theme === th ? ' on' : '')} data-theme-option={th}>
              <input type="radio" name={name} value={th} checked={theme === th} onChange={() => setPrefs({ theme: th })} />
              <span className={'swatch ' + th} aria-hidden="true"><b /><b /></span>
              <span>{t(th === 'contrast' ? 'look.contrastLong' : 'look.' + th)}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <label className="motionOpt">
        <input type="checkbox" data-motion-toggle checked={reducedMotion} onChange={e => setPrefs({ reducedMotion: e.currentTarget.checked })} />
        <span><b>{t('look.motion')}</b><small>{t('look.motionHint')}</small></span>
      </label>
    </div>
  )
}
