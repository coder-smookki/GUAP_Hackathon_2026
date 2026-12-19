/**
 * Scenario and smoothness check for Stand.html in a visible Chrome window with the GPU.
 * Usage from a folder next to Stand.html: node check_extra.cjs [soft]; STAND_URL selects a web copy.
 * Covers solo layers of both sources, pause, end, seeking, keyboard, analytics, fullscreen,
 * rotation, overlapped controls, the synthetic label in every mode and render timing.
 */
const {chromium}=require('playwright-core')
const assert=require('node:assert')
;(async()=>{
const soft=process.argv[2]==='soft',url=process.env.STAND_URL,origin=url&&new URL(url).origin
const b=await chromium.launch({headless:false,executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',args:soft?['--disable-webgl','--autoplay-policy=no-user-gesture-required']:['--autoplay-policy=no-user-gesture-required']})
const p=await b.newPage({viewport:{width:1366,height:768}})
p.setDefaultTimeout(10000)
const err=[],report={}
p.on('pageerror',e=>err.push(e.message))
p.on('console',m=>{if(m.type()==='error')err.push('Console: '+m.text())})
p.on('request',r=>{if(r.url().startsWith('http')&&!(origin&&r.url().startsWith(origin+'/')))err.push('External request '+r.url())})
const ev=(f,a)=>p.evaluate(f,a),click=s=>p.locator(s).first().click(),wait=(f,a)=>p.waitForFunction(f,a)
await p.goto(url||'file://'+process.cwd()+'/../Stand.html')
await wait(()=>window.SIGNALS&&ready)
report.webgl=await ev(()=>!!stage.getContext('webgl'))
const track=()=>ev(()=>{const k=Object.keys(WAVS).find(n=>WAVS[n]===au.src)||au.src.split('/').pop().replace(/\.[0-9a-f]{10}\.flac$/,'.wav');return {k,paused:au.paused,media:document.querySelectorAll('audio,video').length,source,solo}})
const layers={}
await click('#play');await wait(()=>!au.paused&&au.currentTime>.3)
layers.full0=await track()
await click('.alpha .solo');await wait(()=>ready&&solo===1&&!au.paused);layers.alpha0=await track()
await click('.beta .solo');await wait(()=>ready&&solo===2&&!au.paused);layers.beta0=await track()
await click('#source button:last-child');await wait(()=>ready&&source===1&&!au.paused);layers.beta1=await track()
await click('.alpha .solo');await wait(()=>ready&&solo===1&&!au.paused);layers.alpha1=await track()
await click('.alpha .solo');await wait(()=>ready&&solo===0&&!au.paused);layers.full1=await track()
report.layers=layers
const expect={full0:'real.wav',alpha0:'real-a.wav',beta0:'real-b.wav',beta1:'dream-b.wav',alpha1:'dream-a.wav',full1:'dream.wav'}
for(const [k,v] of Object.entries(expect)){if(layers[k].k!==v)err.push('Layer '+k+' plays '+layers[k].k);if(layers[k].media!==1)err.push('Media elements '+layers[k].media)}
await click('#play');await wait(()=>au.paused);const t0=await ev(()=>au.currentTime);await p.waitForTimeout(400)
report.pauseHolds=Math.abs(await ev(()=>au.currentTime)-t0)<1e-6
await ev(()=>seek(37.5));await click('#play');await wait(()=>au.ended,undefined,{timeout:5000})
report.endIcon=await ev(()=>$('play').getAttribute('aria-label'))
await ev(()=>seek(10));await p.keyboard.press('ArrowRight');report.arrow=await ev(()=>+au.currentTime.toFixed(2))
await p.keyboard.press('Shift+ArrowRight');report.shiftArrow=await ev(()=>+au.currentTime.toFixed(2))
await p.locator('body').focus();await p.keyboard.press('Space');await wait(()=>!au.paused);await p.keyboard.press('Space');await wait(()=>au.paused)
report.space='ok'
await click('#play');await wait(()=>!au.paused)
await p.keyboard.press('2');report.analyticsPauses=await ev(()=>au.paused&&page===1&&!$('research').hidden)
await p.keyboard.press('3');report.errorsPage=await ev(()=>page===2)
await p.keyboard.press('1');report.back=await ev(()=>page===0&&!$('lab').hidden)
const tagCheck=()=>ev(()=>{const el=$('dreamTag'),r=el.getBoundingClientRect(),hit=document.elementFromPoint(r.left+r.width/2,r.top+r.height/2);return {shown:!el.hidden&&r.width>0&&r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth,top:!!hit&&el.contains(hit),text:el.innerText}})
const covered=()=>ev(()=>['#play','.alpha .solo','.beta .solo','.alpha .peak','.beta .peak','#source button','#scenes button','#full','#focusMode','nav button'].flatMap(s=>[...document.querySelectorAll(s)]).filter(el=>{if(el.closest('[hidden]')||!el.getClientRects().length)return false;el.scrollIntoView({block:'center',inline:'center'});const r=el.getBoundingClientRect();const h=document.elementFromPoint(r.left+r.width/2,r.top+r.height/2);return !(h&&el.contains(h))}).map(el=>el.id||el.className||el.textContent.trim()))
const tags=[]
for(const [w,h] of [[1366,768],[1920,1080],[390,844],[844,390]]){
 await p.setViewportSize({width:w,height:h});await p.waitForTimeout(150)
 const blocked=await covered();await ev(()=>scrollTo(0,0));if(blocked.length)err.push(`Covered at ${w}x${h}: ${blocked}`)
 const overflow=await ev(()=>document.documentElement.scrollWidth>innerWidth);if(overflow)err.push(`Horizontal scroll at ${w}x${h}`)
 for(const m of [0,1,2])for(const wide of [false,true]){
  await ev(([m,wide])=>{chooseMode(m);if(document.body.classList.contains('wide')!==wide)focused();seek(19)},[m,wide])
  const t=await tagCheck();tags.push([w,h,m,wide,t.shown&&t.top]);if(!(t.shown&&t.top))err.push(`Synthetic label hidden ${w}x${h} scene ${m} wide ${wide}`)
 }
 await ev(()=>{if(document.body.classList.contains('wide'))focused();chooseMode(0)})
}
report.labelAt19=await ev(()=>$('dreamTag').innerText)
await p.setViewportSize({width:1366,height:768})
await click('#full');await wait(()=>!!document.fullscreenElement).catch(()=>err.push('Fullscreen did not open'))
await p.waitForTimeout(300);report.fullscreenTag=await tagCheck()
await ev(()=>document.exitFullscreen&&document.fullscreenElement&&document.exitFullscreen());await wait(()=>!document.fullscreenElement)
await click('#allChannels');report.dialogLabel=await ev(()=>$('modalbody').innerText.split('\n')[0]);await click('#closeDialog')
async function smooth(k){
 await ev(k=>{if(source!==k)changeSource(k);if(solo)isolate(solo);chooseMode(0);seek(2)},k)
 await wait(()=>ready)
 await ev(()=>{window.__f=[];window.__d=[];window.__raf=0;const orig=render;window.__orig=orig;window.render=function(force){const t=performance.now(),before=frame;orig(force);if(frame!==before)__f.push([t,frame]);__d.push(performance.now()-t)};(function loop(){__raf++;if(!au.paused)requestAnimationFrame(loop)})()})
 await ev(()=>{au.play()});await wait(()=>!au.paused)
 await ev(()=>requestAnimationFrame(function loop(){__raf++;if(!au.paused)requestAnimationFrame(loop)}))
 await p.waitForTimeout(6000)
 const r=await ev(()=>{au.pause();window.render=__orig;const f=__f,d=__d.slice().sort((a,b)=>a-b),span=(f.at(-1)[0]-f[0][0])/1000;let skips=0,gap=0;for(let i=1;i<f.length;i++){if(f[i][1]-f[i-1][1]>1)skips++;gap=Math.max(gap,f[i][0]-f[i-1][0])}return {seconds:+span.toFixed(2),framesShown:f.length,fps:+((f.length-1)/span).toFixed(1),skippedFrames:skips,maxGapMs:+gap.toFixed(1),renderMsMedian:+d[d.length>>1].toFixed(2),renderMsP95:+d[Math.floor(d.length*.95)].toFixed(2),renderMsMax:+d.at(-1).toFixed(2),rafPerSec:+(__raf/6).toFixed(0)}})
 return r
}
report.smoothReal=await smooth(0)
report.smoothSynth=await smooth(1)
console.log(JSON.stringify(report,null,1))
console.log('labels',tags.length,'errors',err)
await b.close()
if(err.length)process.exit(1)
})().catch(e=>{console.error(e);process.exit(1)})
