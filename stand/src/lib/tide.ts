/**
 * Particle scene of the installation: WebGL jellyfish, wave and orbit with 171 490 points,
 * and a simplified Canvas 2D version when WebGL is not available. Ported from the original stand;
 * the four particle colours are uniforms so a theme can replace them (setPalette), and the
 * defaults are exactly the original constants.
 */
export type Draw=((mode: number,t: number,a: number,b: number,h: number,x: number,y: number)=>void)&{setPalette?: (p: number[][]|null)=>void}
/** Original particle colours: blue, jade, violet, rose (linear RGB 0..1). */
export const SCENE_PALETTE: number[][]=[[.05,.64,1],[.12,1,.88],[.48,.29,1],[1,.27,.64]]
export function createTide(canvas: HTMLCanvasElement): Draw {
const gl=canvas.getContext('webgl',{antialias:false,alpha:true,preserveDrawingBuffer:true})
if(!gl) return tideFallback(canvas)
const vertex=`
precision highp float;
attribute vec4 seed;
uniform vec4 flow;
uniform vec4 frame;
uniform vec2 drag;
uniform vec3 pal0,pal1,pal2,pal3;
uniform int mode;
varying vec4 light;
const float tau=6.283185307;
void main(){
 float u=seed.x,v=seed.y,r=seed.z,id=seed.w,t=flow.x,a=flow.y,b=flow.z,h=flow.w;
 float phi=tau*u, size=1., strength=.4;
 vec3 p=vec3(0.);
 vec3 blue=pal0, jade=pal1,vio=pal2,rose=pal3;
 vec3 col=blue;
 if(id<0.){
   p=vec3((u-.5)*frame.x,(v-.5)*1.13,r*.8-.4);
   p.y+=.035*sin(u*37.+t*.55)+.02*sin(t*.4+v*60.);
   p.x+=.04*cos(t*.46+r*65.);
   size=.55+pow(r,12.)*3.4;
   if(id< -1.5)size=9.+r*34.;
   strength=(.15+.6*r)*(.6+.4*sin(180.*r+v*100.+t*1.6));
   if(id< -1.5)strength*=.15;
   col=mix(blue,jade,v);if(u<.5)col=mix(vio,rose,r);
 }else if(mode==0){
   float pulse=sin(2.4*t+.45)*.5+.5, radius=.284+.098*a+.018*pulse;
   float lat=v*1.82;
   float arc=sin(phi*16.+.6*sin(phi*4.)+.36*t);
   float scallop=.55*sin(phi*8.+t*.4)+.3*sin(phi*16.-t*.72)+.15*cos(phi*32.);
   float q=lat+.065*scallop*pow(v,4.);
   float ring=radius*sin(q)*(1.+.037*scallop+.014*sin(3.*phi+t)+.012*arc);
   float y=.105+.226*cos(q)+.025*scallop*v*v*v+.018*pulse;
   float strand=fract(phi*32./tau);
   if(id==1. || id==2. || id==3. || id==4.){
     if(id==2.){
       q=1.79+.085*sin(v*6.28)+.09*scallop;
       ring=radius*(.977+.027*cos(v*tau)+.022*scallop);
       y=.105+.226*cos(q)+.021*scallop+.018*pulse;
     }
     if(id==3.){
       ring*=.84+.08*arc; y=.074+.125*cos(q)+.022*sin(4.*phi+v*5.+t);
     }
     if(id==4.){
       ring*=1.005+r*.12; y+=(r-.5)*.045;
     }
     p=vec3(ring*cos(phi),y,ring*sin(phi));
     float fine=pow(.5+.5*cos(phi*96.+3.*sin(v*4.+phi*5.+t*.4)),9.);
     strength=(.11+.17*arc*arc+.4*fine+.3*pow(.5+.5*arc,9.))*(.4+v);
     strength*=.43+.75*r;
     size=.93+1.54*pow(r,4.);
     col=mix(blue,jade,smoothstep(-.85,.85,cos(phi+.4)));
     col=mix(col,vio,.7*pow(v,2.)+.2);
     col=mix(col,rose,.7*smoothstep(.72,1.,v)*(.5-.5*cos(phi)));
     if(id==2.){strength=.47+.33*arc;size=.9+1.15*r;col=mix(rose,jade,.5+.48*cos(phi));}
     if(id==3.){col=mix(vio,rose,.5+.5*arc);strength=.23+.22*arc;}
     if(id==4.){strength=.10+r*.45;size=.7+pow(r,6.)*3.;}
     if(id==1.)p+=(r-.5)*.004;
   }else{
     float len=.24+.29*(.5+.5*sin(u*192.7))+.04*a;
     float f=phi+.23*sin(v*6.+t*.7+phi*.8)*v;
     float rr=radius*(.87-.46*v+.09*sin(v*9.+t*.45+phi))*(.83+.14*cos(phi*47.));
     if(id==6.){
       len=.47+.088*sin(phi*4.);
       rr=.067+.04*sin(phi*4.+v*10.+t)+.018*sin(v*19.+phi*5.+t);
       f=phi+.56*sin(v*13.+phi*4.+t);
     }
     if(id==7.){
       len=.41+.095*cos(phi*6.);
       rr=.108+.031*sin(v*14.+phi*3.+t)+.019*sin(phi*26.+v*24.+t);
       f=phi+.7*sin(v*9.+phi*3.+t);
     }
     p=vec3(rr*cos(f),.09-v*len+.017*sin(6.*phi+v*4.),rr*sin(f));
     p.x+=v*(.07*sin(8.*v+t*.77+phi)+.12*sin(v*5.7+t*.66)-.075*v);
     p.z+=v*.045*cos(9.*v+t+phi);
     p.y+=.02*sin(t+phi*2.+v*7.);
     col=mix(mix(rose,vio,.5+.5*sin(phi*5.)),jade,.5+.5*cos(phi+.5+v*5.));
     strength=(.32+.31*r)*(1.-.84*v*v);
     size=1.05+1.12*r;
     if(id==6.) {col=mix(rose,vio,.5+.5*cos(v*5.+phi));strength*=1.24;}
     if(id==7.) {strength*=.90;col=mix(blue,jade,.48+.4*sin(phi*7.));}
   }
   float rx=-.24+.12*sin(t*.46)+drag.y*.6,rz=-.34+.055*sin(t*.42)+drag.x*.23;
   p.yz=mat2(cos(rx),sin(rx),-sin(rx),cos(rx))*p.yz;
   p.xy=mat2(cos(rz),sin(rz),-sin(rz),cos(rz))*p.xy;
   p.x+=.023*sin(t*.4)+.02;
   p.y+=.003+.016*sin(t*.61);
 }else if(mode==1){
   float z=(v-.5),x=(u-.5)*frame.x*1.05;
   float y=(.105+.185*a)*sin(6.7*x+z*4.5+t*1.5)+.1*sin(10.*x-z*2.7+t*.87)+.06*cos(4.*x+t*.8);
   p=vec3(x,y*(1.-.52*abs(z))+.17*z+(r-.5)*.012,z*.3);
   col=mix(jade,vio,smoothstep(-.42,.42,x+.25*sin(2.*v+t)));
   col=mix(col,rose,pow(v,5.));
   strength=(.23+.6*pow(.5+.5*sin(301.*v),7.))*(.32+r)*(.7+.3*sin(36.*u+v*12.));
   size=.76+1.4*r;
 }else{
   float k=phi*3.+t*.47, m=phi*2.-t*.29,rr=.27+.104*cos(k)+a*.055;
   float z=v*tau;rr+=(.052+.021*cos(5.*z+2.*k+t))*cos(z);
   p=vec3(rr*cos(m),rr*sin(m)*.82,.14*sin(k)+.067*sin(z));
   p.y+=.047*sin(4.*m+z+t);p.x+=.017*sin(t+z);
   col=mix(jade,rose,smoothstep(-1.,1.,sin(m+z*.44)));col=mix(col,vio,.5+.45*cos(m+z));
   strength=.12+.54*pow(.5+.5*sin(52.*z+phi*24.),6.); size=.9+r*1.35;
 }
 if(id>0.){
   float angle=drag.x+.08*sin(.63*t);
   p.xz=mat2(cos(angle),sin(angle),-sin(angle),cos(angle))*p.xz;
   p.y+=.035*(h-.5);
   float lens=1./(1.-p.z*.56);
   p.xy*=lens*frame.w;
   strength*=.78+.62*p.z;
   strength*=.79+b*1.15;
   size*=1.+.17*b;
 }
 gl_Position=vec4(p.x*2./frame.x,p.y*2.,0.,1.);
 gl_PointSize=max(1.,size*frame.y);
 light=vec4(col,strength);
}`
const fragment=`
precision mediump float;
varying vec4 light;
void main(){
 vec2 uv=2.*gl_PointCoord-1.;
 float d=dot(uv,uv);
 float f=1.-smoothstep(.0,1.,d);
 gl_FragColor=vec4(light.rgb*light.a*f,light.a*f*.38);
}`
const prog=gl.createProgram()!
for(const [kind,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]] as [number,string][]){
const shader=gl.createShader(kind)!;gl.shaderSource(shader,src);gl.compileShader(shader)
if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader) ?? "shader")
gl.attachShader(prog,shader)}
gl.linkProgram(prog);gl.useProgram(prog)
let seed=1123
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
const pts: number[]=[]
for(const [id,n] of [[-1,1900],[-2,90],[1,84000],[2,16300],[3,17000],[4,4200],[5,22000],[6,14000],[7,12000]]){
for(let i=0;i<n;i++){
 let u=rand(),v=rand()
 if(id==1)v=Math.sqrt(v)
 if(id==5) u=Math.floor(u*85)/85
 if(id==6) u=Math.floor(u*46)/46+.002*rand()
 if(id==7) u=Math.floor(u*80)/80+.0015*rand()
 pts.push(u,v,rand(),id)
}}
const arr=new Float32Array(pts)
gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW)
const loc=gl.getAttribLocation(prog,'seed');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,4,gl.FLOAT,false,0,0)
const U=(name: string)=>gl.getUniformLocation(prog,name)
const flow=U('flow'),frame=U('frame'),drag=U('drag'),mode=U('mode'),pals=[U('pal0'),U('pal1'),U('pal2'),U('pal3')]
const setPalette=(p: number[][]|null)=>{(p??SCENE_PALETTE).forEach((c,i)=>gl.uniform3f(pals[i],c[0],c[1],c[2]))}
setPalette(null)
gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.clearColor(0,0,0,0)
const draw: Draw=(m: number,t: number,a: number,b: number,h: number,x: number,y: number)=>{
 const w=canvas.clientWidth,H=canvas.clientHeight,ratio=Math.min(2,Math.max(1,devicePixelRatio))
 if(!w||!H)return
 if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(H*ratio)){canvas.width=Math.round(w*ratio);canvas.height=Math.round(H*ratio);gl.viewport(0,0,canvas.width,canvas.height)}
 gl.clear(gl.COLOR_BUFFER_BIT)
 gl.uniform4f(flow,t,a,b,h);gl.uniform4f(frame,w/H,ratio*H/645,1,Math.min(1.02,w/H*1.05));gl.uniform2f(drag,x,y);gl.uniform1i(mode,m);gl.drawArrays(gl.POINTS,0,arr.length/4)
}
draw.setPalette=setPalette
return draw
}
export function tideFallback(canvas: HTMLCanvasElement): Draw {
 const ctx=canvas.getContext('2d')!
 let seed=94392
 const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
 const cloud=Array.from({length:47000},()=>[rand()*Math.PI*2,rand(),rand()])
 const {sin,cos,sqrt,PI}=Math
 return (mode: number,t: number,a: number,b: number,h: number,x: number,y: number)=>{
 const w=canvas.clientWidth,H=canvas.clientHeight
 if(!w||!H)return
 if(canvas.width!==w||canvas.height!==H){canvas.width=w;canvas.height=H}
 const s=Math.min(H,w*1.04),r=.287+a*.092+.009*sin(2*t)
 const img=ctx.createImageData(w,H),buf=img.data
 function point(X: number,Y: number,v: number,col: number){
   const u=Math.floor(X),j=Math.floor(Y)
   if(u<0||j<0||u>=w-1||j>=H-1)return
   const fx=X-u,fy=Y-j
   for(let z=0;z<4;z++){
     const l=((j+(z>>1))*w+u+(z&1))*4
     const f=(z&1?fx:1-fx)*(z&2?fy:1-fy)*v
     buf[l]+=f*(.21+.76*col);buf[l+1]+=f*(.98-.61*col);buf[l+2]+=f;buf[l+3]+=f*.48
   }
 }
 const tilt=.32-.06*sin(t*.4)-x*.18,cs=cos(tilt),sn=sin(tilt)
 for(let i=0;i<cloud.length;i++){
   let [p,v,n]=cloud[i],X: number,Y: number,Z: number,f=.48,c=.5-.5*cos(p+.25)
   if(i<1100){point(p*w/(2*PI),v*H+18*cos(t+p),n*125,n);continue}
   if(mode===0){
     if(i<28900){
       v=i<23100?sqrt(v):1+.012*cos(v*PI*2)
       const g=1.8*v+.054*sin(8*p+t)*v*v
       const rr=r*sin(g)*(1+.034*cos(p*16+t*.31))
       X=rr*cos(p);Y=-.1-.218*cos(g)+.016*sin(p*8+t)*v*v;Z=rr*sin(p)
       f=(.21+.85*n)*(.6+.42*cos(p*16+t*.31)**2)
       c=.13+c*.72*v
     }else{
       p=Math.floor(p*14)/14
       const len=.36+.14*sin(16*p)+.04*a,rr=r*(.44+.36*sin(57*p))*(1-.63*v)
       X=rr*cos(p)+v*(.068*sin(v*8+t+p)+.12*sin(v*5.7+t*.66)-.075*v)
       Y=-.067+v*len;Z=rr*sin(p)
       f=(.65+n*.7)*(1-.9*v*v);c=.5+.5*cos(p+v*5)
     }
     Y+=Z*(.25-.35*y)
     const rot=X*cos(x)-Z*sin(x)
     X=rot*cs-Y*sn;Y=rot*sn+Y*cs
   }else if(mode==1){
     X=(p/6.283-.5)*w/s
     Y=(.12+.14*a)*sin(7*X+v*4.5+t*1.5)+.1*sin(10*X-v*3+t*.87)+.13*(v-.5)+x*.05
     c=v;f=.4+n*.4
   }else{
     const rad=r+.104*cos(p*3+t*.47)+.067*cos(v*6.28)
     X=rad*cos(2*p-t*.3+x);Y=.82*rad*sin(2*p-t*.3+x)+.047*sin(p*8+v*6+t)
     f=.2+n*.55
   }
   point(w*.5+s*X,H*.5+s*(Y-.035*(h-.5)),f*(.8+1.35*b)*Math.min(390,.55*s),c)
 }
 ctx.putImageData(img,0,0)
 }
}
