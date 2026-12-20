"""Small 3-D drawings, in the light of the brain: a person in an MRI scanner, a person who walks with an EEG cap,
the bust of a subject, and a translucent skull that fits around the brain (``skull_on``).

All are drawn by one shader (distance fields), at the same scale, so that their sizes can be compared.
They are illustrations.

    m = Solid(scene, "scanner", height=3.6, center=P(-3.4, .6))
    self.play(FadeIn(m)); self.play(m.slide.animate.set_value(1)); self.play(m.glow.animate.set_value(1))
"""
from __future__ import annotations

import moderngl
import numpy as np
from manim import *  # noqa: F403

from style.theme import C

VS = "#version 330\nin vec2 p; out vec2 uv; void main(){ uv=p; gl_Position=vec4(p,0.,1.); }"
FS = """#version 330
in vec2 uv; out vec4 f;
uniform int mode; uniform float yaw, pitch, slide, glow, t, span, persp; uniform vec3 eeg, look, skin, shirt;

float smin(float a,float b,float k){ float h=clamp(.5+.5*(b-a)/k,0.,1.); return mix(b,a,h)-k*h*(1.-h); }
float cap(vec3 p,vec3 a,vec3 b,float ra,float rb){ vec3 pa=p-a,ba=b-a; float h=clamp(dot(pa,ba)/dot(ba,ba),0.,1.); return length(pa-ba*h)-mix(ra,rb,h); }
float ell(vec3 p,vec3 r){ float k0=length(p/r),k1=length(p/(r*r)); return k0*(k0-1.)/k1; }
float rbox(vec3 p,vec3 b,float r){ vec3 q=abs(p)-b+r; return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-r; }
float cylx(vec3 p,float R,float h,float r){ vec2 d=vec2(length(p.yz)-R,abs(p.x)-h)+r; return min(max(d.x,d.y),0.)+length(max(d,0.))-r; }

// electrodes on the cap, in the frame of the head
const int NE=19;
vec3 el(int i){
  if(i==0) return vec3(0,1,0);
  float a=i<7?float(i-1)*1.0472:float(i-7)*.5236, e=i<7?.95:.36;
  return vec3(cos(e)*sin(a),sin(e),cos(e)*cos(a));
}
// a person: x to the side, y up, z to the front, 1.75 m. w = 0: straight, 1: walking
vec2 person(vec3 p,float w){
  float ph=t*5.2; p.y-=w*.018*abs(cos(ph));
  vec3 hc=vec3(0,1.61,.015), q=p-hc;
  float head=ell(q,vec3(.092,.125,.108));
  head=smin(head,ell(q-vec3(0,-.05,.035),vec3(.068,.075,.075)),.03);
  head=smin(head,ell(q-vec3(0,-.030,.112),vec3(.013,.026,.017)),.022);                             // nose
  head=smin(head,ell(vec3(abs(q.x),q.y,q.z)-vec3(.094,-.030,.0),vec3(.010,.030,.020)),.012);       // ears
  float body=cap(p,vec3(-.125,1.335,0),vec3(.125,1.335,0),.095,.095);
  body=smin(body,ell(p-vec3(0,1.15,0),vec3(.132,.25,.092)),.08);
  body=smin(body,cap(p,vec3(-.07,.95,0),vec3(.07,.95,0),.096,.096),.07);
  body=smin(body,cap(p,vec3(0,1.40,0),vec3(0,1.53,0),.052,.048),.04);
  float hand=9.;
  for(int k=0;k<2;k++){
    float s=k==0?-1.:1., a=w*s*.50*sin(ph), kn=w*(.12+.75*max(0.,s*cos(ph)));
    vec3 hip=vec3(s*.085,.90,0), knee=hip+.43*vec3(0,-cos(a),sin(a)), an=knee+.42*vec3(0,-cos(a-kn),sin(a-kn));
    body=smin(body,cap(p,hip,knee,.083,.058),.05);
    body=min(body,cap(p,knee,an,.058,.040));
    body=smin(body,cap(p,an+vec3(0,-.03,0),an+vec3(0,-.035,.13),.04,.032),.03);
    float b=-w*s*.45*sin(ph), eb=w*.5+.08;
    vec3 sh=vec3(s*.215,1.335,0), e=sh+.28*vec3(s*.10,-cos(b),sin(b)), h=e+.27*vec3(s*.02,-cos(b+eb),sin(b+eb));
    body=smin(body,cap(p,sh,e,.050,.040),.05);
    body=min(body,cap(p,e,h,.040,.030));
    hand=min(hand,ell(p-h-vec3(0,-.035,.01),vec3(.026,.055,.04)));
  }
  vec2 r=vec2(head,2.); if(hand<r.x) r=vec2(hand,2.); if(body<r.x) r=vec2(body,p.y>1.44?2.:(p.y>.98?3.:6.));
  if(w>.5){
    float c=max(ell(q,vec3(.101,.134,.117)),-(q.y-.004-.25*q.z)); if(c<r.x) r=vec2(c,4.);
    for(int i=0;i<NE;i++){ vec3 d=el(i); float o=length(q-d*vec3(.103,.136,.119))-.0155; if(o<r.x) r=vec2(o,5.); }
    float ey=length(vec3(abs(q.x),q.y,q.z)-vec3(.034,-.018,.092))-.0125; if(ey<r.x) r=vec2(ey,8.);
    float pack=rbox(p-vec3(0,1.20,-.135),vec3(.10,.14,.045),.025); if(pack<r.x) r=vec2(pack,6.);   // the amplifier
  }
  return r;
}
// the skull, in the frame of the brain (x to the left, y up, z to the front; unit = 88 mm, as in style/brain.py)
vec2 skull(vec3 p){
  vec3 a=vec3(abs(p.x),p.yz);
  float c=ell(p-vec3(0,.03,-.02),vec3(.87,.85,1.09));                                                // cranium
  float m=smin(c,ell(p-vec3(0,-.50,.58),vec3(.54,.50,.50)),.16);                                      // face
  m=smin(m,cap(a,vec3(.48,-.46,.72),vec3(.78,-.42,.10),.085,.06),.08);                                // cheek bone
  m=smin(m,cap(a,vec3(.10,-.14,1.00),vec3(.50,-.12,.86),.085,.07),.10);                               // brow
  m=smin(m,ell(p-vec3(0,-.86,.80),vec3(.30,.20,.25)),.10);                                            // upper teeth
  float jaw=cap(a,vec3(.0,-1.27,.90),vec3(.52,-1.04,.36),.15,.12);
  jaw=smin(jaw,max(cap(a,vec3(.52,-1.02,.40),vec3(.64,-.45,.22),.17,.15),abs(a.x-.58+.22*(p.y+.5)*-.5)-.06),.08);
  jaw=smin(jaw,ell(p-vec3(0,-1.09,.82),vec3(.31,.14,.24)),.08);                                       // lower teeth
  m=min(m,jaw);
  m=max(m,-ell(a-vec3(.29,-.36,1.02),vec3(.185,.165,.30)));                                           // orbits
  float no=max(ell(a-vec3(.055,-.62,1.06),vec3(.085,.15,.24)),a.x-.14+.0*a.y); m=max(m,-no);          // nose
  if(abs(p.y+1.0)<.17&&p.z>.74) m+=.014*smoothstep(.35,.0,abs(sin(atan(p.x,p.z-.45)*9.)))*smoothstep(.17,.10,abs(p.y+1.0));
  return vec2(m,7.);
}
vec2 map(vec3 p){
  if(mode==2) return skull(p);
  if(mode==1) return person(p,1.);
  float H=1.08;
  vec3 q=p-vec3(0,H,0);
  float shell=cylx(q,1.06,.80,.16);
  shell=smin(shell,rbox(p-vec3(0,.28,0),vec3(.70,.28,.80),.08),.12);
  float R=.40+.16*smoothstep(.50,.84,abs(p.x));                    // flared tunnel
  shell=max(shell,-(length(q.yz)-R));
  vec2 r=vec2(shell*.8,length(q.yz)<R+.015?1.:0.);
  float dx=mix(-1.75,-.42,slide);                                  // the table goes in
  float bed=rbox(p-vec3(dx,.80,0),vec3(1.12,.045,.25),.04); if(bed<r.x) r=vec2(bed,6.);
  float foot=rbox(p-vec3(-1.95,.36,0),vec3(.55,.36,.19),.06); if(foot<r.x) r=vec2(foot,6.);
  float pil=rbox(p-vec3(dx+.93,.875,0),vec3(.17,.035,.17),.03); if(pil<r.x) r=vec2(pil,2.);
  vec3 b=vec3(p.z,p.x-dx+.72,p.y-.955); vec2 m=person(b,0.); if(m.x<r.x) r=m;
  return r;
}
vec3 col(float m){
  if(m<.5) return vec3(.70,.74,.80); if(m<1.5) return vec3(.30,.34,.40); if(m<2.5) return skin;
  if(m<3.5) return shirt; if(m<4.5) return vec3(.17,.21,.28); if(m<5.5) return eeg; if(m>7.5) return vec3(.06,.07,.09); return vec3(.36,.40,.47);
}
vec4 shade(vec2 s){
  vec3 d=-vec3(sin(yaw)*cos(pitch),sin(pitch),cos(yaw)*cos(pitch));
  vec3 rr=normalize(cross(d,vec3(0,1,0))),u=cross(rr,d);
  vec3 ro=look-d*8.+span*(s.x*rr+s.y*u); if(mode!=2) d=normalize(d+persp*(s.x*rr+s.y*u));   // the skull has the parallel view of the brain
  float T=4.; vec2 h; bool hit=false;
  for(int i=0;i<150;i++){ h=map(ro+d*T); if(h.x<.0007){hit=true;break;} T+=h.x*.85; if(T>13.) break; }
  if(!hit) return vec4(0);
  vec3 p=ro+d*T; vec2 e=vec2(.0012,0);
  vec3 N=normalize(vec3(map(p+e.xyy).x-map(p-e.xyy).x,map(p+e.yxy).x-map(p-e.yxy).x,map(p+e.yyx).x-map(p-e.yyx).x));
  vec3 L=normalize(-.45*rr+.65*u-.75*d), L2=normalize(.8*rr-.1*u-.35*d);
  float ao=0.; for(int i=1;i<6;i++){ float g=.035*float(i*i)*.5; ao+=(g-map(p+N*g).x)/g; } ao=clamp(1.-ao*.16,.15,1.);
  float sh=1.,k=.03; for(int i=0;i<28;i++){ float g=map(p+N*.004+L*k).x; sh=min(sh,9.*g/k); k+=clamp(g,.02,.16); if(sh<.01||k>3.) break; } sh=clamp(sh,0.,1.);
  float df=max(dot(N,L),0.),d2=max(dot(N,L2),0.),sp=pow(max(dot(reflect(d,N),L),0.),26.),rim=pow(1.-max(dot(N,-d),0.),3.);
  vec3 c=col(h.y); vec3 o=c*(.24*ao+.78*df*mix(.35,1.,sh)+.16*d2*ao)+.16*sp*sh+vec3(.30,.36,.46)*rim*.42*ao;
  if(h.y>4.5&&h.y<5.5) o=mix(o,eeg*1.15,.55);
  if(mode==0){                                                     // the scan: rings of light that run in the tunnel
    vec3 q=p-vec3(0,1.08,0); float in_=h.y>.5&&h.y<1.5?1.:.55*step(length(q.yz),.40)*step(abs(p.x),.80);
    float w=pow(.5+.5*cos(6.2832*(p.x*1.6-t*.9)),6.);
    o+=glow*in_*vec3(.80,.90,1.)*(.16+.75*w);
  }
  if(mode==2){                                                     // bone seen through: the brain stays visible
    float face=smoothstep(.10,-.45,p.y+.35*(1.-p.z)), edge=pow(1.-max(dot(N,-d),0.),1.7);
    o=vec3(.80,.82,.84)*(.30*ao+.75*df+.2*d2)+.25*sp;
    return vec4(clamp(o,0.,1.),clamp(mix(.13+.75*edge+.35*sp,.50+.45*edge,face),0.,1.));
  }
  return vec4(clamp(o,0.,1.),1.);
}
void main(){ vec4 a=vec4(0); float px=1./%SIZE%;
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){ vec4 c=shade(uv+px*(vec2(i,j)-1.)*.667); a+=vec4(c.rgb*c.a,c.a);} 
  a/=9.; f=vec4(a.a>0.?a.rgb/a.a:vec3(0),a.a); }"""

_R: dict = {}
VIEW = {"scanner": dict(mode=0, look=(-.75, 1.0, 0.), pitch=.30), "walker": dict(mode=1, look=(0., .90, 0.), pitch=.10),
        "bust": dict(mode=1, persp=.014, look=(0., 1.525, 0.), pitch=.12), "skull": dict(mode=2, look=(0., -.30, 0.), pitch=np.radians(14))}
SKIN, SHIRT = (.88, .70, .58), (.36, .47, .62)
SKINS = [(.93, .78, .68), (.55, .38, .28), (.88, .70, .58), (.67, .47, .35), (.78, .58, .45)]
SHIRTS = [(.36, .47, .62), (.60, .64, .70), (.45, .42, .58), (.28, .42, .50)]


def _renderer(px: int):
    """One program per size. Reuses the GPU context of the brain if there is one (two contexts do not mix)."""
    if px not in _R:
        from common import _GL
        ctx = next(iter(_GL.values())).ctx if _GL else (next(iter(_R.values()))[0] if _R else moderngl.create_standalone_context())
        prog = ctx.program(vertex_shader=VS, fragment_shader=FS.replace("%SIZE%", f"{px / 2:.1f}"))
        vb = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        _R[px] = ctx, prog, ctx.vertex_array(prog, [(vb, "2f", "p")]), ctx.framebuffer([ctx.renderbuffer((px, px), 4)])
    return _R[px]


def render(kind: str, px: int, yaw: float, t: float, slide=0., glow=0., span=2.0, skin=SKIN, shirt=SHIRT) -> np.ndarray:
    ctx, prog, va, fb = _renderer(px)
    v = VIEW[kind]
    for k, x in dict(mode=v["mode"], yaw=np.radians(yaw), pitch=v["pitch"], slide=slide, glow=glow, t=t, span=span, persp=v.get("persp", .055),
                     eeg=tuple(ManimColor(C.eeg).to_rgb()), look=v["look"], skin=skin, shirt=shirt).items():
        if k in prog:
            prog[k].value = x
    ctx.disable(moderngl.DEPTH_TEST)
    fb.use(); ctx.clear(0, 0, 0, 0); va.render(moderngl.TRIANGLE_STRIP)
    im = np.frombuffer(fb.read(components=4), "u1").reshape(px, px, 4)[::-1].copy()
    ctx.enable(moderngl.DEPTH_TEST)
    return im


class Solid(ImageMobject):
    """One of the two drawings, animated by the scene clock. ``span`` = half height of the view, in metres."""

    def __init__(self, scene, kind: str, height: float, center, yaw: float, spin: float = 2.0, span: float = 2.0):
        self.kind, self.px = kind, int(round(height * config.pixel_height / config.frame_height))
        super().__init__(np.zeros((self.px, self.px, 4), "u1"))
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        self.set_height(height).move_to(center)
        self.yaw, self.spin, self.span, self.t0, self.op = yaw, spin, span, scene.renderer.time, 1.0
        self.slide, self.glow = ValueTracker(0), ValueTracker(0)
        scene.add_updater(lambda dt, s=self: s.draw(scene.renderer.time))
        self.add_updater(lambda m, dt: None)
        self.draw(self.t0)

    def draw(self, t):
        if self.op <= 1e-3:
            self.pixel_array[..., 3] = 0
            return
        im = render(self.kind, self.px, self.yaw + self.spin * (t - self.t0), t - self.t0, self.slide.get_value(),
                    self.glow.get_value(), self.span)
        im[..., 3] = (im[..., 3] * self.op).astype("u1")
        self.pixel_array = im

    # same rule as Brain3D: fades act on ``op``, never on the pixels
    def set_opacity(self, alpha, family=True):
        self.op = float(alpha)
        return self

    def fade(self, darkness=.5, family=True):
        return self.set_opacity(1 - darkness)

    def interpolate_color(self, m1, m2, alpha):
        self.op = m1.op + (m2.op - m1.op) * alpha
        return self


def person(height: float, center, yaw: float = 35, t: float = 0.) -> ImageMobject:
    """A still picture of the person with the cap, at step ``t`` of the walk."""
    m = ImageMobject(render("walker", int(2 * height * config.pixel_height / config.frame_height), yaw, t, span=1.02))
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    return m.scale_to_fit_height(height).move_to(center)


def bust(height: float, center, k: int = 0) -> ImageMobject:
    """Subject number k, head and shoulders, with the cap."""
    m = ImageMobject(render("bust", int(2 * height * config.pixel_height / config.frame_height), 28 if k % 2 else -28, 0.,
                            span=.19, skin=SKINS[k % 5], shirt=SHIRTS[k * 3 % 4]))
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    return m.scale_to_fit_height(height).move_to(center)


def skull_on(scene, brain) -> Solid:
    """The skull around a Brain3D: same scale, same angle, same rotation."""
    u = brain.height / 2 * brain.ZOOM                       # 88 mm on screen
    m = Solid(scene, "skull", 2 * 1.28 * u, brain.get_center() + .30 * np.cos(np.radians(14)) * u * DOWN,
              yaw=180 + brain.yaw0, spin=brain.SPEED, span=1.28)
    m.t0 = brain.t0
    return m
