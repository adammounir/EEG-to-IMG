"""Cortex (fsaverage5, FreeSurfer, shipped with nilearn) lit on the GPU, with a schematic activity."""
from pathlib import Path

import moderngl
import numpy as np

VS = """#version 330
uniform mat3 rot; uniform float zoom; in vec3 pos; in vec3 nor; in vec4 sa; out vec3 n; out vec4 s; out vec3 w;
void main(){ w=rot*pos; n=rot*nor; s=sa; gl_Position=vec4(w.xy*zoom,-w.z*.3,1.); }"""
FS = """#version 330
uniform vec3 col[3]; in vec3 n; in vec4 s; in vec3 w; out vec4 f;
void main(){
  vec3 N=normalize(n); if(N.z<0.) N=-N;
  vec3 L=normalize(vec3(-.45,.65,.75)), L2=normalize(vec3(.8,-.1,.35));
  float d=max(dot(N,L),0.), d2=max(dot(N,L2),0.), sp=pow(max(dot(reflect(-L,N),vec3(0,0,1)),0.),18.), rim=pow(1.-N.z,3.);
  float ao=mix(1.,.42,smoothstep(-.25,.9,s.x));            // sulci are darker
  vec3 c=vec3(.40,.42,.47)*ao; vec3 k=clamp(s.yzw,0.,1.); float sum=k.x+k.y+k.z+1e-4, a=max(k.x,max(k.y,k.z));
  vec3 m=k*k/(dot(k,k)+1e-6); vec3 act=col[0]*m.x+col[1]*m.y+col[2]*m.z;   // the strongest lobe wins
  act=mix(act*.75,mix(act,vec3(1.),.25),smoothstep(.5,1.,a));
  c=mix(c,act*(.6+.4*ao),smoothstep(.10,.45,a));
  c=c*(.30+.62*d+.16*d2)+vec3(.16)*sp*(.4+.6*ao)+vec3(.30,.36,.46)*rim*.5+act*smoothstep(.3,1.,a)*.22;
  f=vec4(c,1.); }"""

# centre (x, y, z) in mm for one hemisphere, width in mm
AREAS = {"occipital": [((9, -99, 2), 15), ((26, -93, 12), 14), ((42, -82, 0), 12)],
         "temporal": [((42, -56, -20), 13), ((62, -48, -2), 14)], "parietal": [((27, -66, 52), 17), ((42, -58, 44), 13)]}


class Brain:
    def __init__(self, size, colours):
        d = np.load(Path(__file__).resolve().parents[1] / "assets/fsaverage5.npz")
        v, f, s = d["v"].astype(float), d["f"], d["s"].astype(float)
        v, f, s = self.refine(v, f, s)
        self.mm = v
        g = lambda c, w: np.exp(-.5 * (((np.abs(v[:, 0]) - c[0]) ** 2 + (v[:, 1] - c[1]) ** 2 + (v[:, 2] - c[2]) ** 2) / w ** 2))
        self.blobs = {k: np.max([g(*b) for b in bs], 0) for k, bs in AREAS.items()}
        n = np.zeros_like(v); t = v[f]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        for i in range(3): np.add.at(n, f[:, i], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        c = (v.max(0) + v.min(0)) / 2
        self.p, self.n, self.s, self.size = (v - c) / 88., n, s, size
        self.ctx = g = moderngl.create_standalone_context(); g.enable(moderngl.DEPTH_TEST)
        self.prog = g.program(vertex_shader=VS, fragment_shader=FS)
        self.prog["col"].value = [tuple(colours[k]) for k in AREAS]
        self.vb = g.buffer(np.concatenate([self.p, n], 1).astype("f4").tobytes()); self.sb = g.buffer(reserve=len(v) * 16)
        self.va = g.vertex_array(self.prog, [(self.vb, "3f 3f", "pos", "nor"), (self.sb, "4f", "sa")], g.buffer(f.astype("i4").tobytes()))
        m = min(8, g.max_samples); z = (size, size)
        self.ms = g.framebuffer([g.renderbuffer(z, 4, samples=m)], g.depth_renderbuffer(z, samples=m)); self.out = g.framebuffer([g.renderbuffer(z, 4)])

    @staticmethod
    def refine(v, f, s):
        """Split every triangle in four, then smooth slightly."""
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel()
        m = len(v) + inv.reshape(3, -1)
        v2, s2 = np.vstack([v, v[u].mean(1)]), np.r_[s, s[u].mean(1)]
        a, b, c = f.T; x, y, z = m
        f2 = np.vstack([np.stack(t, 1) for t in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))])
        for w in (.55, -.35):
            acc, cnt = np.zeros_like(v2), np.zeros(len(v2))
            for i, j in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
                np.add.at(acc, f2[:, i], v2[f2[:, j]]); np.add.at(cnt, f2[:, i], 1)
            v2 = v2 + w * (acc / cnt[:, None] - v2)
        return v2, f2, s2

    def render(self, levels, yaw=-35., pitch=12., zoom=1.):
        """levels: area -> 0..1. yaw 0 looks at the back of the head, negative turns to the left side."""
        self.sb.write(np.stack([self.s, *[levels.get(k, 0) * b for k, b in self.blobs.items()]], 1).astype("f4").tobytes())
        y, p = np.radians(yaw), np.radians(pitch)
        eye = np.array([np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)])
        r = np.cross([0, 0, 1], eye); r /= np.linalg.norm(r); u = np.cross(eye, r)
        self.prog["rot"].write(np.array([r, u, eye]).T.astype("f4").tobytes()); self.prog["zoom"].value = zoom
        self.ms.use(); self.ctx.clear(0, 0, 0, 0, depth=1.); self.va.render()
        self.ctx.copy_framebuffer(self.out, self.ms)
        im = np.frombuffer(self.out.read(components=4), "u1").reshape(self.size, self.size, 4)[::-1].astype(float)
        al = im[..., 3:] / 255; im[..., :3] = np.where(al > 0, im[..., :3] / np.maximum(al, 1e-3), 0)
        return np.clip(im, 0, 255).astype("u1")
