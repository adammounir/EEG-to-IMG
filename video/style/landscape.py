"""Loss landscapes of a toy encoder with two weights, drawn on the GPU.

Illustration, not a measurement: the encoder is a toy (below), only the two losses are the ones of
losses.py. The real ShallowCNN gives smooth bowls (checked on the synthetic data of data.py).
"""
import moderngl
import numpy as np

# ---------------------------------------------------------------- the losses (see losses.py)
X0, X1, Y0, Y1, TAU = -2., 2., -2., 2., .07
NX = NY = 5                                   # few cells, as large as possible

unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
YV = unit(np.array([[0, 0, 1.], [.93, .30, -.18], [-.45, .86, -.22]]))  # right image, two wrong images
# settings of the two weights for which z points at each image
Y = np.array([[-1.2, -1.0], [.4, -.4], [1.2, -1.2]])
START = np.array([1.45, 1.75])


def encoder(x, y):
    """Toy encoder: two weights (x, y) -> unit vector z. Slow drift away from the right image,
    plus two narrow places where z suddenly turns to a wrong image."""
    dx, dy = x - Y[0, 0], y - Y[0, 1]
    u = .31 * dx + .10 * (np.sin(1.9 * y + .6) + 1) + .05 * np.sin(3.1 * x - 1.2 * y)
    v = .33 * dy + .12 * np.sin(1.7 * x - .4) + .05 * np.sin(2.7 * y + 1.6 * x)
    r = np.hypot(u, v) + 1e-9
    z = np.stack([u / r * np.sin(r), v / r * np.sin(r), np.cos(r)], -1)
    for k, (c, w) in ((1, (4.2, .15)), (2, (4.2, .15))):
        d = np.hypot(x - Y[k, 0], y - Y[k, 1])
        z = z + (c * np.exp(-d / w))[..., None] * YV[k]
    return unit(z)


def mse(x, y):
    return 2 - 2 * encoder(x, y) @ YV[0]


def clip(x, y):
    l = encoder(x, y) @ YV.T / TAU
    m = l.max(-1, keepdims=True)
    return m[..., 0] + np.log(np.exp(l - m).sum(-1)) - l[..., 0]


LOSS = {"mse": mse, "clip": clip}


_g = np.stack(np.meshgrid(np.linspace(-1.5, -.8, 141), np.linspace(-1.3, -.5, 161)), -1).reshape(-1, 2)
BEST = _g[mse(_g[:, 0], _g[:, 1]).argmin()]   # weights for which z is the right image


def descent(name, steps=180, lr=.10, seed=4):
    """Adam on the two weights, with noisy gradients as with small batches."""
    f, rng = LOSS[name], np.random.default_rng(seed)
    w, m, v, out, h = START.copy(), np.zeros(2), np.zeros(2), [START.copy()], 1e-3
    for k in range(1, steps + 1):
        g = np.array([f(w[0] + h, w[1]) - f(w[0] - h, w[1]), f(w[0], w[1] + h) - f(w[0], w[1] - h)]) / (2 * h)
        g = g + (np.linalg.norm(g) * .9 + 1e-4) * rng.normal(size=2)
        m, v = .8 * m + .2 * g, .97 * v + .03 * g * g
        w = w - lr * (1 - .7 * k / steps) * (m / (1 - .8 ** k)) / (np.sqrt(v / (1 - .97 ** k)) + 1e-8)
        w = np.clip(w, [X0 + .05, Y0 + .05], [X1 - .05, Y1 - .05]); out.append(w.copy())
    return np.array(out)


# ---------------------------------------------------------------- GPU
VS = """#version 330
uniform mat4 mvp; uniform vec4 place;
in vec3 pos; in vec3 nor; in vec2 uv;
out vec3 n; out vec2 q; out vec3 w;
void main(){ n=nor; q=uv; w=pos; vec4 p=mvp*vec4(pos,1.); p.xy=p.xy*place.z+place.xy*p.w; gl_Position=p; }"""
FS = """#version 330
uniform vec3 stops[6]; uniform vec4 solid; uniform int mode; uniform float fade; uniform vec3 eye; uniform float hmax;
uniform sampler2D tex;
in vec3 n; in vec2 q; in vec3 w; out vec4 f;
vec3 ramp(float t){ t=clamp(t,0.,1.)*5.; int i=int(min(floor(t),4.)); return mix(stops[i],stops[i+1],t-float(i)); }
float line(float x, float px){ float d=abs(fract(x-.5)-.5)/max(fwidth(x),1e-6); return 1.-smoothstep(px-.6,px+.6,d); }
void main(){
  if(mode==0){
    vec3 N=normalize(n), V=normalize(eye-w), L=normalize(vec3(-.5,-.3,.9)); bool under=dot(N,V)<0.; if(under) N=-N;
    float dif=max(dot(N,L),0.), sp=pow(max(dot(N,normalize(L+V)),0.),30.), rim=pow(1.-abs(dot(N,V)),2.5);
    vec3 c=ramp(w.z/hmax); c=c*(.55+.5*dif)+vec3(.07)*sp+c*rim*.35;
    float a=under?mix(.30,.62,rim):mix(.86,.96,rim);  // the outside of the bowl is glass
    float g=max(line(q.x*5.,.85),line(q.y*5.,.85));
    vec2 e=min(q,1.-q)/max(fwidth(q),vec2(1e-6)); float b=1.-smoothstep(1.6,2.8,min(e.x,e.y));
    float k=max(g*.85,b);
    f=vec4(mix(c,vec3(.97,.98,1.),k),mix(a,1.,k)*fade);
  } else if(mode==1) f=vec4(solid.rgb,solid.a*fade);
  else if(mode==2){
    vec2 d=abs(q-.5)-vec2(.5-.09); float r=length(max(d,0.))-.09; float aa=fwidth(r);
    float al=1.-smoothstep(-aa,0.,r); if(al<.02) discard;
    float b=smoothstep(-.045-aa,-.045,r);
    f=vec4(mix(texture(tex,vec2(q.x,1.-q.y)).rgb,solid.rgb,b),al*fade);
  } else { float r=length(q-.5)*2.; float core=1.-smoothstep(.16,.24,r), halo=pow(max(0.,1.-r),2.2)*.75;
    f=vec4(mix(solid.rgb,vec3(1.),core*.75),max(core,halo)*fade*solid.a); }
}"""


def look(theta, phi, dist, target, fov, aspect):
    """Camera matrix. theta turns around the vertical axis, phi is the height above the floor."""
    d = np.array([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)])
    eye = target + dist * d
    r = np.cross(-d, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, -d)
    view = np.eye(4); view[:3, :3] = [r, u, d]; view[:3, 3] = -view[:3, :3] @ eye
    f, n, z = 1 / np.tan(fov / 2), .1, 60.
    proj = np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (z + n) / (n - z), 2 * z * n / (n - z)], [0, 0, -1, 0]])
    return proj @ view, eye, r, u


class Plot:
    """One landscape: a height field on the floor, its floor, its loss axis, image cards and a path."""

    def __init__(self, place=(0, 0, 1.)):
        self.place = place
        self.h = None; self.hmax = 1.; self.fade = 1.; self.surf = 1.
        self.cards = []      # (x, y, height of the card centre, size, texture, border rgb)
        self.points = []     # (x, y, size, rgb)
        self.trail = None    # (n, 2) floor positions
        self.trail_rgb = (1, 1, 1)
        self.ticks = []      # heights of the ticks of the loss axis
        self.axis = 0.       # 0 hidden, 1 full height


class Renderer:
    N = 221
    STOPS = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in
                      ("#1D1A73", "#2A35AE", "#2C62C4", "#2F9E8F", "#7DC242", "#FBE74A")])

    def __init__(self, w, h, bg, textures):
        self.size, self.bg = (w, h), bg
        self.ctx = c = moderngl.create_standalone_context()
        c.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        c.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.prog = c.program(vertex_shader=VS, fragment_shader=FS)
        s = min(8, c.max_samples)
        self.ms = c.framebuffer([c.renderbuffer((w, h), 4, samples=s)], c.depth_renderbuffer((w, h), samples=s))
        self.out = c.framebuffer([c.renderbuffer((w, h), 4)])
        self.tex = {}
        for k, a in textures.items():
            t = c.texture((a.shape[1], a.shape[0]), 3, np.ascontiguousarray(a[..., :3]).tobytes(), alignment=1)
            t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); self.tex[k] = t
        n = self.N
        self.gx, self.gy = np.linspace(X0, X1, n), np.linspace(Y0, Y1, n); self.x, self.y = np.meshgrid(self.gx, self.gy)
        self.uv = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)), -1)
        i = np.arange(n * n).reshape(n, n)
        a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
        self.quads = np.stack([a, b, e, a, e, d], -1).astype("i4")

    def at(self, h, p):
        """Bilinear height at floor positions p (n, 2)."""
        q = np.clip((np.asarray(p) - [X0, Y0]) / [X1 - X0, Y1 - Y0] * (self.N - 1), 0, self.N - 1.001)
        j, i = q[..., 0].astype(int), q[..., 1].astype(int); a, b = q[..., 0] - j, q[..., 1] - i
        return (h[i, j] * (1 - a) + h[i, j + 1] * a) * (1 - b) + (h[i + 1, j] * (1 - a) + h[i + 1, j + 1] * a) * b

    def draw(self, pos, idx, nor=None, uv=None):
        pos = pos.reshape(-1, 3)
        nor = np.zeros_like(pos) if nor is None else nor.reshape(-1, 3)
        uv = np.zeros((len(pos), 2)) if uv is None else uv.reshape(-1, 2)
        vb = self.ctx.buffer(np.concatenate([pos, nor, uv], -1).astype("f4").tobytes())
        ib = self.ctx.buffer(np.asarray(idx, "i4").tobytes())
        va = self.ctx.vertex_array(self.prog, [(vb, "3f 3f 2f", "pos", "nor", "uv")], ib)
        va.render(); va.release(); vb.release(); ib.release()

    def ribbon(self, pts, width):
        """Polyline of constant width that always faces the camera."""
        pts = np.asarray(pts, float)
        t = np.gradient(pts, axis=0); v = self.eye - pts
        s = np.cross(t, v); s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
        w = width * np.linalg.norm(v, axis=1, keepdims=True) / 9
        p = np.stack([pts - s * w, pts + s * w], 1); k = np.arange(len(pts) - 1)[:, None] * 2
        self.draw(p, (k + np.array([[0, 1, 3, 0, 3, 2]])).ravel())

    def board(self, c, size):
        """Square facing the camera, centred on c."""
        q = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        self.draw(c + ((q[:, :1] - .5) * self.right + (q[:, 1:] - .5) * self.up) * size, [0, 1, 2, 0, 2, 3], uv=q)

    def render(self, plots, theta, phi, dist, target):
        w, h = self.size; p = self.prog
        self.mvp, self.eye, self.right, self.up = look(theta, phi, dist, np.array(target, float), np.radians(30), w / h)
        self.ms.use(); self.ctx.clear(*self.bg, 1., depth=1.)
        p["mvp"].write(self.mvp.T.astype("f4").tobytes()); p["eye"].value = tuple(self.eye)
        p["stops"].write(self.STOPS.astype("f4").tobytes())
        for q in plots:
            if q.fade <= 0: continue
            p["place"].value = (*q.place, 0.); p["hmax"].value = q.hmax; p["fade"].value = q.fade
            top = lambda xy: float(self.at(q.h, np.array(xy, float)))
            # floor and loss axis
            p["mode"].value = 1
            for k in range(NX + 1):
                v = X0 + (X1 - X0) * k / NX
                p["solid"].value = (.75, .8, .88, .6 if k in (0, NX) else .2); self.ribbon([[v, Y0, 0], [v, Y1, 0]], .008)
            for k in range(NY + 1):
                v = Y0 + (Y1 - Y0) * k / NY
                p["solid"].value = (.75, .8, .88, .6 if k in (0, NY) else .2); self.ribbon([[X0, v, 0], [X1, v, 0]], .008)
            if q.axis > 0:
                p["solid"].value = (.96, .97, 1., 1.)
                self.ribbon([[X0, Y0, 0], [X0, Y0, q.hmax * 1.08 * q.axis]], .012)
                for z in q.ticks:
                    if z <= q.hmax * 1.08 * q.axis:
                        c = np.array([X0, Y0, z]); self.ribbon([c, c - .1 * self.right], .012)
            # stems and cards: opaque, so that they show through the surface
            for x, y, up, size, tex, rgb in q.cards:
                z = max(top((x, y)), 0)
                p["mode"].value = 1; p["solid"].value = (*rgb, .95)
                self.ribbon([[x, y, z], [x, y, z + up - size * .5]], .011)
                p["mode"].value = 2; p["solid"].value = (*rgb, 1.); self.tex[tex].use(0); p["tex"].value = 0
                self.board(np.array([x, y, z + up]), size)
            pts = None
            if q.trail is not None and len(q.trail) > 0:
                pts = np.column_stack([q.trail, self.at(q.h, q.trail) + .035])
                if len(pts) > 2:
                    p["mode"].value = 1; p["solid"].value = (*q.trail_rgb, 1.); self.ribbon(pts, .024)
            # surface, far triangles first
            if q.surf > 0:
                p["mode"].value = 0; p["fade"].value = q.fade * q.surf
                gy, gx = np.gradient(q.h, self.gy, self.gx)
                nor = np.stack([-gx, -gy, np.ones_like(gx)], -1); nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
                far = (self.x - self.eye[0]) ** 2 + (self.y - self.eye[1]) ** 2 + (q.h - self.eye[2]) ** 2
                order = np.argsort(-far.ravel()[self.quads[:, 0]])
                self.ms.depth_mask = False
                self.draw(np.stack([self.x, self.y, q.h], -1), self.quads[order].ravel(), nor, self.uv)
                self.ms.depth_mask = True
                p["fade"].value = q.fade
            self.ms.depth_mask = False
            for x, y, size, rgb in q.points:
                c = np.array([x, y, max(top((x, y)), 0) + .02]); v = self.eye - c
                p["mode"].value = 3; p["solid"].value = (*rgb, 1.); self.board(c + .15 * v / np.linalg.norm(v), size)
            if pts is not None:
                v = self.eye - pts[-1]
                p["mode"].value = 3; p["solid"].value = (*q.trail_rgb, 1.); self.board(pts[-1] + .2 * v / np.linalg.norm(v), .4)
            self.ms.depth_mask = True
        self.ctx.copy_framebuffer(self.out, self.ms)
        return np.concatenate([np.frombuffer(self.out.read(components=4), "u1").reshape(h, w, 4)[::-1, :, :3],
                               np.full((h, w, 1), 255, "u1")], -1)

    def project(self, plot, p):
        """3-D point -> normalised screen position in [-1, 1]^2."""
        q = self.mvp @ np.append(np.asarray(p, float), 1.)
        return q[:2] / q[3] * plot.place[2] + np.array(plot.place[:2])
