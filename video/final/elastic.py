"""Elastic timing: an animation takes the free time the voice leaves before the next cue.

Adam (19 Dec): some visuals went too fast because the voice left them no time. The soundtrack now
has pauses after each sentence and longer ones at the key visuals; this mixin makes the animations
use them instead of finishing early and holding still.

How: before the real render, the scene is run once without drawing (a few seconds, in a
subprocess). For each stretch between two ``self.at`` cues it measures how long the animations
last and how long the voice leaves. The real render then plays every animation of that stretch
slower, by the factor that fills the stretch up to ``HOLD`` seconds before the next cue, never
slower than ``MAX``. Explicit ``self.wait`` calls are kept as they are. A stretch is never sped up.

Use: ``class B4MLP(Elastic, Sync)`` (Elastic first). Nothing else changes in the scene.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from manim import Wait, tempconfig
from manim.animation.animation import prepare_animation

MAX = 1.8    # an animation is never played slower than this
HOLD = 0.35  # still time kept before each cue, in seconds
ENV = "ELASTIC_PROFILE"  # set in the profiling run: path of the JSON to write


class Elastic:
    def setup(self):
        super().setup()
        self._seg, self._in_at = 0, False
        self._anim, self._wait = 0.0, 0.0
        self._start = 0.0
        self._prof: list[dict] = []
        self._factors: list[float] = []
        if not os.environ.get(ENV):
            self._factors = self._measure()

    # ---------------------------------------------------------------- profiling run
    def _measure(self) -> list[float]:
        src = type(self).construct.__code__.co_filename  # works however Manim loaded the scene file
        out = Path(src).resolve().parent.parent / "media" / "elastic" / f"{type(self).__name__}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, __file__, src, type(self).__name__],
                           env={**os.environ, ENV: str(out)}, capture_output=True, text=True)
        if r.returncode or not out.exists():
            print(f"[elastic] {type(self).__name__}: profiling failed, no stretching\n{r.stderr[-2000:]}",
                  file=sys.stderr)
            return []
        segs = json.loads(out.read_text())
        f = []
        for s in segs:
            free = s["gap"] - HOLD - s["wait"]
            f.append(min(MAX, max(1.0, free / s["anim"])) if s["anim"] > 1e-6 else 1.0)
        n = sum(x > 1.01 for x in f)
        print(f"[elastic] {getattr(self, 'BLOCK', '')}: {n}/{len(f)} stretches slowed down, "
              f"mean x{sum(f) / max(1, len(f)):.2f}", file=sys.stderr)
        return f

    # ---------------------------------------------------------------- timing hooks
    def at(self, cue, d: float = 0.0, n: int = 0) -> None:
        t = (cue if isinstance(cue, (int, float)) else self.T(cue, n)) + d
        now = self.renderer.time
        if os.environ.get(ENV):
            self._prof.append({"cue": str(cue), "gap": max(t, now) - self._start,
                               "anim": self._anim, "wait": self._wait})
        self._in_at = True
        try:
            super().at(cue, d, n)
        finally:
            self._in_at = False
        self._seg += 1
        self._anim = self._wait = 0.0
        self._start = self.renderer.time

    def play(self, *args, **kw):
        if self._in_at:
            return super().play(*args, **kw)
        anims = [prepare_animation(a) for a in args]
        waiting = all(isinstance(a, Wait) for a in anims)
        f = self._factors[self._seg] if self._seg < len(self._factors) else 1.0
        if f > 1.0 and not waiting:
            if "run_time" in kw:
                kw["run_time"] *= f
            else:
                for a in anims:
                    if not isinstance(a, Wait):
                        a.run_time *= f
        t0 = self.renderer.time
        res = super().play(*anims, **kw)
        dt = self.renderer.time - t0
        if waiting:
            self._wait += dt
        else:
            self._anim += dt
        return res

    def tear_down(self):
        path = os.environ.get(ENV)
        if path:
            Path(path).write_text(json.dumps(self._prof))
        super().tear_down()


if __name__ == "__main__":  # profiling run: python elastic.py <scene file> <class>
    src, cls = sys.argv[1], sys.argv[2]
    sys.path.insert(0, str(Path(src).resolve().parent))
    spec = importlib.util.spec_from_file_location(Path(src).stem, src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempconfig({"from_animation_number": 10 ** 7, "write_to_movie": False, "save_last_frame": False,
                     "disable_caching": True, "progress_bar": "none", "verbosity": "ERROR"}):
        getattr(mod, cls)().render()
