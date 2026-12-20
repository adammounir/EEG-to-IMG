"""Provisional voice for a block whose new recording is not in yet (blocks 7 and 8, 20 Dec).

The words of the text are spread at an even pace over LENGTH seconds (as script_cues.py does), so that the scene can
be timed and checked. With the recording: set PROVISIONAL = False in the scene, run Whisper (README), build.
"""
import re

from common import Sync, VideoScene, _norm


def provisional_words(script, length, start=.6, tail=2.5, beat=1.2):
    toks = script.split()
    beats = sum(t == "(beat)" for t in toks)
    words = [t for t in toks if t != "(beat)"]
    stop = lambda w: bool(re.search(r"[.?:]$", w))
    weight = lambda w: len(w) + 3
    k = (length - start - tail - beats * beat) / (sum(map(weight, words)) + 6 * sum(map(stop, words)))
    t, out = start, []
    for tok in toks:
        if tok == "(beat)":
            t += beat
            continue
        out.append((round(t, 2), tok))
        t += weight(tok) * k + (6 * k if stop(tok) else 0)
    return out


class Voice(Sync):
    """Sync on the real cues, or on the text when PROVISIONAL is set on the scene."""

    PROVISIONAL, TEXT, LENGTH = False, "", 0.0

    def setup(self):
        if not self.PROVISIONAL:
            return super().setup()
        VideoScene.setup(self)
        self.length = self.LENGTH
        self.words = [(t, _norm(w)) for t, w in provisional_words(self.TEXT, self.LENGTH)]
