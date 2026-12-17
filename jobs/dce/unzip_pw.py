"""Extract a password-protected zip in parallel, then any zip inside it. Password read from ~/.things_password."""
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PW = Path(os.path.expanduser("~/.things_password")).read_text().strip().encode()


def part(args):
    path, dest, i, n = args
    with zipfile.ZipFile(path) as z:
        z.setpassword(PW)
        names = z.namelist()[i::n]
        for name in names:
            z.extract(name, dest)
    return len(names)


def extract(path, dest, n=24):
    with zipfile.ZipFile(path) as z:  # folders first: workers creating the same one at once collide
        for d in {os.path.dirname(name) for name in z.namelist()}:
            os.makedirs(os.path.join(dest, d), exist_ok=True)
    with ProcessPoolExecutor(n) as ex:
        return sum(ex.map(part, [(path, dest, i, n) for i in range(n)]))


path, dest = sys.argv[1:3]
print(extract(path, dest), "files from", path, flush=True)
for inner in sorted(Path(dest).rglob("*.zip")):
    print(extract(str(inner), str(inner.parent)), "files from", inner, flush=True)
    inner.unlink()
