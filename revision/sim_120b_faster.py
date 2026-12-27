"""Information only, written after the verdict: would a faster GPU or CPU-GPU link change it? python3 revision/sim_120b_faster.py <GPU speedup> <link speedup>
Divides every measured GPU time and loading time; the CPU and the run lengths stay the same. GPU clock."""
import contextlib
import io
import sys

import numpy as np

import sim_120b as X

gpu, link = float(sys.argv[1]), float(sys.argv[2])
prepare = X.prepare


def faster():
    prepare()
    G = X.G
    G["cm"].rest = {n: v / gpu for n, v in G["cm"].rest.items()}
    G["cm"].w = G["cm"].w / gpu
    G["part"] = {k: v / np.array([gpu, gpu, 1, gpu]) for k, v in G["part"].items()}
    G["load"] = {f: (t / link, s) for f, (t, s) in G["load"].items()}
    for b in G["b"]:
        b["other"] = {k: v / gpu for k, v in b["other"].items()}
        b["cheap"] = {k: (a, o / gpu, e / gpu) for k, (a, o, e) in b["cheap"].items()}


X.prepare = faster
text = io.StringIO()
with contextlib.redirect_stdout(text):
    X.main()
rows = [l.split("|") for l in text.getvalue().split("4. GPU TIME")[1].splitlines() if l[:8].strip()[:2] in ("32", "48") and "|" in l]
for r in rows:
    a, b, da, db = map(float, r[1].split()); c = float(r[2])
    print(f"GPU x{gpu:g}, link x{link:g}: {' slots '.join(r[0].split())} requests: (a) {a:.0f} (b) {b:.0f} (d) {max(da, db):.0f} (c) {c:.0f} tok/s   (c)/best of all x{c / max(a, b, da, db):.2f}, (c)/best of a,b x{c / max(a, b):.2f}")
