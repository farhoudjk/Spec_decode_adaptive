"""Small table of a raw map file, without prompts or text. python3 revision/compact_map.py <setup> [tag] > compact_<setup><tag>.csv
One line per batch. decode_tokens / decode_s = output tok/s while all requests decode. steps = steps per request inside that window (mean over
requests). drafted, accepted = sums over all requests and the whole answer. acc0..acc7 = number of full steps with that many accepted drafts."""
import json
import sys

import numpy as np

from predict_map import sum_steps
from run_map import raw

setup, tag = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
print("setup,tag,part,size,work,n,decode_tokens,decode_s,steps,drafted,accepted," + ",".join(f"acc{i}" for i in range(8)))
for r in map(json.loads, open(raw(setup, tag))):
    a, b = max(x[0] for x in r["times"]), min(x[-1] for x in r["times"])
    steps = np.mean([sum_steps(x, s, a, b) if r["size"] else len({v for v in x if a < v <= b}) for x, s in zip(r["times"], r["steps"])])
    s = [x for q in r["steps"] for x in q]
    full = [ok for d, ok in s if d == r["size"] - 1]
    print(",".join(map(str, [setup, tag, r["part"], r["size"], r["work"], r["n"], r["decode_tokens"], round(r["decode_s"], 4), round(steps, 2), sum(d for d, _ in s), sum(ok for _, ok in s)] + [full.count(i) for i in range(8)])))
