"""Prices for test 3's balanced border, from this machine's test 2 (gpt-oss-20b): ms per expert on the CPU, ms per token on the CPU, ms per copied expert.
The server's CPU part uses the plain weight format, so the token price is scaled if test 2 ran with repacked weights. Median of the repetitions."""
import glob
import re
import statistics
import sys

out = []
for f in sorted(glob.glob(sys.argv[1] + "/run_20b_*/log.txt")):
    t = open(f).read()
    speeds = {(int(a), b): float(c) for a, b, c in re.findall(r"3 drafts,\s+(\d+) threads, (plain|repacked)\s+weights:\s+([\d.]+) ms", t)}
    n, kind = re.search(r"Chosen for all CPU work: (\d+) threads, (plain|repacked)", t).groups()
    e, k = map(float, re.search(r"CPU time\s+= [\d.]+ ms \+ ([\d.]+) per expert \+ ([\d.]+) per token", t).groups())
    up = float(re.search(r"GPU time\s+= [\d.]+ ms \+ ([\d.]+) per expert", t).group(1))
    out.append((e, k * speeds[int(n), "plain"] / speeds[int(n), kind], up))
assert out, "no finished test 2 found"
print(",".join(f"{statistics.median(x):.4f}" for x in zip(*out)))
