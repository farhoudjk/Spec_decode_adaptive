"""Tests 3b, 3c, 4 and 5: the same program as test 3 (h100/test3/run.py, unchanged) with other settings. Rules: RULES.md
python3 run.py 20b_6 | 20b_12 | 20b_18 | 20b_24 | 20b_32users | qwen | 120b   smoke | tune | full | report        (LLAMA_SERVER, GGUF, OUT as in test 3; results go to OUT/<setting>)"""
import importlib.util
import json
import os
import shutil
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("test3", f"{HERE}/../test3/run.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
# setting: model file, draft file, expert layers in RAM, cache in MiB (a sixth of the experts in RAM, as in test 3), ways, sizes, requests
# 20b_6 has more than a sixth: a step can use all 32 experts of a layer, and with fewer than 32 places the engine turns the cache off for this step (RULES.md, 31 December)
FEW, ALL = ("cpu", "copy", "cache", "share", "balanced"), t.WAYS
SET = {"20b_6": ("gpt-oss-20b", "eagle3-20b", 6, 500, FEW, (0, 4, 8), (1, 4, 16)), "20b_24": ("gpt-oss-20b", "eagle3-20b", 24, 1600, FEW, (0, 4, 8), (1, 4, 16)),
       "20b_18": ("gpt-oss-20b", "eagle3-20b", 18, 1200, FEW, (0, 4, 8), (1, 4, 16)),
       "20b_12": ("gpt-oss-20b", "eagle3-20b", 12, 800, FEW, (0, 4, 8), (2, 8)), "20b_32users": ("gpt-oss-20b", "eagle3-20b", 12, 800, ALL, (0, 2, 4), (32,)), "qwen": ("qwen3-30b-a3b-q4_k_m", "eagle3-qwen", 24, 1400, ALL, t.SIZES, (1, 4, 16)),
       "120b": ("gpt-oss-120b", "eagle3-120b", 32, 6000, ALL[1:], (0, 2, 4), (1, 4, 16))}
# test 6 (31 December): one curve for drafts and users. 20b_curve and 20b_big: no drafts, many loads. 20b_drafts: 2 and 5 drafts. 20b_cache2, 20b_cache4: larger caches. 20b_3cpu: half of the CPUs
G = ("gpt-oss-20b", "eagle3-20b", 12)
SET |= {"20b_curve": (*G, 800, ALL, (0,), (1, 2, 4, 8, 16)), "20b_big": (*G, 800, ALL, (0,), (64, 128)), "20b_drafts": (*G, 800, ALL, (3, 6), (1, 4, 16)),
        "20b_cache2": (*G, 1600, FEW[2:], (0, 4, 8), (1, 4, 16)), "20b_cache4": (*G, 3200, FEW[2:], (0, 4, 8), (1, 4, 16)), "20b_3cpu": (*G, 800, FEW, (0, 4), (1, 4, 16))}
NEW = ("20b_curve", "20b_big", "20b_drafts", "20b_cache2", "20b_cache4", "20b_3cpu")
NAME, WHAT = sys.argv[1], sys.argv[2]
MODEL, DRAFT, LAYERS, CACHE, WAYS, SIZES, REQS = SET[NAME]
TEST3, OUT = t.OUT, f"{t.OUT}/{NAME}"
t.OUT, t.CACHE, t.WAYS, t.SIZES, t.REQS = OUT, str(CACHE), WAYS, SIZES, REQS
if NAME == "qwen":
    _open = open
    t.open = lambda f, *a, **k: _open(f"{HERE}/prompts_qwen.json" if str(f).endswith("/prompts.json") else f, *a, **k)
if NAME == "20b_big":         # code, chat and QA mixed: 64 and 128 different prompts per part
    import io
    t.WORK, t.BATCHES, _open2 = ("mix",), {64: 1, 128: 1}, open

    def with_mix(f, *a, **k):
        if not str(f).endswith("/prompts.json"):
            return _open2(f, *a, **k)
        ps = json.load(_open2(f))
        mix = {part: [x for three in zip(*(ps[w][part] for w in ("code", "chat", "qa"))) for x in three] for part in ("tune", "test0", "test1")}
        return io.StringIO(json.dumps(ps | {"mix": {part: x[:64] + x[:128] for part, x in mix.items()}}))

    t.open = with_mix
if NAME == "20b_32users":
    t.BATCHES = {32: 1}      # the first 32 prompts of each part (they are also used one by one in smaller loads)
if NAME in ("20b_32users", "20b_big"):
    _one = t.one

    def one(ids, gen, res, i):   # 32 connections in the same instant are too many for a small listen queue
        time.sleep(.005 * i)
        _one(ids, gen, res, i)

    t.one = one
_command = t.command


def command(*a):
    cmd, env = _command(*a)
    g = os.environ["GGUF"]
    new = {f"{g}/gpt-oss-20b.gguf": f"{g}/{MODEL}.gguf", f"{g}/eagle3-20b.gguf": f"{g}/{DRAFT}.gguf"}
    cmd = [new.get(x, x) for x in cmd]
    if "--n-cpu-moe" in cmd:
        cmd[cmd.index("--n-cpu-moe") + 1] = str(LAYERS)
    if NAME in ("20b_32users", "20b_big"):
        n = max(REQS)
        cmd[cmd.index("-np") + 1], cmd[cmd.index("-c") + 1] = str(n), str(n * 768)
    return cmd, env


t.command = command
if NAME == "120b":           # 63 GB are read from the disk at every start
    _sleep, _range = time.sleep, range
    t.range = lambda *a: _range(7200) if a == (1200,) else _range(*a)


def smoke_120b():
    """the first ways of test 5 start, fit into both memories, and write the same text as the CPU"""
    path = f"{OUT}/raw.smoke.jsonl"
    if os.path.exists(path):
        os.remove(path)
    best, ref = json.load(open(f"{OUT}/chosen.json")), None
    for way, size in (("cpu", 0), ("cpu", 4), ("copy", 4), ("cache", 4), ("share", 4), ("balanced", 0), ("balanced", 4)):
        rows = t.server_run(way, size, best.get(way), best["threads"], "tune", [("code", 1, 1), ("chat", 16, 1)], 48, path, f"{OUT}/server_smoke_{way}_{size}.log")
        out = [o[:16] for x in rows for o in x["out"]]
        ref = ref or out
        print(f"          first 16 tokens equal to the CPU without drafts: {sum(a == b for a, b in zip(out, ref))}/{len(ref)}", flush=True)
    print("SMOKE FINISHED")


def report():
    every = t.load("full")
    rows, passes = t.best(every), len({(r["part"], r["rep"]) for r in every})
    parts = sorted({r["part"] for r in rows})
    print(f"\n{NAME}: {MODEL}, {LAYERS} expert layers in RAM, whole model. Parts: {parts}. Values: {json.load(open(OUT + '/chosen.json'))}")
    v = {}
    for n in REQS:
        print(f"\n{n} request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)")
        for way in WAYS:
            for z in SIZES:
                v[way, n, z] = t.mean(rows, (n,), way=way, size=z)
            print(f"  {way:9s}" + "".join(f"{v[way, n, z]:8.1f}" + (f" ({100 * (v[way, n, z] / v[way, n, 0] - 1):+4.0f}%)" if z and 0 in SIZES else "") for z in SIZES))
    if NAME in NEW:
        print("Rules: test 6 in RULES.md, judged by law.py." + ("" if passes >= 4 else f"\nNOT FINAL: {passes} of 4 passes (two parts, twice)."))
        return
    ok, g = lambda b: "PASS" if b else "FAIL", lambda way, n: v[way, n, 4] / v[way, n, 0] - 1
    avg = lambda way: statistics.mean(g(way, n) for n in REQS)
    top = lambda way, n: max(v[way, n, z] for z in SIZES)
    print("\nRULES, fixed before any run")
    if NAME == "20b_32users":
        print(f"U1  32 requests, 3 drafts against none: balanced {100 * g('balanced', 32):+.0f}% (at least +10%) -> {ok(g('balanced', 32) >= .1)}")
        print(f"U2  the same drafts help more with balanced ({100 * g('balanced', 32):+.0f}%) than with everything in GPU memory ({100 * g('gpu', 32):+.0f}%), by at least 10 points -> {ok(g('balanced', 32) >= g('gpu', 32) + .1)}")
        other = max(top(w, 32) for w in ("cpu", "copy", "cache"))
        print(f"U3  best size of balanced against the best of cpu, copy and cache: {100 * (top('balanced', 32) / other - 1):+.0f}% (at least +10%) -> {ok(top('balanced', 32) / other >= 1.1)}")
    elif NAME == "120b":
        print(f"B1  16 requests, 3 drafts against none: cpu {100 * g('cpu', 16):+.0f}% (must lose), balanced {100 * g('balanced', 16):+.0f}% (at least +5%) -> {ok(g('cpu', 16) < 0 and g('balanced', 16) >= .05)}")
        for n in REQS:
            other = max(top(w, n) for w in ("cpu", "copy", "cache"))
            print(f"B2  {n} request(s), best size of balanced against the best of cpu, copy and cache: {100 * (top('balanced', n) / other - 1):+.0f}% (at least +10% at every load) -> {ok(top('balanced', n) / other >= 1.1)}")
    elif NAME != "qwen":
        print(f"S   3 drafts against none, mean over the loads {REQS}: cpu {100 * avg('cpu'):+.0f}% (must lose), balanced {100 * avg('balanced'):+.0f}% (at least +10%) -> {ok(avg('cpu') < 0 and avg('balanced') >= .1)}")
        x = {n: top("balanced", n) / max(top(w, n) for w in ("cpu", "copy", "cache")) - 1 for n in REQS}
        print("S2  best size of balanced against the best of cpu, copy and cache: " + ", ".join(f"{n} request(s) {100 * y:+.0f}%" for n, y in x.items()) + f"; mean {100 * statistics.mean(x.values()):+.0f}% (at least +10%) -> {ok(statistics.mean(x.values()) >= .1)}")
    else:
        print(f"Q1  16 requests, 3 drafts against none: cpu {100 * g('cpu', 16):+.0f}% (must lose), balanced {100 * g('balanced', 16):+.0f}% (at least +10%) -> {ok(g('cpu', 16) < 0 and g('balanced', 16) >= .1)}")
        print(f"Q2  the same, mean over 1, 4 and 16 requests: cpu {100 * avg('cpu'):+.0f}% (must lose), balanced {100 * avg('balanced'):+.0f}% (at least +5%) -> {ok(avg('cpu') < 0 and avg('balanced') >= .05)}")
        other = max(top(w, 16) for w in ("cpu", "copy", "cache"))
        print(f"Q3  16 requests, best size of balanced against the best of cpu, copy and cache: {100 * (top('balanced', 16) / other - 1):+.0f}% (at least +10%) -> {ok(top('balanced', 16) / other >= 1.1)}")
        x = v["balanced", 16, 4] / v["share", 16, 4] - 1
        print(f"Q4  16 requests, 3 drafts: balanced against the tuned fixed share: {100 * x:+.0f}% (at least +5%) -> {ok(x >= .05)}")
    if passes < 4:
        print(f"NOT FINAL: {passes} of 4 passes (two parts, twice).")


t.report = report
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if NAME not in ("qwen", "20b_3cpu"):
        assert WHAT in ("full", "report") or (NAME, WHAT) == ("120b", "smoke"), "the gpt-oss settings use the values chosen in test 3: only full and report"
        shutil.copy(f"{TEST3}/chosen.json", f"{OUT}/chosen.json")
    if NAME == "20b_6" and WHAT == "full" and not os.path.exists(f"{OUT}/cache_500"):   # keep the runs with the too small cache apart
        if os.path.exists(f"{OUT}/raw.full.jsonl"):
            os.rename(f"{OUT}/raw.full.jsonl", f"{OUT}/raw.full.cache_400.jsonl")
        open(f"{OUT}/cache_500", "w").close()
    {"smoke": smoke_120b if NAME == "120b" else t.smoke, "tune": t.tune, "full": t.full, "report": report}[WHAT]()
