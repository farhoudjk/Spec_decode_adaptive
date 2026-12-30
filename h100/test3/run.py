"""Test 3: a whole model in a real server. gpt-oss-20b, 12 of 24 expert layers in RAM, with and without drafts. Rules: RULES.md
python3 run.py smoke | tune | full | report        (needs LLAMA_SERVER and GGUF, see setup.sh; results go to OUT)"""
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT", os.path.expanduser("~/cpu_gpu_test/test3"))
PORT = int(os.environ.get("PORT", "30961"))
SIZES, REQS, WORK = (0, 2, 4, 8), (1, 4, 16), ("code", "chat", "qa")
BATCHES = {1: 4, 2: 3, 4: 2, 8: 2, 16: 1}     # how the prompt file is laid out, as on the A40
WAYS = ("gpu", "cpu", "copy", "cache", "share", "balanced")
CACHE = "800"                                   # MiB on the GPU for experts of the 12 layers, the same for cache, share and balanced
E, T, U = map(float, os.environ.get("PRICES", "0.12,1.0,1.136").split(","))   # ms per expert and per token on the CPU, ms per copied expert (prices.py)
TUNE = {"share": ("0.15", "0.3", "0.5", "0.7"), "balanced": tuple(f"{E:.4f},{T * m:.4f},{U:.4f}" for m in (0.7, 1.0, 1.5, 2.2))}


def command(way, size, value, threads):
    g = os.environ["GGUF"]
    cmd = [os.environ["LLAMA_SERVER"], "-m", f"{g}/gpt-oss-20b.gguf", "--port", str(PORT), "-ngl", "999", "--fit", "off", "-np", "16", "-c", str(16 * 768), "-b", "2048", "-ub", "512",
           "-fa", "on", "-t", threads, "-tb", threads, "--load-mode", "none", "--cache-ram", "0", "--no-warmup", "--no-webui"]
    env = dict(os.environ) | {"LLAMA_ARG_LOG_VERBOSITY": "4"}   # the cache statistics are only printed at this level
    if way != "gpu":
        cmd += ["--n-cpu-moe", "12"]
    if way == "cpu":
        cmd += ["--no-op-offload", "--no-host"]
    if way in ("cache", "share", "balanced"):   # decoding steps never use the engine's own copying, prompts of up to 128 tokens neither
        cmd += ["--moe-cache-mib", CACHE, "--moe-cache-cpu-share", {"cache": "0", "share": value, "balanced": "0.5"}[way]]
        env |= {"GGML_OP_OFFLOAD_MIN_BATCH": "129", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}
        if way == "balanced":
            env["LLAMA_MOE_CACHE_BALANCE"] = value
    if size:
        cmd += ["--spec-type", "draft-eagle3", "-md", f"{g}/eagle3-20b.gguf", "-ngld", "999", "--spec-draft-n-max", str(size - 1), "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
    return cmd, env


def start(cmd, env, log):
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(1200):
        if p.poll() is not None:
            raise RuntimeError(f"server stopped, see {log}")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                return p
        except OSError:
            pass
        time.sleep(.5)
    raise RuntimeError("server did not start")


def stop(p):
    p.terminate()
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def one(ids, gen, res, i):
    """arrival time of every token, the drafts of every step, and the tokens"""
    times, acc, out = [], [], []
    body = {"prompt": ids, "n_predict": gen, "temperature": 0, "ignore_eos": True, "stream": True, "cache_prompt": False, "return_tokens": True, "timings_per_token": True, "id_slot": i}
    q = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=7200) as r:
        for line in r:
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                d = json.loads(line[6:])
                t = d.get("timings") or {}
                made = t.get("predicted_n", 0) - len(times)
                if made > 0:
                    times += [time.time()] * made
                    acc += [(t.get("draft_n", 0), t.get("draft_n_accepted", 0))] * made
                if not d.get("stop"):
                    out += d.get("tokens") or []
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip([(0, 0)] + acc, acc) if b[0] > a[0]]
    res[i] = {"times": times, "steps": steps, "out": out}


def batch(ps, gen):
    res, t0 = [None] * len(ps), time.time()
    th = [threading.Thread(target=one, args=(p, gen, res, i)) for i, p in enumerate(ps)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert all(r and len(r["times"]) >= gen - 1 for r in res), [r and len(r["times"]) for r in res]
    a, b = max(r["times"][0] for r in res), min(r["times"][-1] for r in res)
    return {"decode_tokens": sum(sum(a < t <= b for t in r["times"]) for r in res), "decode_s": b - a, "accepted": sum(s[1] for r in res for s in r["steps"]), "drafted": sum(s[0] for r in res for s in r["steps"]),
            "times": [[round(t - t0, 4) for t in r["times"]] for r in res], "out": [r["out"] for r in res]}


def server_run(way, size, value, threads, part, cells, gen, path, log, rep=0):
    """one server start; cells: (work, requests, batches)"""
    ps, t, rows = json.load(open(f"{HERE}/prompts.json")), time.time(), []
    p = start(*command(way, size, value, threads), log)
    try:
        batch([ps["code"]["tune"][0]] * 2, 32)
        for w, n, k in cells:
            i = sum(m * BATCHES[m] for m in BATCHES if m < n)
            for j in range(k):
                rows.append({"way": way, "size": size, "value": value, "threads": threads, "part": part, "work": w, "n": n, "gen": gen, "j": j, "rep": rep, **batch(ps[w][part][i + j * n:i + (j + 1) * n], gen)})
    finally:
        stop(p)
    text = open(log, errors="replace").read()
    stats = re.findall(r"llama_moe_cache: (ubatch.*?|large batches.*?|balance.*?)\n", text)
    for r in rows:
        r["cache"] = stats
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{time.strftime('%H:%M:%S')} {way:9s} size {size} {value or '':16s} {part}: {time.time() - t:4.0f} s, tok/s " + " ".join(f"{w[:2]}{n}:{speed([r for r in rows if r['work'] == w and r['n'] == n]):.1f}" for w, n, _ in cells) + (f" | {'; '.join(stats)}" if stats else ""), flush=True)
    return rows


def speed(rows):
    return sum(r["decode_tokens"] for r in rows) / sum(r["decode_s"] for r in rows)


def load(name):
    f = f"{OUT}/raw.{name}.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def best(rows):
    """every load of 'full' runs twice, far apart in time; the faster one counts, for all ways alike (protection against slow phases of the machine)"""
    x = {}
    for r in rows:
        k = r["part"], r["way"], r["size"], r["work"], r["n"], r["j"]
        if k not in x or speed([r]) > speed([x[k]]):
            x[k] = r
    return list(x.values())


def mean(rows, reqs, **kw):
    """mean over workloads and loads of tok/s"""
    x = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return statistics.mean(speed([r for r in x if r["work"] == w and r["n"] == n]) for w in WORK for n in reqs)


def smoke():
    """every way starts, uses the CPU where it should, and writes the same kind of text"""
    path = f"{OUT}/raw.smoke.jsonl"
    if os.path.exists(path):
        os.remove(path)
    val = {"share": "0.3", "balanced": TUNE["balanced"][1]}
    for way in WAYS:
        for size in (0, 4):
            server_run(way, size, val.get(way), os.environ.get("THREADS", "4"), "tune", [("code", 1, 1), ("qa", 4, 1), ("chat", 16, 1)], 48, path, f"{OUT}/server_smoke_{way}_{size}.log")
    rows = load("smoke")
    ref = {(r["work"], r["n"]): r["out"] for r in rows if r["way"] == "gpu" and r["size"] == 0}
    print("\nfirst 16 tokens equal to all-in-GPU without drafts (share of requests; small differences are normal, a value near 0 is not):")
    for way in WAYS:
        for size in (0, 4):
            x = [a[:16] == b[:16] for r in rows if r["way"] == way and r["size"] == size for a, b in zip(r["out"], ref[r["work"], r["n"]])]
            print(f"  {way:9s} size {size}: {sum(x)}/{len(x)}")
    print("SMOKE FINISHED")


def tune():
    """threads for all ways on 'cpu'; then the one free value of share and of balanced, on the tuning prompts"""
    path, cells = f"{OUT}/raw.tune.jsonl", [(w, n, 1) for w in WORK for n in (4, 16)]
    done = {(r["way"], r["size"], r["value"], r["threads"]) for r in load("tune")}

    def go(way, size, value, th):
        if (way, size, value, th) not in done:
            server_run(way, size, value, th, "tune", cells, 128, path, f"{OUT}/server_tune.log")
    cpus = len(os.sched_getaffinity(0))   # only the cores that this test may use
    half, all_ = str(max(1, cpus // 2)), str(cpus)
    for th in (half, all_):
        go("cpu", 4, None, th)
    rows = load("tune")
    th = max((half, all_), key=lambda t: mean(rows, (4, 16), way="cpu", size=4, threads=t))
    best = {"threads": th}
    for way, values in TUNE.items():
        for v in values:
            for size in (0, 4):
                go(way, size, v, th)
        rows = load("tune")
        score = {v: statistics.mean(mean(rows, (4, 16), way=way, size=z, value=v, threads=th) for z in (0, 4)) for v in values}
        best[way] = max(score, key=score.get)
        print(way, {v: round(s, 2) for v, s in score.items()}, "->", best[way], flush=True)
    json.dump(best, open(f"{OUT}/chosen.json", "w"))
    print("TUNING FINISHED", best)


def full():
    best_, path = json.load(open(f"{OUT}/chosen.json")), f"{OUT}/raw.full.jsonl"
    done = {(r["part"], r["way"], r["size"], r["rep"]) for r in load("full")}
    for rep in range(2):
        for k, part in enumerate(("test0", "test1")):
            plan = [(w, z) for w in WAYS for z in SIZES]
            random.Random(300 + k + 10 * rep).shuffle(plan)
            for way, size in plan:
                if (part, way, size, rep) not in done:
                    cells = [(w, n, BATCHES[n]) for w in WORK for n in REQS]
                    random.Random(k + 10 * rep).shuffle(cells)
                    server_run(way, size, best_.get(way), best_["threads"], part, cells, 256, path, f"{OUT}/server_{part}_{way}_{size}_{rep}.log", rep)
            report()


def report():
    every = load("full")
    rows, passes = best(every), len({(r["part"], r["rep"]) for r in every})
    parts = sorted({r["part"] for r in rows})
    print(f"\nTEST 3: gpt-oss-20b, 12 of 24 expert layers in RAM, whole model. Parts: {parts}. Values: {json.load(open(OUT + '/chosen.json'))}")
    v = {}
    for n in REQS:
        print(f"\n{n} request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)")
        for way in WAYS:
            for z in SIZES:
                v[way, n, z] = mean(rows, (n,), way=way, size=z)
            print(f"  {way:9s}" + "".join(f"{v[way, n, z]:8.1f}" + (f" ({100 * (v[way, n, z] / v[way, n, 0] - 1):+4.0f}%)" if z else "") for z in SIZES))
    ok, g = lambda b: "PASS" if b else "FAIL", lambda way, n: v[way, n, 4] / v[way, n, 0] - 1
    top = lambda way, n: max(v[way, n, z] for z in SIZES)
    print("\nRULES, fixed before any run")
    print(f"R1  16 requests, 3 drafts against none: cpu {100 * g('cpu', 16):+.0f}% (must lose), balanced {100 * g('balanced', 16):+.0f}% (must gain at least 20%) -> {ok(g('cpu', 16) < 0 and g('balanced', 16) >= .2)}")
    print(f"R2  1 and 4 requests, 3 drafts against none, balanced: {100 * g('balanced', 1):+.0f}%, {100 * g('balanced', 4):+.0f}% (each at least 5%) -> {ok(min(g('balanced', 1), g('balanced', 4)) >= .05)}")
    other = max(top(w, 16) for w in ("cpu", "copy", "cache"))
    print(f"R3  16 requests, best size of balanced against the best of cpu, copy and cache: {100 * (top('balanced', 16) / other - 1):+.0f}% (at least 10%) -> {ok(top('balanced', 16) / other >= 1.1)}")
    x = v['balanced', 16, 4] / v['share', 16, 4] - 1
    print(f"R4  16 requests, 3 drafts: balanced against the tuned fixed share: {100 * x:+.0f}% (at least 5%) -> {ok(x >= .05)}")
    slow = [speed([a]) / speed([b]) for a in every for b in rows if all(a[k] == b[k] for k in ("part", "way", "size", "work", "n", "j")) and a["rep"] != b["rep"]]
    if slow:
        print(f"slower run against faster run of the same load: median {100 * statistics.median(slow):.0f}%, below 80% in {sum(x < .8 for x in slow)} of {len(slow)}")
    if passes < 4:
        print(f"NOT FINAL: {passes} of 4 passes (two parts, twice).")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"smoke": smoke, "tune": tune, "full": full, "report": report}[sys.argv[1]]()
