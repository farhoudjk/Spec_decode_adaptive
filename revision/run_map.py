"""Step 2 of "when to speculate for MoE": a map of real server speeds.
python3 revision/run_map.py prompts | run 20b | run 120b | report      (LLAMA_SERVER, GGUF as in run_cpu_server.py)

RULES, pushed before any run.
Setups: gpt-oss-20b, everything on the GPU; gpt-oss-120b, experts of 12 of 36 layers on the CPU. llama.cpp, native 4-bit, A40.
Cells: 1, 2, 4, 8, 16 requests x code (MBPP), chat (ShareGPT), QA (SQuAD) x setup = 30 cells.
Settings: no speculation (no draft model loaded), EAGLE3 with 2, 4, 8 tokens checked per request and step. Drafts are chains.
120b op-offload: the variant with the higher speed of its best setting, averaged over 1, 4 and 16 requests, in step 1.
Prompts: at most 350 tokens, none used in an earlier run. Three separate parts per workload: "tune", "test0", "test1", with no
 prompt in two parts. Every setting gets the same prompts. A cell's test speed pools test0 and test1.
Load: closed batches, 256 tokens each, greedy, no early stop. Batches per part: 4, 3, 2, 2, 1 for 1, 2, 4, 8, 16 requests.
Speed: output tok/s while all requests of the batch are decoding. The server restarts for every part and setting, random order.

MEASUREMENT FIX, 2026-12-27, after the first 20b map and before any 120b data: llama.cpp puts requests in one pass only if their slot
numbers are consecutive (llama-batch.cpp, split_equal). The server's own slot choice left gaps, so many batches of 2, 4 and 8 requests ran
every step as 2-4 passes. Requests of a batch now use slots 0..n-1 (id_slot), and the run stops if a batch did not. Nothing else changed."""
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

import numpy as np
import requests

import run_cpu_server as R

OUT, PORT, GEN = "results_revision/map", 30961, 256
SIZES, REQS, WORK, PARTS = (0, 2, 4, 8), (1, 2, 4, 8, 16), ("code", "chat", "qa"), ("tune", "test0", "test1")
BATCHES = {1: 4, 2: 3, 4: 2, 8: 2, 16: 1}
PER_PART = sum(n * b for n, b in BATCHES.items())
THREADS = os.environ.get("THREADS", "8")


def prompts():
    from datasets import load_dataset
    from specloop_rt.real_corpus import build_corpus
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
    old = {tuple(p) for p in json.load(open("results_revision/big/raw.prompts.json"))}
    used = {t for seed in (0, 1, 2) for k in ("rag", "chat") for t in build_corpus(k, 700, seed=seed)}
    code = [f"{x['text']}\n\nThe function must pass these tests:\n" + "\n".join(x["test_list"]) for x in load_dataset("google-research-datasets/mbpp", split="test")]
    random.Random(8).shuffle(code)
    res = {}
    for name, texts in (("code", code), ("chat", build_corpus("chat", 4000, seed=8)), ("qa", build_corpus("rag", 4000, seed=8))):
        keep = []
        for t in dict.fromkeys(texts):
            if t in used:
                continue
            x = tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=True, return_dict=False)
            if len(x) <= 350 and tuple(x) not in old:
                keep.append(x)
            if len(keep) == PER_PART * len(PARTS):
                break
        assert len(keep) == PER_PART * len(PARTS), (name, len(keep))
        res[name] = {p: keep[i * PER_PART:(i + 1) * PER_PART] for i, p in enumerate(PARTS)}
        print(name, "median prompt", int(np.median([len(x) for x in keep])), "tokens")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/raw.prompts.json", "w"))


def raw(setup, tag=None):
    """raw file of a setup; for 20b the rerun with pinned slots ("_fixed") replaces the first map once it is complete"""
    if tag is None:
        f = f"{OUT}/raw.{setup}_fixed.jsonl"
        tag = "_fixed" if os.path.exists(f) and len({(r["part"], r["size"]) for r in map(json.loads, open(f))}) == 12 else ""
    return f"{OUT}/raw.{setup}{tag}.jsonl"


def command(setup, size, offload, port=PORT, ncmoe=None):
    ncmoe = {"20b": 0, "120b": 12}[setup] if ncmoe is None else ncmoe
    g = os.environ["GGUF"]
    cmd = [os.environ["LLAMA_SERVER"], "-m", f"{g}/gpt-oss-{setup}.gguf", "--port", str(port), "-ngl", "999", "--fit", "off", "-np", "16", "-c", str(16 * 768),
           "-b", "2048", "-ub", "512", "-fa", "on", "-t", THREADS, "-tb", THREADS, "--load-mode", "none", "--cache-ram", "0", "--no-warmup", "--no-webui"]
    if ncmoe:
        cmd += ["--n-cpu-moe", str(ncmoe)] + ([] if offload else ["--no-op-offload", "--no-host"])
    if size:
        cmd += ["--spec-type", "draft-eagle3", "-md", f"{g}/eagle3-{setup}.gguf", "-ngld", "999", "--spec-draft-n-max", str(size - 1), "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
    return cmd


def start(cmd, log, port=PORT):
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError(f"server stopped, see {log}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return p
        except requests.RequestException:
            pass
        time.sleep(.5)
    raise RuntimeError("server did not start")


def one(ids, gen, res, i, port=PORT, extra=None):
    """arrival time of every token, and the accepted draft tokens of every step"""
    times, acc, last = [], [], {}
    with requests.post(f"http://127.0.0.1:{port}/completion", stream=True, timeout=3600, json={
            "prompt": ids, "n_predict": gen, "temperature": 0, "ignore_eos": True, "stream": True, "cache_prompt": False, "return_tokens": True,
            "timings_per_token": True, **(extra or {})}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith(b"data: "):
                d = json.loads(line[6:])
                t = d.get("timings") or {}
                made = t.get("predicted_n", 0) - len(times)  # the stream leaves out tokens held back as half characters
                if made > 0:
                    times += [time.time()] * made
                    acc += [(t.get("draft_n", 0), t.get("draft_n_accepted", 0))] * made
                if d.get("stop"):
                    last = t
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip([(0, 0)] + acc, acc) if b[0] > a[0]]
    res[i] = {"times": times, "steps": steps, "timings": last}


def batch(ps, gen=GEN, port=PORT):
    res, t0 = [None] * len(ps), time.time()
    th = [threading.Thread(target=one, args=(p, gen, res, i, port, {"id_slot": i})) for i, p in enumerate(ps)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert all(r and len(r["times"]) >= gen - 1 for r in res), [r and len(r["times"]) for r in res]
    a, b = max(r["times"][0] for r in res), min(r["times"][-1] for r in res)
    return {"decode_tokens": sum(sum(a < t <= b for t in r["times"]) for r in res), "decode_s": b - a, "tokens": sum(len(r["times"]) for r in res),
            "s": max(r["times"][-1] for r in res) - t0, "times": [[round(t - t0, 4) for t in r["times"]] for r in res], "steps": [r["steps"] for r in res], "timings": [r["timings"] for r in res]}


def run(setup, offload, tag="", ncmoe=None, reqs=REQS):
    ps = json.load(open(f"{OUT}/raw.prompts.json"))
    path = raw(setup, tag)
    done = {(r["part"], r["size"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    t0 = time.time()
    for k, part in enumerate(PARTS):
        for size in random.Random(100 + k).sample(SIZES, len(SIZES)):
            if (part, size) in done:
                continue
            t, rows = time.time(), []
            p = start(command(setup, size, offload, ncmoe=ncmoe), f"{OUT}/server_{setup}{tag}_{part}_{size}.log")
            try:
                batch([ps["code"]["tune"][0]] * 2, 32)
                cells = [(w, n) for w in WORK for n in reqs]
                random.Random(k).shuffle(cells)
                for w, n in cells:
                    i = sum(m * BATCHES[m] for m in REQS if m < n)
                    for j in range(BATCHES[n]):
                        rows.append({"setup": setup, "offload": offload, "part": part, "size": size, "work": w, "n": n, **batch(ps[w][part][i + j * n:i + (j + 1) * n])})
            finally:
                R.stop(p)
            slots, k = [int(m) for m in re.findall(r"launch_slot_: id\s+(\d+)", open(f"{OUT}/server_{setup}{tag}_{part}_{size}.log").read())], 2
            assert len(slots) == 2 + sum(r["n"] for r in rows), "slot log incomplete"
            for r in rows:
                assert sorted(slots[k:k + r["n"]]) == list(range(r["n"])), ("requests not in slots 0..n-1", r["work"], r["n"])
                k += r["n"]
            with open(path, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"[{(time.time() - t0) / 60:5.1f} min] {setup}{tag} {part} size {size}: {time.time() - t:.0f} s", flush=True)


def speed(rows, **kw):
    x = [r for r in rows if all(r[k] in v if isinstance(v, tuple) else r[k] == v for k, v in kw.items())]
    return sum(r["decode_tokens"] for r in x) / sum(r["decode_s"] for r in x)


def report():
    print("REAL SERVERS (llama.cpp, A40): output tok/s while all requests decode, test prompts. EAGLE3 drafts are chains; size = tokens checked per request and step")
    test = ("test0", "test1")
    for setup, title in (("20b", "gpt-oss-20b, all on the GPU"), ("120b", "gpt-oss-120b, experts of 12 of 36 layers on the CPU")):
        path = raw(setup)
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)]
        print(f"\n{title}" + (f", op-offload {'ON' if rows[0]['offload'] else 'OFF'}" if setup == "120b" else "") + "\nwork requests |  none  size 2  size 4  size 8 | best    gain over none | part test0 alone, test1 alone")
        for w in WORK:
            for n in REQS:
                v = [speed(rows, part=test, work=w, n=n, size=z) for z in SIZES]
                each = [SIZES[int(np.argmax([speed(rows, part=p, work=w, n=n, size=z) for z in SIZES]))] for p in test]
                print(f"{w:4s} {n:8d} | " + " ".join(f"{x:6.1f}" for x in v) + f"  | size {SIZES[int(np.argmax(v))]}  x{max(v) / v[0]:.2f}" + f"             | {each[0]}, {each[1]}")
        print("accepted draft tokens per step, size 8: " + ", ".join(f"{w} {np.mean([a for r in rows if r['work'] == w and r['size'] == 8 for s in r['steps'] for d, a in s if d == 7]):.2f}" for w in WORK))
        dev = [abs(speed(rows, part="test0", work=w, n=n, size=z) / speed(rows, part="test1", work=w, n=n, size=z) - 1) for w in WORK for n in REQS for z in SIZES]
        print(f"difference between the two test parts: median {100 * np.median(dev):.1f}%, 90th percentile {100 * np.percentile(dev, 90):.1f}%")


if __name__ == "__main__":
    c = sys.argv[1]
    prompts() if c == "prompts" else report() if c == "report" else run(sys.argv[2], os.environ.get("OP_OFFLOAD") == "1", sys.argv[3] if len(sys.argv) > 3 else "")
