"""Which experts do the tokens use? A recording, information only: no pass mark, decides nothing about tests H, Q or S.
python3 revision/expert_use.py check <20b|qwen> | small <20b> | full <20b|qwen> | sizes | show <file.npz>
(LLAMA_SERVER, GGUF as in run_map.py; EXPERT_SO = the library built from expert_recorder.cpp)

Asked for by Feri, approved by Farhoud, 2026-12-29 1:04 AM Toronto. The speeds of these runs do not count: recording slows the server.
Runs: all experts on the GPU, part "tune" of the prompts of test H (Qwen: of test Q). Code, chat, QA; 1, 4, 16 requests; none, 2, 4, 8
 tokens checked; 4 batches of 1, 2 batches of 4, 1 batch of 16; 256 tokens, greedy, no early stop. Same binary and flags as tests H and Q.
Checks: every pass and layer holds tokens x k choices; no token has an expert twice; the prompt tokens seen by the model in every slot are
 the ones sent to that slot; texts of 3 prompts without drafts are the same with and without the recorder.
SECOND TRY, 2026-12-29 (Feri, 2:56 AM Toronto; queued by Farhoud): in the first try the text check failed (chat from token 179, QA from token 20).
 Likely cause: with a callback the CUDA backend cannot join the expert choice into one kernel (topk-moe.cu). So GGML_CUDA_DISABLE_FUSION=1 is
 now set for every server of this script, with and without the recorder. All 256 tokens of all 3 texts must still be the same; if not, the
 recording stops for good. Also new: drafted tokens recorded must equal drafted tokens reported by the server.
FIX, 2026-12-29 4:55 PM: the text check passed, then the slot check stopped the small run: the converter took the server's own start-up pass
 (tokens 0, 0 in slot 0, before any request) for a request. That one pass is now skipped, and the run stops if it looks different. No check was
 loosened.
Limit: 2 hours of GPU time in total, kept in gpu_minutes.txt. Any failed check stops everything."""
import json
import os
import random
import struct
import sys
import time

import numpy as np
import requests

import qwen_test  # noqa: F401  (teaches run_map the Qwen file names)
import run_map as M

OUT = os.environ.get("X_OUT", "results_revision/map/expert_use")
PROMPTS = {"20b": "results_revision/map/h/raw.prompts.json", "qwen": "results_revision/map/q/raw.prompts.json"}
SHAPE = {"20b": (24, 4, 32), "qwen": (48, 8, 128)}  # layers, experts per token, experts
WORK, REQS, SIZES, NB, LIMIT = M.WORK, (1, 4, 16), M.SIZES, {1: 4, 4: 2, 16: 1}, 120


def spent(add=0.):
    f = f"{OUT}/gpu_minutes.txt"
    v = (float(open(f).read()) if os.path.exists(f) else 0.) + add
    open(f, "w").write(f"{v:.2f}\n")
    return v


class Server:
    def __init__(self, setup, size, name, record=True):
        assert spent() < LIMIT - 8, "GPU time limit"
        assert time.time() < 1798586700, "too late: no new server after 6:25 PM Toronto, 29 Dec (Farhoud's GPU time ends at 7 PM)"
        self.rec, self.t = f"{OUT}/raw.{name}.bin", time.time()
        cmd = ["env", "GGML_CUDA_DISABLE_FUSION=1"] + M.command(setup, size, False, ncmoe=0)
        if record:
            cmd = ["env", f"LD_PRELOAD={os.environ['EXPERT_SO']}", f"EXPERT_REC={self.rec}"] + cmd
        self.p = M.start(cmd, f"{OUT}/server_{name}.log")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        M.R.stop(self.p)
        spent((time.time() - self.t) / 60)


def passes(path):
    b, i = open(path, "rb").read(), 0
    while i < len(b):
        magic, step, pas, n, nl = struct.unpack_from("5i", b, i)
        assert magic == 0x45585052, "broken file"
        i += 20
        a = np.frombuffer(b, np.int32, 4 * n, i).reshape(4, n)
        i += 16 * n
        lay = {}
        for _ in range(nl):
            il, rows, k = struct.unpack_from("3i", b, i)
            assert il not in lay
            lay[il] = np.frombuffer(b, np.uint8, rows * k, i + 12).reshape(rows, k)
            i += 12 + rows * k
        yield step, pas, a, lay


def convert(setup, size, name, batches, prefix=""):
    """batches: [(work, n, [prompts])] in the order they were sent, the first one is the warm-up. Writes one .npz per combination"""
    L, K, E = SHAPE[setup]
    per_slot = [[b for b, (_, _, ps) in enumerate(batches) if len(ps) > s] for s in range(16)]
    cur, seen, got = [-1] * 16, {}, {}
    for step, pas, (slot, pos, tok, outp), lay in passes(f"{OUT}/raw.{name}.bin"):
        if step == 0:  # llama.cpp's own two-token test pass while the server starts, before any request
            assert pas == 0 and slot.tolist() == [0, 0] and pos.tolist() == [0, 1] and tok.tolist() == [0, 0], "unexpected first pass"
            continue
        assert sorted(lay) == list(range(L)), "a layer is missing"
        keep, meta = [], []
        for i, (s, p, t) in enumerate(zip(slot.tolist(), pos.tolist(), tok.tolist())):
            if p == 0:
                cur[s] += 1
            b = per_slot[s][cur[s]]
            prompt = batches[b][2][s]
            if p < len(prompt):
                assert prompt[p] == t, "prompt token does not match the slot"
                seen[b, s] = seen.get((b, s), 0) + 1
            else:
                keep.append(i)
                meta.append((b, step, pas, s, p, len(prompt)))
        for il, x in lay.items():
            assert x.shape in ((len(slot), K), (int(outp.sum()), K)), "wrong number of choices"
            if K > 1:
                y = np.sort(x, 1)
                assert (y[:, 1:] != y[:, :-1]).all() and (not y.size or y.max() < E), "an expert twice or out of range"
        if not keep:
            continue
        rows = {}
        for il, x in lay.items():
            if len(x) == len(slot):
                rows[il] = x[keep]
            else:  # last layer: only tokens with an output
                assert outp[keep].all()
                rows[il] = x[(np.cumsum(outp) - 1)[keep]]
        assert len({m[0] for m in meta}) == 1, "two batches in one pass"
        got.setdefault(meta[0][0], []).append((np.array(meta), np.stack([rows[il] for il in range(L)], 1)))
    for b, (_, _, ps) in enumerate(batches):
        assert all(seen.get((b, s)) == len(p) for s, p in enumerate(ps)), "prompt not seen in full exactly once"
    files, combos = [], {}
    for b, (w, n, _) in enumerate(batches[1:], 1):
        combos.setdefault((w, n), []).append(b)
    for (w, n), bs in combos.items():
        f = {k: [] for k in ("experts", "batch", "step", "pass", "slot", "place", "token_index")}
        for j, b in enumerate(bs):
            m, x = np.concatenate([a for a, _ in got[b]]), np.concatenate([a for _, a in got[b]])
            st = m[:, 1] - m[:, 1].min()
            first = {}
            for s, t, p in zip(m[:, 3], st, m[:, 4]):
                first[s, t] = min(first.get((s, t), 1 << 30), p)
            place = m[:, 4] - np.array([first[s, t] for s, t in zip(m[:, 3], st)])
            assert place.max() <= max(size - 1, 0) and len({*zip(m[:, 3], st, place)}) == len(m), "places inside a step are wrong"
            for k, v in (("experts", x), ("batch", np.full(len(m), j)), ("step", st), ("pass", m[:, 2]), ("slot", m[:, 3]), ("place", place), ("token_index", m[:, 4] - m[:, 5])):
                f[k].append(v)
        f = {k: np.concatenate(v).astype({"step": np.uint16, "token_index": np.uint16}.get(k, np.uint8)) for k, v in f.items()}
        path = f"{OUT}/{prefix}{setup}_{w}_req{n}_size{size}.npz"
        np.savez_compressed(path, **f)
        files.append(path)
    return files


def schedule(setup, full=True):
    ps = json.load(open(PROMPTS[setup]))
    out = [("warmup", 2, [ps["code"]["tune"][0]] * 2)]
    for w, n in [(w, n) for w in WORK for n in REQS] if full else [("code", 4)]:
        i = sum(m * M.BATCHES[m] for m in M.REQS if m < n)
        out += [(w, n, ps[w]["tune"][i + j * n:i + (j + 1) * n]) for j in range(NB[n] if full else 1)]
    return out


def record(setup, size, full=True):
    name, sch = f"{setup}_size{size}" + ("" if full else "_small"), schedule(setup, full)
    t = time.time()
    with Server(setup, size, name):
        rows = [M.batch(p, 32 if w == "warmup" else M.GEN) for w, _, p in sch]
    files = convert(setup, size, name, sch, "" if full else "small_")
    drafted, acc = (sum(t.get(k, 0) for r in rows[1:] for t in r["timings"]) for k in ("draft_n", "draft_n_accepted"))
    placed = sum(int((np.load(f)["place"] > 0).sum()) for f in files)
    print(f"{name}: {len(files)} files, {sum(map(os.path.getsize, files)) / 1e6:.1f} MB; drafted tokens recorded {placed}, reported by the server {drafted}"
          f" (accepted {acc}); {time.time() - t:.0f} s; GPU minutes so far {spent():.1f}", flush=True)
    if placed != drafted:
        sys.exit(f"CHECK FAILED: drafted tokens recorded {placed}, reported by the server {drafted}")
    print(f"{name}: all checks passed", flush=True)
    return files


def check(setup):
    ps, res = json.load(open(PROMPTS[setup])), {}
    for rec in (False, True):
        with Server(setup, 0, f"{setup}_text2_{'rec' if rec else 'normal'}", rec):
            res[rec] = [requests.post(f"http://127.0.0.1:{M.PORT}/completion", timeout=600, json={"prompt": ps[w]["tune"][0], "n_predict": 256, "temperature": 0, "ignore_eos": True, "cache_prompt": False,
                                                                                              "return_tokens": True, "id_slot": 0}).json()["tokens"] for w in WORK]
    json.dump({str(k): v for k, v in res.items()}, open(f"{OUT}/raw.{setup}_text2_tokens.json", "w"))
    same = [a == b and len(a) == 256 for a, b in zip(res[False], res[True])]
    first = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None) for a, b in zip(res[False], res[True])]
    print(f"{setup}: text of 256 tokens the same with and without the recorder: {dict(zip(WORK, same))}; first difference at {first}", flush=True)
    if not all(same):
        sys.exit("CHECK FAILED: texts differ")


def show(path):
    """the reading example"""
    d = np.load(path)
    x = d["experts"]
    print(path, {k: (v.shape, str(v.dtype)) for k, v in d.items()})
    print("tokens, layers, experts per token:", x.shape, " tokens by place in the step:", np.bincount(d["place"]).tolist())
    E = 128 if x.shape[2] == 8 else 32
    key = d["batch"].astype(int) * 65536 + d["step"]
    new = [len(np.unique(x[key == s][:, il])) for s in np.unique(key)[:200] for il in (0, x.shape[1] // 2, x.shape[1] - 1)]
    print(f"different experts used per step and layer (first 200 steps, 3 layers): mean {np.mean(new):.1f} of {E}")


def sizes():
    """over 50 MB in total: only the counts per step, layer and expert are pushed"""
    fs = sorted(f for f in os.listdir(OUT) if f.endswith(".npz") and not f.startswith(("small_", "counts_")))
    total = sum(os.path.getsize(f"{OUT}/{f}") for f in fs) / 1e6
    print(f"{len(fs)} files, {total:.1f} MB")
    if total <= 50:
        open(f"{OUT}/push_list.txt", "w").write("".join(f"{OUT}/{f}\n" for f in fs))
        return
    names = []
    for f in fs:
        d = np.load(f"{OUT}/{f}")
        x, (L, K, E) = d["experts"], SHAPE[f.split("_")[0]]
        _, s = np.unique(d["batch"].astype(int) * 65536 + d["step"], return_inverse=True)
        c = np.zeros((s.max() + 1, L, E), np.uint8)
        np.add.at(c, (s[:, None, None], np.arange(L)[None, :, None], x), 1)
        key = np.unique(d["batch"].astype(int) * 65536 + d["step"])
        names.append(f"{OUT}/counts_{f}")
        np.savez_compressed(names[-1], counts=c, batch=(key // 65536).astype(np.uint8), step=(key % 65536).astype(np.uint16), tokens=np.bincount(s).astype(np.uint8))
    print(f"above 50 MB: counts only, {sum(map(os.path.getsize, names)) / 1e6:.1f} MB")
    open(f"{OUT}/push_list.txt", "w").write("".join(f"{f}\n" for f in names))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "full":
        for z in SIZES:
            record(sys.argv[2], z)
    elif c == "small":
        show(record(sys.argv[2], 4, False)[0])
    else:
        {"check": check, "show": show}[c](sys.argv[2]) if c != "sizes" else sizes()
