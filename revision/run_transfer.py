"""CPU-to-GPU speed for gpt-oss-20b experts on this pod. python3 revision/run_transfer.py -> results_revision/offload/transfer.json
One expert is packed in one block: bf16 49.8 MB, 4-bit (the checkpoint's own MXFP4 blocks + scales + biases) 13.2 MB."""
import json
import os
import threading
import time

import torch

B = 17280  # biases, bf16
SIZE = {"bf16": (5760 + 2880) * 2880 * 2 + B, "4-bit": (5760 + 2880) * 90 * 17 + B}
COUNTS, REPS, POOL = (1, 2, 4, 8, 16, 32), 15, 48


def nodes():
    root = "/sys/devices/system/node"
    for d in sorted(x for x in os.listdir(root) if x.startswith("node") and x[4:].isdigit()):
        cpus = set()
        for part in open(f"{root}/{d}/cpulist").read().strip().split(","):
            a, _, b = part.partition("-"); cpus |= set(range(int(a), int(b or a) + 1))
        yield d, cpus & os.sched_getaffinity(0)


def bench(pool, dst, stream, x, rng):
    ms = []
    for r in range(REPS + 1):
        idx = rng.sample(range(POOL), x)
        stream.synchronize(); t = time.perf_counter()
        with torch.cuda.stream(stream):
            for k, i in enumerate(idx):
                dst[k].copy_(pool[i], non_blocking=True)
        stream.synchronize()
        if r:
            ms.append(1e3 * (time.perf_counter() - t))
    return sorted(ms)[len(ms) // 2]


def main():
    import random
    rng, out, all_cpus = random.Random(0), {"bytes": SIZE, "rows": []}, os.sched_getaffinity(0)
    stream, work = torch.cuda.Stream(), torch.cuda.Stream()
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for node, cpus in nodes():
        if not cpus:
            continue
        os.sched_setaffinity(0, cpus)
        for name, size in SIZE.items():
            dst = torch.empty(max(COUNTS), size, dtype=torch.uint8, device="cuda")
            plain = torch.ones(POOL, size, dtype=torch.uint8)  # touched, so real pages on this node
            pinned = plain.pin_memory()
            for busy in (False, True):
                stop = threading.Event()

                def load():
                    with torch.cuda.stream(work):
                        while not stop.is_set():
                            for _ in range(4):
                                a @ a
                            work.synchronize()
                th = threading.Thread(target=load)
                if busy:
                    th.start(); time.sleep(.2)
                for mem, pool in (("pinned", pinned),) + ((("pageable", plain),) if not busy else ()):
                    ms = {x: bench(pool, dst, stream, x, rng) for x in COUNTS}
                    out["rows"].append({"node": node, "format": name, "memory": mem, "gpu_busy": busy, "ms": ms})
                    print(f"{node} {name:5s} {mem:8s} GPU {'busy' if busy else 'idle'}: " + "  ".join(
                        f"{x}: {t:.2f} ms" for x, t in ms.items()) + f"   | 32 at once: {32 * size / ms[32] / 1e6:.1f} GB/s, {ms[32] / 32:.2f} ms each", flush=True)
                if busy:
                    stop.set(); th.join()
            del dst, plain, pinned
        os.sched_setaffinity(0, all_cpus)
    os.makedirs("results_revision/offload", exist_ok=True)
    json.dump(out, open("results_revision/offload/transfer.json", "w"), indent=1)


main()
