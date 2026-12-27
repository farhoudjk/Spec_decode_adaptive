"""CPU checks (no GPU, no SGLang): python3 revision/tests/test_cpu.py"""
import contextlib, json, os, sys, tempfile, types
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "hooks")]
import analyze, models, rev_bench, rev_trace

for m, e in [(1, 4), (4, 16), (8, 32), (256, 12)]:
    ids = rev_bench.forced_ids(m, e, 4, 32)
    assert all(len(set(row)) == 4 for row in ids) and len({x for row in ids for x in row}) == e

for m, e in [(8, 8), (32, 32), (512, 12)]:
    ids = rev_bench.forced_ids(m, e, 4, 32, skew=True)
    assert all(len(set(row)) == 4 for row in ids) and len({x for row in ids for x in row}) == e

# fake CUDA and SGLang objects
class Event:
    def __init__(self, enable_timing=False): pass
    def record(self): pass
    def query(self): return True
    def synchronize(self): pass
    def elapsed_time(self, other): return 1.5
torch.cuda.Event = Event
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.get_device_name = lambda *a: "fake"
real_empty = torch.empty
torch.empty = lambda *a, **k: real_empty(*a, **{x: y for x, y in k.items() if x != "pin_memory"})

tmp = tempfile.mkdtemp()
os.environ["REV_TRACE_OUT"] = f"{tmp}/D1_W2_B8_rate1.jsonl"
topk = torch.tensor([[[0, 1], [2, 2]], [[1, 3], [-1, 2]]])
mode = types.SimpleNamespace(name="TARGET_VERIFY", is_target_verify=lambda: True)

class ModelRunner:
    is_draft_worker = False
    def forward(self, batch):
        return types.SimpleNamespace(routed_experts_output=types.SimpleNamespace(topk=topk))

module = types.SimpleNamespace(ModelRunner=ModelRunner)
rev_trace.install(module)
module.ModelRunner().forward(types.SimpleNamespace(input_ids=torch.zeros(2), batch_size=1, forward_mode=mode))
torch.cuda.is_current_stream_capturing = lambda: True  # nothing may be recorded during graph capture
module.ModelRunner().forward(types.SimpleNamespace(input_ids=torch.zeros(9), batch_size=1, forward_mode=mode))
torch.cuda.is_current_stream_capturing = lambda: False
rec = json.loads(open(f"{os.environ['REV_TRACE_OUT']}.{os.getpid()}").read())
assert rec["experts_per_layer"] == [3, 1] and rec["tokens"] == 2 and rec["gpu_ms"] == 1.5, rec
assert len(analyze.load_verify(tmp)) == 1

# bench hook with a fake MoE block
class Block:
    layer_id, hidden_size, top_k = 12, 8, 4
    router = types.SimpleNamespace(weight=torch.zeros(32, 8))
    seen = []
    def topk(self, x, logits): return logits.topk(4).indices
    def experts(self, x, ids): Block.seen.append((ids.shape[0], ids.unique().numel()))
    def forward_normal(self, h): return h

rev_bench.install(types.SimpleNamespace(GptOssSparseMoeBlock=Block))
os.environ.update(REV_BENCH_OUT=f"{tmp}/b.json", REV_BENCH_TRIGGER=f"{tmp}/go")
open(f"{tmp}/go", "w").close()
Block().forward_normal(torch.zeros(1, 8))
rows = json.load(open(f"{tmp}/b.json"))["rows"]
assert sorted(set(Block.seen)) == sorted({(r["tokens"], r["experts"]) for r in rows}), "forced routing wrong"

# gate 1 recovers a planted slope
slope = 1.3 * models.bandwidth_ms_per_expert()
json.dump({"gpu": "fake", "rows": [{"tokens": 32, "experts": e, "ms_p50": 0.1 + slope * e} for e in (4, 8, 16, 32)]},
          open(f"{tmp}/g.json", "w"))
assert abs(analyze.gate1(f"{tmp}/g.json")[32] - 1.3) < 1e-6

# gate 2 recovers a planted tree-size effect
rng, cells = np.random.default_rng(0), {}
for load in [("8", "1"), ("16", "1"), ("32", "2")]:
    for tree in (3, 7, 13, 16):
        t = np.full(200, float(tree)); m = t * rng.integers(1, int(load[0]) + 1, 200)
        e = models._sat([np.log(0.2), 0.8, -0.3], m, t)
        cells[load, tree] = dict(load=load, m=m, t=t, e=e, ms=5 + 0.02 * m + 0.4 * e)
res = analyze.gate2(cells)
assert res["E: tokens + tree"] < 0.5 < res["E: tokens only"], res
assert res["T: tokens + predicted E"] < res["T: tokens"]
print("ALL CPU CHECKS PASSED")
