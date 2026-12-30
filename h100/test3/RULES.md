# Test 3 on the H100 slice: a whole model in a real server

The same test and the same rules as on the L4 (`l4/test3/RULES.md`), written on 29 December 2026 before any run on this machine. Differences: 6 virtual CPUs of an Intel Ice Lake machine (it is not known whether they are 6 real cores), and the prices of the balanced border come from this machine's test 2 (`h100/prices.py`) instead of the L4's.

Written on 29 December 2026, before any run of this test. The rules do not change afterwards.

**Correction for test 2.** The balanced split (experts with few tokens on the CPU, border where the slower side is fastest) is **not our idea**. Apex (arXiv 2610.23006) and HeteroMoE (arXiv 2611.40668) already use it. "Balanced (ours)" in test 2 only means the one in our program. The fixed limit in test 2 is not a copy of Apex.

**Question.** What does sharing the experts between CPU and GPU do to speculative decoding? Drafts lose when the CPU computes the experts, and win with copying only under load. In one layer, sharing let the same drafts pay at every load. Is this true for the whole model, in output tokens per second?

**Model and load.** gpt-oss-20b, native 4-bit, 12 of 24 expert layers in RAM. EAGLE-3 drafts (`nebius/EAGLE3-gpt-oss-20b`), 0, 1, 3 or 7 drafted tokens. 1, 4 and 16 requests, code, chat and QA, 256 greedy tokens. Prompts of the A40 test H. The part `tune` is only for tuning, `test0` and `test1` only for the result.

**Six ways**, one engine (llama.cpp a730967 with `engine.patch`), same threads:

| Name | What happens with the 12 layers |
|---|---|
| `gpu` | in GPU memory, for reference |
| `cpu` | the CPU computes them (own weight format, as in the paper) |
| `copy` | the engine's default: copy used experts from 32 tokens per step on, else CPU |
| `cache` | the engine's MoE cache, 800 MiB: missing experts are always copied |
| `share` | the same cache, but the CPU computes a fixed share of the missing experts (an option of the engine) |
| `balanced` | the same cache, but the balanced border decides which missing experts the CPU computes |

The patch does two things: it lets the cache work up to 128 tokens per step (the engine stops at 32), and it adds the balanced border behind a switch. `cache` and `share` use the engine's own rule for what to keep and what to give to the CPU.

`share` and `balanced` each have one free value (the share, and the CPU's price per token). Both are chosen on the `tune` part by the same score. The number of threads is chosen on `cpu`.

**Rules** (mean of code, chat and QA; both test parts together):

- **R1.** 16 requests: 3 drafts are slower than none with `cpu`, and at least 20% faster than none with `balanced`.
- **R2.** 1 request and 4 requests: 3 drafts are at least 5% faster than none with `balanced`, at each of the two loads.
- **R3.** 16 requests: the best size of `balanced` is at least 10% faster than the best of `cpu`, `copy` and `cache`.
- **R4.** 16 requests, 3 drafts: `balanced` is at least 5% faster than `share`.

R1 and R2 are the main question. R4 only says whether the better border matters in a whole model. The two machines are judged separately. Every failed rule is reported.

## Changes before any counted run (30 December 2026, 0:00 Toronto time)

Only a short trial and a timing check had run on the L4, nothing of `tune` or `full` on either machine. **The rules R1 to R4 and their pass marks stay as they are.**

1. **Engine fix.** The timing check showed that CPU and GPU did not work at the same time. gpt-oss experts have bias tensors, and `--n-cpu-moe` keeps them in RAM. So the GPU part of a layer went back to the CPU for each bias, waited there for all uploads, and the CPU's experts started only afterwards. The patch now puts a copy of these biases on the GPU (`LLAMA_MOE_CACHE_BIAS=0` turns it off). `cache`, `share` and `balanced` all get this fix; `cpu` and `copy` are the unchanged engine. With a tiny random gpt-oss model and a simulated device, the tokens are the same with and without it.
2. **Slow phases.** On the L4, some loads of the trial were 1.5 to 4 times slower than in a repeat, for an unknown reason. So `full` now runs everything twice, in another order and hours apart. Of the two runs of the same load the faster one counts, for all ways alike. The report shows how much the two differ.
3. **Tuning.** `balanced` gets a fourth value (2.2 times the measured price per token), so that `share` and `balanced` both have four.
4. The long runs start only if a check on the real GPU shows that the CPU part now runs while the GPU works (`diag.py` says GO). The check compares only the old and the new engine.
