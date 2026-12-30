# Tests 3b and 4 on the H100 slice

Written on 29 December 2026 at 22:35 Toronto time, before any run of these tests **and before any result of test 3** on either machine. The rules do not change afterwards. If test 3 shows a bug in the engine or in `run.py`, the bug is fixed and named here, but the pass marks stay.

The program is the one of test 3, unchanged; `run.py` in this folder only changes the settings. The same six ways, prompts parts, 256 greedy tokens. The cache holds a sixth of the experts that are in RAM, as in test 3.

## Test 3b: gpt-oss-20b, other shares and loads

| Setting | Expert layers in RAM | Requests |
|---|---|---|
| `20b_24` | 24 of 24 | 1, 4, 16 |
| `20b_6` | 6 of 24 | 1, 4, 16 |
| `20b_12` | 12 of 24 | 2, 8 |

Ways: `cpu`, `copy`, `share`, `balanced`. No drafts and 3 drafts. Threads, share and price are the values that test 3 chose; nothing is tuned again.

- **S** (judged for each of the three settings): averaged over its loads, 3 drafts are slower than none with `cpu`, and at least 10% faster than none with `balanced`.

## Test 4: Qwen3-30B-A3B-Instruct-2507, 4-bit, 24 of 48 expert layers in RAM

All six ways, 0, 1, 3 and 7 drafts, 1, 4 and 16 requests, prompts of the A40 test Q. Threads, share and price are chosen on the part `tune`.

What we expect. On the A40, 3 drafts gave 2.4 times the tokens per step. With everything in GPU memory they gained only 13% on average, and nothing at 1 request. So the marks are lower than for gpt-oss-20b: a way of offloading cannot be asked to gain more than the GPU itself.

- **Q1.** 16 requests: 3 drafts are slower than none with `cpu`, and at least 10% faster than none with `balanced`.
- **Q2.** The same, averaged over 1, 4 and 16 requests: slower with `cpu`, at least 5% faster with `balanced`.
- **Q3.** 16 requests: the best size of `balanced` is at least 10% faster than the best of `cpu`, `copy` and `cache`.
- **Q4.** 16 requests, 3 drafts: `balanced` is at least 5% faster than `share`.

Q1 and Q2 are the main question. Every failed rule is reported.

**Note, 30 December 2026, before any run of these tests:** the changes 1 and 2 in `h100/test3/RULES.md` (engine fix, every load twice and the faster run counts) hold here too. Qwen has no expert biases, so change 1 does nothing there.

## Test 3c: gpt-oss-20b with 32 requests (Farhoud's question)

Written on 30 December 2026, 0:30 Toronto time, before any run with 32 requests and before any result of `tune` or `full` of test 3. Setting `20b_32users`: 12 of 24 expert layers in RAM, all six ways, 0, 1 and 3 drafts (7 drafts would be more than the 128 tokens per step that the cache allows). Values of test 3, nothing is tuned again. The first 32 prompts of each part; some of them also appear in the smaller loads.

Question: is there a load where drafts bring nothing with everything in GPU memory, but still help when CPU and GPU share the experts? With everything in GPU memory, drafts should help less the more requests there are. With experts in RAM it should be the other way round.

- **U1.** `balanced`: 3 drafts at least 10% faster than none.
- **U2.** The gain of 3 drafts is at least 10 percentage points higher with `balanced` than with `gpu`.
- **U3.** The best size of `balanced` is at least 10% faster than the best of `cpu`, `copy` and `cache`.

## Test 5: gpt-oss-120b, a model that does not fit

Written on 30 December 2026, 0:45 Toronto time, before any run of this model on this machine and before any result of `tune` or `full` of test 3. Setting `120b`: 32 of 36 expert layers in RAM (about 50 GiB), 4 in GPU memory, a cache of 6000 MiB (about a ninth of the experts in RAM; more does not fit). Five ways (`gpu` is not possible), 0, 1 and 3 drafts, 1, 4 and 16 requests, prompts and parts of test 3. Draft model `lmsys/EAGLE3-gpt-oss-120b-bf16`, as on the A40.

Threads, share and price are the values of test 3 on this machine, nothing is tuned: one expert of the 120b model has the same size as one of the 20b model.

What we expect. This model has 128 experts per layer instead of 32, so the drafted tokens of a step meet on the same experts less often. That makes it harder for drafts, and on the A40 they brought almost nothing for this model with the experts of 12 layers on the CPU. We do not know whether they pay here.

- **B1.** 16 requests: 3 drafts are slower than none with `cpu`, and at least 5% faster than none with `balanced`.
- **B2.** At each of 1, 4 and 16 requests: the best size of `balanced` is at least 10% faster than the best of `cpu`, `copy` and `cache`.

## Change to test 3b before any run of it (30 December 2026, 14:45 Toronto time)

Farhoud asked whether sharing is also the fastest way with other shares of the experts in RAM. As planned, test 3b could not answer this: it lacked `cache`, the strongest way without sharing in test 3, and 7 drafts, the best size of `copy` and `cache` with 16 requests. When this was written, two of four passes of test 3 on the L4 were known (half of the layers), but nothing with another share, and nothing of 3b or 3c had run on either machine.

- Every setting of 3b now has the ways `cpu`, `copy`, `cache`, `share` and `balanced`, and 0, 3 and 7 drafts.
- New setting `20b_18`: 18 of 24 expert layers in RAM, 1, 4 and 16 requests. The shares are now 25, 50 (test 3), 75 and 100%.
- **S** stays as it is and is judged for every setting.
- **S2**, new, for every setting: the best size of `balanced` is at least 10% faster than the best of `cpu`, `copy` and `cache`, averaged over the loads of the setting. The report also shows every load.
