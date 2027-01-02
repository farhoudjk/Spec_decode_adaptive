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


## Repair of test 3b (31 December 2026, 13:45 Toronto time), after the results of `20b_24` and `20b_6` on the H100 slice were known

**1. The cache of `20b_6` was too small, my mistake.** It got 400 MiB, a sixth of its experts, which is fewer than 32 places. A step with 8 or more tokens can use all 32 experts of a layer. The engine does not use the cache at all for such a step when the cache has fewer than 32 places, and the CPU computes the layer. The log shows it: no line for larger steps ("ubatch > 8"), and `share` and `balanced` run at the same speed there. So with 4 requests and drafts, and with 16 requests, `share` and `balanced` were not tested. All other settings have enough places.

- The setting now has 500 MiB (at least 34 places). This is a fifth of its experts and not a sixth.
- All its ways and sizes run again. The old runs are kept in `h100/results/20b_6_cache_400`. There rule S failed (`balanced` -18%, needed +10%), and this stays on record.
- The rules S and S2 and their pass marks do not change.

**2. The H100 slice ran the older plan** for `20b_24`, `20b_6` and `20b_12`: without the way `cache`, without 7 drafts, and without the setting `20b_18`. The queue had opened the older file. The missing runs are added now, hours after the others. S2 is judged only when they are complete. S for `20b_24` was complete before (`balanced` +16%, pass) and does not need them.

## Test 6: one curve for drafts and users (31 December 2026, 14:15 Toronto time, before any run of it)

**What the finished runs show** (test 3 on both machines, half of the expert layers in RAM; found after the runs, so it is an observation and not a test): the time of a step depends almost only on how many tokens it holds. It hardly matters whether these are drafts of few users or single tokens of many users. H100 slice, 16 tokens per step, 4 users with 3 drafts against 16 users without: CPU 246 and 249 ms, cache 181 and 189 ms, balanced 122 and 125 ms. For dense models such a rule is known (TurboSpec, arXiv 2406.14066). For MoE models, recent papers say that the number of tokens is not enough, because the choice of experts matters too (SpecFit, arXiv 2610.15417).

**Why it matters.** If it holds, runs **without any drafts** at several loads tell how many drafts to use at every load, for every way of sharing the work.

New settings, gpt-oss-20b, 12 of 24 expert layers in RAM, values of test 3, everything twice as before:

| Setting | What |
|---|---|
| `20b_curve` | no drafts, 1, 2, 4, 8 and 16 users, all six ways |
| `20b_big` | no drafts, 64 and 128 users (code, chat and QA mixed), all six ways |
| `20b_drafts` | 2 and 5 drafts, 1, 4 and 16 users, all six ways |
| `20b_cache2`, `20b_cache4` | GPU cache of 1600 and 3200 MiB instead of 800; `cache`, `share`, `balanced`; 0, 3 and 7 drafts |
| `20b_3cpu` | 3 instead of 6 CPUs; share and price tuned again; `cpu`, `copy`, `cache`, `share`, `balanced`; 0 and 3 drafts |

Rules, judged by `h100/next/law.py` (written and tried on made-up data before the runs). "The five ways" are all but `gpu`, because there the draft model itself is a visible part of a step.

- **L1, the law.** Steps with 2, 8, 64 and 128 tokens, from drafts (test 3) and from users (new runs), five ways, 25 pairs: the median difference of the step times is at most 10%, and at least 23 pairs differ by at most 20%.
- **L2, prediction.** The speed with 2 and 5 drafts is predicted from the runs without drafts and the acceptance of test 3 (30 cases): median error at most 10%.
- **L3, choosing.** The best of 0, 1, 2, 3, 5 and 7 drafts is chosen with the same prediction (five ways, three loads): on average at most 5% slower than the really best number, and at most half of the loss of always using 3 drafts.
- **P, stored predictions.** `predictions_2_and_5_drafts.json` holds the speed with 2 and 5 drafts, computed from test 3 between the measured lengths, for both machines: mean error at most 5%.
- **D, flat top.** 2 or 5 drafts are more than 5% faster than the best of 0, 1, 3 and 7 in at most 1 of 15 cases.
- **K, larger cache.** For each of the two sizes: the best of `balanced` is at least 10% faster than the best of `cache` (same size), `cpu` and `copy`, averaged over 1, 4 and 16 users.
- **H, weaker CPU.** The same with 3 CPUs, against `cpu`, `copy` and `cache` with 3 CPUs.

L1 to L3 are the main question. L1 is also computed for Qwen from test 4 (4 users with 3 drafts against 16 users, and 1 user with 3 drafts against 4 users): the same marks as far as they apply (median at most 10%). Every failed rule is reported.

**Order on the H100 slice:** `20b_curve`, `20b_drafts`, `20b_big`, then the repairs of test 3b, then Qwen (test 4, only if its smoke test looks right: all 12 lines there and at least half of the first tokens equal), then the caches and the weaker CPU. About 50 hours, my estimate.

## Rule F: a formula for the step time (1 January 2027, 20:05, before any result of `20b_curve`, `20b_drafts` or `20b_big` on either machine was known)

A step with N tokens (users x step size) that use E(N) different experts per layer takes: with everything in GPU memory g0 + g1 E + g2 N + g3 (drafts); every layer on the CPU adds c0 + c1 E + c2 N; every layer that is copied to the GPU adds s E (from 32 tokens on). The form was chosen after looking at the A40 data and at test 3, so those are no test of it. The numbers are fitted on test 3 of each machine only. E(N) was recorded on the A40.

The predicted step times for the new runs are in `formula_predictions_*.json` and do not change any more: no drafts with 2, 8, 64 and 128 users, and 2 and 5 drafts with 1, 4 and 16 users.

- **F, for `cpu` (10 cases) and for `copy` (4 cases with 32 or more tokens), per machine:** the mean error is at most 10% and the largest at most 25%. `gpu` is reported without a pass mark, because the formula is known to be less exact there.
- Judged by `formula.py judge`.
