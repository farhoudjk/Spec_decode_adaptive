# Tests 3b and 3c on the L4

The same as on the H100 slice, with the same pass marks: see `h100/next/RULES.md` on the branch `h100_test` (sections "Test 3b" and "Test 3c"; Qwen does not run here). Written on 30 December 2026, 0:30 Toronto time, before any run of these tests and before any result of `tune` or `full` of test 3. The two machines are judged separately.

**Change on 30 December 2026, 14:45, before any run:** the change at the end of `h100/next/RULES.md` (ways, sizes, `20b_18`, rule S2) holds here too.

**Repair on 31 December 2026, 13:45, before any run of `20b_6` here:** the cache of `20b_6` has 500 MiB instead of 400, because with fewer than 32 places the engine does not use it for larger steps. The reason and the results on the H100 slice are at the end of `h100/next/RULES.md` on `h100_test`. Rules and pass marks do not change.

**Test 6 on 31 December 2026, 14:15, before any run:** `20b_curve`, `20b_drafts` and `20b_big` run here too, after test 3b. Rules L1, L2, L3, P and D with the same pass marks: section "Test 6" of `h100/next/RULES.md`. Judged by `law.py` with `L4`.

**More on 31 December 2026, 15:15, before any run of these here:** the same list as on the H100 slice, on Farhoud's wish. New here: `20b_cache2`, `20b_cache4` (rule K), `20b_3cpu` (rule H; here one of the two real cores instead of 3 of 6) and `qwen` (test 4, rules Q1 to Q4, and L1 for Qwen), all with the pass marks of `h100/next/RULES.md`. Qwen's prices come from test 2 on this machine. The earlier line "Qwen does not run here" no longer holds.

**New order,** because this machine may end on 7 January: `20b_curve`, `20b_drafts`, `20b_big`, `20b_24`, `20b_6`, Qwen, the larger caches, `20b_18`, `20b_12`, `20b_3cpu`. `20b_24` was running and goes on later; its finished runs are kept, so its runs lie further apart in time.

**1 January 2027, 9:15.** The older list of 30 December ran here until 8:36 (`20b_32users`, `20b_12`, `20b_24`, `20b_6`, without the way `cache` and without 7 drafts). What changes, after these results were known:

- **`20b_6` ran with the cache of 400 MiB**, which is too small (see `h100/next/RULES.md`). Rule S failed there (`balanced` -33%, needed +10%), and this stays on record in `l4/results/20b_6_cache_400`. It runs again with 500 MiB.
- **`20b_24` stopped with a crash** in its second pass: the server ended during a run. The reason is not known; all experts in RAM need most of the 15 GB here. After one pass of four, rule S stands at `balanced` +4% (not final). One run with the CPU takes up to 53 minutes, so this test moves to the end of the list, with `20b_18` before it.
- New order: `20b_curve`, `20b_drafts`, `20b_big`, Qwen, `20b_6`, larger caches, `20b_12` (missing runs), `20b_3cpu`, `20b_18`, `20b_24`. A test that crashes starts once more by itself.
- Rules and pass marks do not change.

## Rule F: a formula for the step time (1 January 2027, 20:05, before any result of `20b_curve`, `20b_drafts` or `20b_big` on either machine was known)

A step with N tokens (users x step size) that use E(N) different experts per layer takes: with everything in GPU memory g0 + g1 E + g2 N + g3 (drafts); every layer on the CPU adds c0 + c1 E + c2 N; every layer that is copied to the GPU adds s E (from 32 tokens on). The form was chosen after looking at the A40 data and at test 3, so those are no test of it. The numbers are fitted on test 3 of each machine only. E(N) was recorded on the A40.

The predicted step times for the new runs are in `formula_predictions_*.json` and do not change any more: no drafts with 2, 8, 64 and 128 users, and 2 and 5 drafts with 1, 4 and 16 users.

- **F, for `cpu` (10 cases) and for `copy` (4 cases with 32 or more tokens), per machine:** the mean error is at most 10% and the largest at most 25%. `gpu` is reported without a pass mark, because the formula is known to be less exact there.
- Judged by `formula.py judge`.
