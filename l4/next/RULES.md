# Tests 3b and 3c on the L4

The same as on the H100 slice, with the same pass marks: see `h100/next/RULES.md` on the branch `h100_test` (sections "Test 3b" and "Test 3c"; Qwen does not run here). Written on 30 December 2026, 0:30 Toronto time, before any run of these tests and before any result of `tune` or `full` of test 3. The two machines are judged separately.

**Change on 30 December 2026, 14:45, before any run:** the change at the end of `h100/next/RULES.md` (ways, sizes, `20b_18`, rule S2) holds here too.

**Repair on 31 December 2026, 13:45, before any run of `20b_6` here:** the cache of `20b_6` has 500 MiB instead of 400, because with fewer than 32 places the engine does not use it for larger steps. The reason and the results on the H100 slice are at the end of `h100/next/RULES.md` on `h100_test`. Rules and pass marks do not change.
