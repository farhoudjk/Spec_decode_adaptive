# Test 2: is our split the right one, and does it hold for a second model?

Written on 29 December 2026, before any run of this test. Rules do not change afterwards.

**Why.** Test 1 showed on 2 cores that CPU and GPU together compute one expert layer of gpt-oss-20b about 50% faster than the better of the two alone (16 requests, 3 drafts). Two questions are open: does this hold for a model with many small experts, and is it our way of splitting that helps, or would any split do?

**Two models.** Layer sizes and formats of gpt-oss-20b (32 experts, 13.2 MB each, MXFP4) and Qwen3-30B-A3B (128 experts, 2.7 MB each, Q4_K; the real file also has a few tensors in other formats). Weights are random. The experts that the tokens use were recorded on the A40 (first 12 layers, code, chat and QA). Loads with 2, 8 and 32 requests are put together from two recorded steps, because only 1, 4 and 16 requests were recorded.

**Five ways**, always on the same loads, in rotating order:

1. CPU alone
2. GPU alone: copy every used expert, then compute
3. **Balanced (ours):** the experts with the fewest tokens go to the CPU, and the border is where both sides should end together
4. **Fixed limit:** an expert goes to the CPU if it has so few tokens that computing it there costs less than a copy. The limit comes from the same measured costs and is the same for all loads. This is our simple version of the idea in earlier work that sends each expert to the cheaper side. It is not a reimplementation of any published system.
5. **Random choice:** as 3, but the experts for the CPU are picked at random

The costs behind 3, 4 and 5 are measured at the start of every run on loads that the test does not use.

**Runs.** 1, 2, 4, 8, 16 and 32 requests with 0, 1, 3 and 7 drafts, 180 loads each, three repetitions per model.

**Rules** (16 requests, 3 drafts; every repetition must hold):

- **A.** Qwen: balanced is at least 25% faster than the better of CPU alone and GPU alone.
- **B.** Both models: balanced is at least 15% faster than the fixed limit.
- **C.** Balanced is the fastest of the five ways in at least 40 of the 48 settings.

These rules hold for this machine (2 real cores). They say nothing about whole models. Test 1's rule still needs a machine with at least 8 real cores.

**What the cost model of test 1 predicts:** A about +78%, B about +41% (gpt-oss-20b) and +49% (Qwen). The costs for Qwen are scaled from gpt-oss-20b, not measured.
