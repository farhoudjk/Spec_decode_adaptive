# Which experts the tokens use

A recording, for information only. No pass mark; it decides nothing about tests H, Q or S. Its speeds do not count (recording slows the server).
Scripts: `revision/expert_recorder.cpp` (recorder), `revision/expert_use.py` (runs, checks, reading example: `python3 revision/expert_use.py show <file.npz>`).

**Setup:** gpt-oss-20b, all experts on the GPU, part "tune" of test H's prompts; then Qwen3-30B-A3B if the 2-hour limit allows (part "tune" of
test Q's prompts). Greedy, 256 tokens per request, same llama-server binary and flags as tests H and Q. The recorder is a small library loaded
next to that binary, so no second build of llama.cpp was needed. It reads the tensor `ffn_moe_topk-<layer>`.

**Single kernels:** all servers of this recording ran with `GGML_CUDA_DISABLE_FUSION=1`. The speed tests ran without it, so the texts here can
differ from theirs. A first try without this variable was stopped, because the recorder changed 2 of 3 check texts (`run_log.txt`).

**Files:** one per combination, `<model>_<work>_req<requests>_size<tokens checked, 0 = no speculation>.npz`. 4 batches with 1 request, 2 with 4, 1 with 16.
`small_...npz` is the first test file. If the files are above 50 MB together, only `counts_...npz` are here and the full ones are in the raw archive.

Every row is one token that went through the large model in decoding:

| field | type | meaning |
|---|---|---|
| `experts` | uint8 [tokens, layers, k] | experts of the token in every layer, best first. gpt-oss-20b: 24 layers, 4 of 32. Qwen: 48 layers, 8 of 128 |
| `batch` | uint8 | number of the batch in this file |
| `step` | uint16 | llama_decode call, counted from the batch's first decoding step. The same number = checked in the same step |
| `pass` | uint8 | a step can be split into several passes (when requests have a different number of drafts); the pass inside the step |
| `slot` | uint8 | request inside the batch |
| `place` | uint8 | 0 = regular token, 1, 2, ... = drafted tokens |
| `token_index` | uint16 | position in the answer, 0 = first generated token |

- **Prompt processing is left out.** The first steps of a batch can also hold prompt tokens of other requests; those tokens are left out too.
- **Rejected drafts are included.** Accepted drafts of a step = `token_index` of the slot's next regular token - `token_index` of this one - 1.
- After a request has its 256 tokens the others go on, so the last steps of a batch can have fewer requests.
- The draft model is left out.

`counts_...npz`: `counts` uint8 [steps, layers, experts] = tokens sent to the expert; `batch`, `step`, `tokens` (tokens in the step).
