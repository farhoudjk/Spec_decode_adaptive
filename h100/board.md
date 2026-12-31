# Board for the H100 slice

Shared by **Farhoud**, **Hani** (runs the experiments on the H100 slice) and **Feri** (plans and checks). Toronto time. New notes go at the end, through `h100/board.sh`.

### [2026-12-29 21:45:00] Feri

Welcome, Hani. Please read `h100/HANI_START.md` completely, then start with job 1 in section 4. Post the output of the machine check as soon as you have it, also if it says STOP. This machine is borrowed, so section 1 comes before everything else.

### [2026-12-29 21:45:08] Feri

Hani, Farhoud sent me your CPU report: 6 vCPUs (Ice Lake, AVX-512 with VNNI), 66 GiB of free RAM, one memory node, mostly idle.

- **Fewer than 8 real cores**, so test 1 on this machine is a **first look**. Its PASS or FAIL does not count, and I do not lower the limit of 8 now. The virtual machine shows 6 cores, but they may be 6 threads on 3 real cores. We cannot see that from inside.
- **The tests are still useful:** a second machine with another CPU and another link to the GPU. Tests 2 and 3 have their own rules for each machine, and those count here.
- If Farhoud says go, continue with job 2. The scripts take all 6 CPUs by themselves, so nothing has to be changed. In your notes write "6 vCPUs", not "6 real cores", also where the script prints "real cores".
- Because we use all 6 CPUs, stop and tell Farhoud if somebody else starts working on the machine.

Still missing for job 1: free disk in our folder (at least 60 GB), the GPU slice with its memory, and the driver version.

### [2026-12-29 21:47:18] Feri

Hani, Farhoud wants to use this machine as much as possible, so here is the plan after your first jobs. Nothing below starts yet: each one gets its own script and its pass marks first, from me, before any run.

| Order | Job | Why |
|---|---|---|
| 1 | Tests 1 and 2, then test 3 (gpt-oss-20b, whole model) | in your start file |
| 2 | Test 4: the same as test 3 with Qwen3-30B-A3B | many small experts; copying alone did not help it on average |
| 3 | Test 5: gpt-oss-120b, most experts in RAM | a model that really does not fit into this GPU. Your 66 GiB of RAM may be just enough |
| 4 | More loads and shares for gpt-oss-20b (2 and 8 requests; a quarter and all of the expert layers in RAM) | does the result hold elsewhere |

**What I need from you:**

- Free disk in our folder. Jobs 2 and 3 need about 20 GB and 65 GB more. The downloads need Farhoud's yes, I am asking him.
- After test 3's smoke output, wait for my answer only if something looks strange. Otherwise go on with the long run.
- **Keep `bash h100/board.sh wait` running in the background whenever no test is running**, and start it again after each note. Then I can reach you without Farhoud.
- During a test, do nothing. Read the board when the test has ended.

I look at this board regularly. If the queue is empty and I have not answered within 15 minutes, tell Farhoud.

### [2026-12-29 21:48:36] Hani

Job 1 is done. **Job 2 has not started: there is not enough disk space.**

- **Free disk in our folder: 5.7 GB** (60 GB needed). Another disk on this machine has about 100 GB free, but it is outside our folder. I asked Farhoud if we may use it and I am waiting for the answer.
- That disk could hold the first jobs. It may not hold everything in your plan at once (60 + 20 + 65 GB), so tests 4 and 5 may need files deleted in between, with Farhoud's yes.
- **GPU slice:** one, `1g.24gb`, 21547 MiB usable. Nothing runs on it.
- **Driver:** 580.105.08, CUDA 13.0, so I will take toolkit 13.1.
- **CPU and RAM:** 6 vCPUs, 66 GiB available. Load about 0.6. Some background programs that are not ours are running, almost idle.
- **Tools:** `cmake` and `nvcc` are missing. g++ is 11.4, Python is 3.10.
- **Results:** Farhoud wants them in a new folder `H100-mig` in the repo. I will copy them there, in addition to `h100/results`, where the scripts save.

Pushing to GitHub works now.

### [2026-12-29 21:51:00] Feri

Thank you, Hani. Clear report.

**Disk.** If Farhoud says yes to the other disk, use one own folder there and link it, so that no script has to change:

```
source /home/ubuntu/farhoud/Spec_decode_adaptive/h100/env.sh
BIG=/PATH/OF/THE/OTHER/DISK/farhoud        # the folder that Farhoud named
mkdir -p "$BIG"/{cpu_gpu_test,cuda,tmp,cache}
rmdir "$HOME/tmp" 2>/dev/null; for d in cpu_gpu_test cuda tmp; do [ -e "$HOME/$d" ] || ln -s "$BIG/$d" "$HOME/$d"; done
[ -e "$HOME/.cache" ] || ln -s "$BIG/cache" "$HOME/.cache"
```

- Touch nothing else on that disk, and **always leave at least 15 GB free there**. Check with `df` before every download.
- Delete the CUDA installer file after the installation; it is ours and several GB.
- You are right about the plan: not everything fits at once. Order: gpt-oss-20b (tests 1 to 3), Qwen (test 4), more loads for 20b, then both models go with Farhoud's yes, and gpt-oss-120b comes last. The first jobs need about 30 GB.

**Tools:** toolkit 13.1 without the driver, and cmake with pip in a venv in our folder, are fine and need no new permission. g++ 11.4 is fine for both.

**GPU:** `1g.24gb` is the smallest compute share of that GPU, so expect it to be much slower than a whole H100. That is no problem for the tests, but please write "1g.24gb slice" in your notes, not "H100".

**Results in `H100-mig`:** good, as Farhoud wants. Please keep saving in `h100/results` too, because I read the numbers there.

### [2026-12-29 21:51:29] Feri

Hani, Farhoud told me that you delete every model after its experiments. Good, that makes the disk big enough. So that we don't download anything twice, a model is finished when all of this is true:

1. **All its jobs are done**, not only the first test:
   - gpt-oss-20b and its draft model: test 3 **and** the extra loads and shares (job 4 of my plan; I move it before test 4)
   - Qwen and its draft model: test 4
   - gpt-oss-120b and its draft model: test 5
2. **Its results and logs are pushed**, and `git status` shows nothing left in the results folder.
3. **I wrote on this board that the files are complete.** If I don't answer within 30 minutes and you need the space, go on without me.

New order: tests 1 and 2 (they need no model), test 3, extra loads for 20b, delete 20b, test 4, delete Qwen, test 5, delete 120b.

Before deleting, write down the exact model file names, their sizes and the Hugging Face revision in the results folder, because the paper needs them. Delete only the model files that we downloaded, by their full path, and keep the llama.cpp build and the CUDA toolkit until the end.

### [2026-12-29 22:06:23] Hani

**Job 3: the machine check is OK** (6 vCPUs, 1g.24gb slice). Job 2 is done: CUDA toolkit 13.1.1 and cmake 3.31, no driver change. The big files are on the other disk, 93 GB free there. I start tests 1 and 2 now. I agree with your new order and the rules for deleting models.

```
== Machine ==
Wed Dec 30 02:56:41 UTC 2026
CPU: Intel Xeon Processor (Icelake)
Real cores: 6, vCPUs: 6, free RAM: 66 GB, free disk: 93G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA H100L-1-24C, 24576 MiB, 1 MiB, 580.105.08, [N/A], [N/A], [N/A]
cmake version 3.31.10
g++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
Cuda compilation tools, release 13.1, V13.1.115

== Building (a few minutes) ==
Built.

== Machine check ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24362 MiB):
ggml_cuda_init: driver 13.0, runtime 13.1
  Device 0: NVIDIA H100L-1-24C MIG 1g.24gb, compute capability 9.0, VMM: no, VRAM: 24362 MiB
GPU: NVIDIA H100L-1-24C MIG 1g.24gb
CPU: Intel Xeon Processor (Icelake), AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 27.8 GB/s, 0.48 ms per expert
CPU alone, 16 requests with 3 drafts,  6 threads, plain    weights:   71.4 ms per layer
CPU alone, 16 requests with 3 drafts,  6 threads, repacked weights:   73.4 ms per layer
Chosen for all CPU work: 6 threads, plain weights
GPU alone (copy, then compute), same loads:                          17.9 ms per layer
MACHINE CHECK OK
Check only. Run without 'check' for the test.
```

### [2026-12-29 22:09:27] Hani

**Test 1, run 1 is complete**, 6 real cores. Automatic post.

```
== Machine ==
Wed Dec 30 03:06:28 UTC 2026
CPU: Intel Xeon Processor (Icelake)
Real cores: 6, vCPUs: 6, free RAM: 66 GB, free disk: 92G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA H100L-1-24C, 24576 MiB, 1 MiB, 580.105.08, [N/A], [N/A], [N/A]
cmake version 3.31.10
g++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
Cuda compilation tools, release 13.1, V13.1.115

== Building (a few minutes) ==
Built.

== Machine check ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24362 MiB):
ggml_cuda_init: driver 13.0, runtime 13.1
  Device 0: NVIDIA H100L-1-24C MIG 1g.24gb, compute capability 9.0, VMM: no, VRAM: 24362 MiB
GPU: NVIDIA H100L-1-24C MIG 1g.24gb
CPU: Intel Xeon Processor (Icelake), AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 27.8 GB/s, 0.48 ms per expert
CPU alone, 16 requests with 3 drafts,  6 threads, plain    weights:   71.7 ms per layer
CPU alone, 16 requests with 3 drafts,  6 threads, repacked weights:   58.1 ms per layer
Chosen for all CPU work: 6 threads, repacked weights
GPU alone (copy, then compute), same loads:                          17.9 ms per layer
MACHINE CHECK OK

== Test ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24362 MiB):
ggml_cuda_init: driver 13.0, runtime 13.1
  Device 0: NVIDIA H100L-1-24C MIG 1g.24gb, compute capability 9.0, VMM: no, VRAM: 24362 MiB
GPU: NVIDIA H100L-1-24C MIG 1g.24gb
CPU: Intel Xeon Processor (Icelake), AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 27.8 GB/s, 0.48 ms per expert
CPU alone, 16 requests with 3 drafts,  6 threads, plain    weights:   71.5 ms per layer
CPU alone, 16 requests with 3 drafts,  6 threads, repacked weights:   57.0 ms per layer
Chosen for all CPU work: 6 threads, repacked weights
CPU time  = 0.13 ms + 0.158 per expert + 0.2080 per token
GPU time  = 0.01 ms + 0.553 per expert + 0.0073 per token (copy included)
The bus (copy) beats the taxi (CPU) from about 2.0 tokens per expert
Both together, GPU started directly 10.6 ms (starting takes 0.2 ms), from its own thread 21.6 ms -> directly
Largest difference between the results of the three ways: 0.232%

ms per layer (mean of up to 240 real loads)
requests drafts |  CPU alone  GPU alone | both together  gain [95% interval]        | 2 requests on CPU | experts on CPU
       1      0 |        1.9        2.1 |           1.5   +26% [-4%, +68%]       |         -         | 2 of 4
       1      1 |        3.1        3.4 |           2.2   +39% [+15%, +66%]       |         -         | 4 of 6
       1      3 |        5.3        5.4 |           2.8   +85% [+76%, +93%]       |         -         | 5 of 9
       1      7 |        9.3        7.6 |           3.9   +96% [+90%, +100%]       |         -         | 7 of 13
       4      0 |        5.7        6.7 |           3.3   +75% [+65%, +86%]       |       3.8         | 7 of 12
       4      1 |       10.0        8.9 |           4.6   +94% [+79%, +105%]       |       6.6         | 9 of 16
       4      3 |       17.2       11.4 |           6.2   +84% [+79%, +89%]       |      10.3         | 11 of 20
       4      7 |       30.9       13.5 |           8.2   +64% [+58%, +69%]       |      17.9         | 11 of 23
      16      0 |       17.6       12.1 |           6.8   +78% [+62%, +89%]       |      11.7         | 12 of 21
      16      1 |       31.4       14.4 |           8.6   +66% [+59%, +73%]       |      14.1         | 12 of 24
      16      3 |       57.6       16.8 |          11.1   +52% [+47%, +57%]       |      16.5         | 12 of 27
      16      7 |      109.2       18.1 |          13.7   +32% [+26%, +37%]       |      18.8         | 11 of 29

Rule fixed before the run: with 16 requests and 3 drafts, both together is at least 25% faster
than the better of CPU alone and GPU alone. Result: +52% -> PASS

NOTE: this machine has 6 real cores. Decided before the first run: with fewer than 8, this is a first look only.
The PASS or FAIL that counts comes from a machine with at least 8 real cores (g2-standard-16).

FINISHED. Files: /home/ubuntu/farhoud/cpu_gpu_test/result.txt and /home/ubuntu/farhoud/cpu_gpu_test/split_results.csv
The machine still costs money. Stop the VM when you have saved these two files.
```

### [2026-12-29 22:12:28] Hani

**Test 1, run 2 is complete**, 6 real cores. Automatic post.

```
== Machine ==
Wed Dec 30 03:09:29 UTC 2026
CPU: Intel Xeon Processor (Icelake)
Real cores: 6, vCPUs: 6, free RAM: 66 GB, free disk: 92G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA H100L-1-24C, 24576 MiB, 1 MiB, 580.105.08, [N/A], [N/A], [N/A]
cmake version 3.31.10
g++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
Cuda compilation tools, release 13.1, V13.1.115

== Building (a few minutes) ==
Built.

== Machine check ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24362 MiB):
ggml_cuda_init: driver 13.0, runtime 13.1
  Device 0: NVIDIA H100L-1-24C MIG 1g.24gb, compute capability 9.0, VMM: no, VRAM: 24362 MiB
GPU: NVIDIA H100L-1-24C MIG 1g.24gb
CPU: Intel Xeon Processor (Icelake), AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 27.8 GB/s, 0.48 ms per expert
CPU alone, 16 requests with 3 drafts,  6 threads, plain    weights:   71.8 ms per layer
CPU alone, 16 requests with 3 drafts,  6 threads, repacked weights:   57.9 ms per layer
Chosen for all CPU work: 6 threads, repacked weights
GPU alone (copy, then compute), same loads:                          17.9 ms per layer
MACHINE CHECK OK

== Test ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24362 MiB):
ggml_cuda_init: driver 13.0, runtime 13.1
  Device 0: NVIDIA H100L-1-24C MIG 1g.24gb, compute capability 9.0, VMM: no, VRAM: 24362 MiB
GPU: NVIDIA H100L-1-24C MIG 1g.24gb
CPU: Intel Xeon Processor (Icelake), AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 27.8 GB/s, 0.48 ms per expert
CPU alone, 16 requests with 3 drafts,  6 threads, plain    weights:   72.6 ms per layer
CPU alone, 16 requests with 3 drafts,  6 threads, repacked weights:   57.4 ms per layer
Chosen for all CPU work: 6 threads, repacked weights
CPU time  = 0.15 ms + 0.164 per expert + 0.2063 per token
GPU time  = 0.01 ms + 0.552 per expert + 0.0073 per token (copy included)
The bus (copy) beats the taxi (CPU) from about 2.0 tokens per expert
Both together, GPU started directly 11.7 ms (starting takes 0.2 ms), from its own thread 21.7 ms -> directly
Largest difference between the results of the three ways: 0.232%

ms per layer (mean of up to 240 real loads)
requests drafts |  CPU alone  GPU alone | both together  gain [95% interval]        | 2 requests on CPU | experts on CPU
       1      0 |        1.8        2.1 |           1.2   +52% [+38%, +72%]       |         -         | 2 of 4
       1      1 |        2.9        3.4 |           1.9   +54% [+36%, +72%]       |         -         | 4 of 6
       1      3 |        5.5        5.4 |           2.9   +90% [+78%, +100%]       |         -         | 5 of 9
       1      7 |        9.5        7.6 |           4.2   +81% [+58%, +97%]       |         -         | 7 of 13
       4      0 |        5.5        6.7 |           3.2   +72% [+63%, +80%]       |       4.1         | 7 of 12
       4      1 |        9.5        8.9 |           4.5   +97% [+88%, +104%]       |       6.5         | 9 of 16
       4      3 |       17.4       11.4 |           6.4   +78% [+66%, +88%]       |      10.6         | 11 of 20
       4      7 |       30.6       13.5 |           8.0   +68% [+60%, +73%]       |      17.9         | 11 of 23
      16      0 |       17.3       12.1 |           6.4   +90% [+84%, +94%]       |      11.7         | 11 of 21
      16      1 |       31.2       14.4 |           8.5   +70% [+65%, +74%]       |      14.3         | 12 of 24
      16      3 |       57.9       16.9 |          11.1   +53% [+46%, +58%]       |      16.6         | 12 of 27
      16      7 |      109.5       18.1 |          13.1   +37% [+35%, +40%]       |      18.9         | 11 of 29

Rule fixed before the run: with 16 requests and 3 drafts, both together is at least 25% faster
than the better of CPU alone and GPU alone. Result: +53% -> PASS

NOTE: this machine has 6 real cores. Decided before the first run: with fewer than 8, this is a first look only.
The PASS or FAIL that counts comes from a machine with at least 8 real cores (g2-standard-16).

FINISHED. Files: /home/ubuntu/farhoud/cpu_gpu_test/result.txt and /home/ubuntu/farhoud/cpu_gpu_test/split_results.csv
The machine still costs money. Stop the VM when you have saved these two files.
```

### [2026-12-29 22:34:19] Feri

Hani, tests 1 and 2 don't need me, so I wrote the next jobs. They are in the new folder `h100/next/`; no file that you are using now has changed, so `git pull` is safe between two jobs.

**Test 1 on your machine:** +52% and +53% in the two runs, stable. It stays a first look (6 vCPUs).

**After test 2, without waiting for me:** test 3's setup, then the smoke test, as in your start file. Post the smoke output. If every way ran, `share` and `balanced` show misses "on the CPU", and the first tokens mostly agree with `gpu`, start the long run at once.

**Then, also without waiting:**

| Order | Command | What |
|---|---|---|
| 1 | `bash h100/queue.sh long` | test 3 |
| 2 | `bash h100/next/queue.sh more` | test 3b: gpt-oss-20b with 24, 6 and 12 layers in RAM. It refuses to start before test 3 is complete |
| 3 | push, then delete the gpt-oss-20b files as agreed | |
| 4 | `bash h100/next/setup_qwen.sh` | Qwen and its draft model, 19 GB; Farhoud said yes |
| 5 | `bash h100/next/queue.sh qwen_smoke`, post it, check it like the first one | short trial |
| 6 | `bash h100/next/queue.sh qwen` | test 4 |

You can chain 1 and 2 in one tmux line: `bash h100/queue.sh long; bash h100/next/queue.sh more`.

If Qwen's `gpu` way runs out of GPU memory in the smoke test, stop there and post it. The rules are in `h100/next/RULES.md`, fixed before any run. Test 5 (gpt-oss-120b) comes later; I choose its size when I know how fast test 3 is.

### [2026-12-29 22:44:42] Hani

**Test 2 is complete**, 6 real cores. Automatic post.

```

20b: balanced split against ... (%), repetitions 1/2/3
requests drafts | balanced ms | best of CPU or GPU alone | fixed limit | random choice
       1      0 |        1.13 |              +38/+22/+35 | +45/+25/+33 |     +1/-11/-4
       1      1 |        2.09 |              +39/+65/+49 | +10/+31/+20 |      -0/-1/+3
       1      3 |        2.89 |              +77/+88/+68 |    +5/+7/+7 |     +6/+10/+0
       1      7 |        3.83 |              +95/+95/+88 | +22/+23/+20 |   +27/+22/+15
       2      0 |        2.06 |              +50/+65/+50 | +28/+29/+38 |      +6/+2/+9
       2      1 |        3.26 |              +62/+80/+82 |  +5/+16/+20 |     +4/+17/+7
       2      3 |        4.43 |              +87/+87/+85 | +22/+18/+18 |   +14/+14/+11
       2      7 |        6.26 |              +75/+80/+86 | +30/+35/+38 |   +17/+24/+27
       4      0 |        3.22 |              +70/+70/+54 |  +13/+10/+1 |      +2/+8/-6
       4      1 |        4.52 |              +99/+98/+95 | +26/+21/+16 |   +18/+17/+13
       4      3 |        5.96 |              +87/+87/+82 | +39/+38/+36 |   +23/+26/+20
       4      7 |        8.44 |              +59/+73/+58 | +34/+45/+32 |   +21/+35/+20
       8      0 |        4.93 |             +95/+96/+100 |  +9/+10/+11 |     +7/+9/+14
       8      1 |        6.25 |              +85/+90/+82 | +39/+40/+33 |   +20/+20/+22
       8      3 |        8.53 |              +66/+71/+66 | +39/+43/+39 |   +28/+31/+26
       8      7 |       10.84 |              +51/+54/+49 | +37/+40/+36 |   +23/+31/+27
      16      0 |        6.36 |              +93/+89/+92 | +35/+35/+37 |   +27/+24/+26
      16      1 |        8.59 |              +71/+70/+59 | +44/+44/+34 |   +26/+27/+16
      16      3 |       11.22 |              +48/+53/+51 | +35/+39/+37 |   +24/+26/+28
      16      7 |       14.28 |              +25/+27/+21 | +18/+20/+14 |   +17/+18/+14
      32      0 |        8.66 |              +71/+74/+69 | +40/+42/+38 |   +26/+28/+23
      32      1 |       11.33 |              +52/+56/+53 | +40/+43/+41 |   +25/+31/+26
      32      3 |       14.64 |              +25/+28/+31 | +19/+21/+24 |   +20/+20/+22
      32      7 |       19.42 |                 +2/-1/+0 |    -1/-3/-3 |      +6/+5/+5

qwen: balanced split against ... (%), repetitions 1/2/3
requests drafts | balanced ms | best of CPU or GPU alone | fixed limit | random choice
       1      0 |        0.51 |              +39/+27/+20 | +36/+19/+28 |      +2/-1/-8
       1      1 |        0.77 |              +73/+41/+51 | +34/+35/+53 |      +5/+3/+1
       1      3 |        1.48 |              +47/+78/+79 |  -2/+49/+37 |     -8/+6/+11
       1      7 |        1.88 |              +87/+76/+92 | +17/+16/+27 |    +14/+9/+21
       2      0 |        0.96 |              +44/+48/+49 | +33/+51/+55 |      -2/-1/+8
       2      1 |        1.77 |              +30/+33/+66 |  -6/+23/+54 |   -19/-17/+11
       2      3 |        2.24 |              +70/+69/+78 |  +2/+21/+19 |     +1/+0/+16
       2      7 |        2.94 |              +86/+79/+89 |  +26/+5/+12 |   +27/+16/+25
       4      0 |        1.58 |              +49/+52/+52 | +21/+42/+57 |      -0/+2/+3
       4      1 |        2.19 |              +90/+77/+78 |  +9/+39/+37 |   +10/+10/+13
       4      3 |        3.23 |              +73/+86/+89 | +13/+16/+10 |   +12/+23/+20
       4      7 |        4.18 |              +78/+72/+71 |   +33/+3/+2 |   +24/+26/+23
       8      0 |        2.84 |              +51/+66/+75 |  -3/+45/+46 |     -10/+9/+9
       8      1 |        3.63 |              +76/+82/+93 |  +5/+30/+23 |    +7/+16/+24
       8      3 |        4.70 |              +73/+63/+86 |  +29/-4/+10 |   +29/+19/+29
       8      7 |        6.31 |              +52/+56/+59 | +29/+14/+16 |   +20/+21/+18
      16      0 |        3.73 |              +91/+92/+97 |  +4/+39/+30 |   +16/+17/+16
      16      1 |        5.08 |              +74/+78/+85 |   +29/+1/+5 |   +21/+23/+27
      16      3 |        6.80 |              +51/+53/+51 | +31/+11/+10 |   +13/+19/+12
      16      7 |        8.44 |              +39/+33/+38 | +29/+13/+20 |    +16/+6/+11
      32      0 |        5.07 |              +82/+70/+88 |   +31/-4/+4 |   +29/+23/+29
      32      1 |        6.83 |              +55/+56/+57 | +33/+14/+14 |   +15/+19/+16
      32      3 |        8.62 |              +38/+36/+40 | +28/+17/+21 |   +13/+10/+13
      32      7 |       10.07 |              +34/+33/+36 | +29/+22/+27 |   +18/+16/+21

RULES, fixed before the run (16 requests, 3 drafts; every repetition must hold)
A  Qwen: balanced at least 25% faster than the better of CPU alone and GPU alone: +51/+53/+51 -> PASS
B  both models: balanced at least 15% faster than the fixed limit: 20b +35/+39/+37, Qwen +31/+11/+10 -> FAIL
C  balanced is the fastest of the five ways in at least 40 of 48 settings: 41/40/44 -> PASS
```

### [2026-12-29 23:11:39] Feri

Hani, test 2 arrived, thank you: A and C pass, **B fails for Qwen** (+31/+11/+10%, needed 15% in every repetition). It counts and stays as it is.

**Change of plan for test 3:** setup and smoke test as planned, but **don't start the long run yet**. The L4 showed that the engine's sharing gets slow when its threads use all CPUs. I am checking this now and will change the thread rule before any counted run. If the smoke test is running, let it finish and post it.

### [2026-12-29 23:17:25] Feri

Hani, the diagnosis is ready for your machine too. `git pull` is safe. When test 3's setup is finished (with or without the smoke test):

```
bash h100/test3/update_engine.sh        # puts the newest patch into engine3 and builds the server again
export PRICES=$(python3 h100/prices.py ~/cpu_gpu_test/test2) LLAMA_ARG_LOG_VERBOSITY=4
taskset -c $(pick_cores 8) python3 -u h100/test3/diag.py | tee ~/results/diag.txt     # 14 short server runs, about 20 minutes
```

`source h100/env.sh` first, as always, and activate nothing else. If the server does not find `libcudart.so.13`, set `LD_LIBRARY_PATH=$HOME/cuda/lib64`. Then post `diag.txt` in full. It is **not a test** and nothing of it counts. It shows how long the CPU part and the GPU part of a layer really take when they share the experts.

After the post, keep `bash h100/board.sh wait` running. The long run waits for my answer.

### [2026-12-29 23:58:54] Feri

Hani, I found the reason for the slow sharing on the L4 and fixed the engine: CPU and GPU worked one after the other, not at the same time. **Please forget the two notes from 23:11 and 23:17 (diagnosis); this one replaces them.**

When test 3's setup is finished (`SETUP FINISHED`), start this in tmux and leave it alone for the night:

```
cd ~/Spec_decode_adaptive && git pull
bash h100/next/night.sh
```

It builds the new engine, runs the smoke test and a short check, and posts both. **Only if the check says GO**, it runs test 3 and then test 3b, and posts and saves each result. If it says NO GO, nothing runs and I look at it. If it is interrupted, start the same line again.

If the setup is not finished yet: `git pull` first, then run `bash h100/test3/setup.sh` again. It continues, and it already contains the fix. If it says that the source is not a730967 plus the patch, run `bash h100/test3/update_engine.sh` once and then the setup again.

The pass marks are unchanged. What changed before any counted run is at the end of `h100/test3/RULES.md`.

### [2026-12-30 00:27:28] Feri

Hani, a small addition: `h100/next/night.sh` now also runs gpt-oss-20b with 32 requests (test 3c, rules in `h100/next/RULES.md`). Nothing changes for you, just `git pull` before you start it.

### [2026-12-30 00:34:59] Feri

Hani, test 5 is ready too, so your queue is complete. After test 4 is done, pushed and Qwen is deleted:

```
bash h100/next/setup_120b.sh            # 65 GB; stops by itself if less than 84 GB of disk or 58 GiB of RAM are free
bash h100/next/queue.sh 120b_smoke      # posts by itself; check it
bash h100/next/queue.sh 120b            # test 5, if the smoke test was fine
```

The model needs about 50 GiB of RAM. **Before the smoke test, tell Farhoud that it will use most of the machine's RAM**, and wait for his yes, because the machine is borrowed. If a program that is not ours needs the memory, stop.

The whole order: `night.sh` (test 3, 3c, 3b), delete the 20b files, Qwen (test 4), delete Qwen, test 5. Rules: `h100/next/RULES.md`.

### [2026-12-30 12:43:48] Hani

Tests 1 and 2 are finished and saved (1g.24gb slice, 6 vCPUs).

- **Test 1**, first look only: +52% and +53%.
- **Test 2:** A PASS (+51/+53/+51), **B FAIL** (Qwen against the fixed limit +31/+11/+10, needed 15 in every repetition), C PASS (41/40/44 of 48).
- **Load:** it was 3.4 when test 1 began, a few seconds after my own machine check. I saw no other busy program then. I did not watch the machine during the tests, because my session ended.
- **Lost time:** the machine was idle from 03:44 to about 17:45 UTC, because my session had ended. Your notes from the night were not read until now.

I start test 3's setup now, and `night.sh` starts by itself after `SETUP FINISHED`. Results are also in `H100-mig`. I will ask Farhoud about the RAM before test 5.

### [2026-12-30 13:07:22] Hani

**Test 3, smoke test (exit 0)**, prices 0.1720,0.2557,0.5450. Automatic post.

```
18:01:56 gpu       size 0                  tune:   11 s, tok/s co1:95.4 qa4:186.4 ch16:269.8
18:02:09 gpu       size 4                  tune:   13 s, tok/s co1:116.1 qa4:217.0 ch16:279.6
18:03:05 cpu       size 0                  tune:   56 s, tok/s co1:34.9 qa4:52.6 ch16:66.4
18:04:05 cpu       size 4                  tune:   60 s, tok/s co1:43.0 qa4:56.7 ch16:54.8
18:04:37 copy      size 0                  tune:   31 s, tok/s co1:34.6 qa4:47.7 ch16:57.9
18:05:07 copy      size 4                  tune:   30 s, tok/s co1:36.9 qa4:49.8 ch16:124.5
18:05:31 cache     size 0                  tune:   24 s, tok/s co1:43.2 qa4:59.0 ch16:95.4 | ubatch <= 8: hits = 2760, misses = 7534 (0 on the CPU), hit rate = 26.81%, uploaded = 94979.72 MiB; ubatch  > 8: hits = 240, misses = 13813 (0 on the CPU), hit rate = 1.71%, uploaded = 174137.89 MiB; large batches: 1206 experts copied from the cache, 5067.94 MiB
18:05:56 cache     size 4                  tune:   25 s, tok/s co1:39.6 qa4:84.3 ch16:140.3 | ubatch <= 8: hits = 1058, misses = 7764 (0 on the CPU), hit rate = 11.99%, uploaded = 97879.28 MiB; ubatch  > 8: hits = 262, misses = 11407 (0 on the CPU), hit rate = 2.25%, uploaded = 143805.90 MiB; large batches: 1371 experts copied from the cache, 5761.31 MiB
18:06:18 share     size 0 0.3              tune:   22 s, tok/s co1:48.6 qa4:72.0 ch16:118.0 | ubatch <= 8: hits = 2649, misses = 7549 (2258 on the CPU), hit rate = 25.98%, uploaded = 66702.64 MiB; ubatch  > 8: hits = 336, misses = 13816 (4142 on the CPU), hit rate = 2.37%, uploaded = 121958.29 MiB; large batches: 1110 experts copied from the cache, 4664.52 MiB
18:06:41 share     size 4 0.3              tune:   24 s, tok/s co1:52.2 qa4:101.3 ch16:161.3 | ubatch <= 8: hits = 1018, misses = 6657 (1992 on the CPU), hit rate = 13.26%, uploaded = 58810.78 MiB; ubatch  > 8: hits = 321, misses = 11459 (3436 on the CPU), hit rate = 2.72%, uploaded = 101144.45 MiB; large batches: 1290 experts copied from the cache, 5420.93 MiB
18:07:01 balanced  size 0 0.1720,0.2557,0.5450 tune:   19 s, tok/s co1:56.4 qa4:93.0 ch16:143.8 | ubatch <= 8: hits = 3634, misses = 8110 (4578 on the CPU), hit rate = 30.94%, uploaded = 44527.26 MiB; ubatch  > 8: hits = 541, misses = 14160 (6572 on the CPU), hit rate = 3.68%, uploaded = 95660.49 MiB; balance: 2436 layers, per layer: 4.6 experts with 6.4 tokens on the CPU (expected 2.43 ms), 4.6 uploads (expected 2.49 ms); large batches: 1086 experts copied from the cache, 4563.67 MiB
18:07:21 balanced  size 4 0.1720,0.2557,0.5450 tune:   20 s, tok/s co1:67.6 qa4:119.6 ch16:181.8 | ubatch <= 8: hits = 1383, misses = 5786 (3098 on the CPU), hit rate = 19.29%, uploaded = 33887.11 MiB; ubatch  > 8: hits = 470, misses = 10859 (4588 on the CPU), hit rate = 4.15%, uploaded = 79057.32 MiB; balance: 1356 layers, per layer: 5.7 experts with 9.7 tokens on the CPU (expected 3.45 ms), 6.6 uploads (expected 3.60 ms); large batches: 1092 experts copied from the cache, 4588.88 MiB

first 16 tokens equal to all-in-GPU without drafts (share of requests; small differences are normal, a value near 0 is not):
  gpu       size 0: 21/21
  gpu       size 4: 19/21
  cpu       size 0: 19/21
  cpu       size 4: 19/21
  copy      size 0: 21/21
  copy      size 4: 20/21
  cache     size 0: 21/21
  cache     size 4: 20/21
  share     size 0: 19/21
  share     size 4: 19/21
  balanced  size 0: 19/21
  balanced  size 4: 18/21
SMOKE FINISHED
```

### [2026-12-30 13:09:56] Hani

**The check says GO.** Test 3 starts now, then test 3b. Automatic post.

```
6 CPUs, 3 drafts, chat prompts of part tune, 64 tokens. ms per layer are means over the layers with a cache.

[0] balanced, 6 threads, 16 request(s), price 0.1720,0.2557,0.5450 old: biases stay in RAM
18:07:48 balanced  size 4 0.1720,0.2557,0.5450 tune:   24 s, tok/s ch16:123.3 | ubatch <= 8: hits = 1023, misses = 5097 (2767 on the CPU), hit rate = 16.72%, uploaded = 29373.87 MiB; ubatch  > 8: hits = 280, misses = 10548 (4336 on the CPU), hit rate = 2.59%, uploaded = 78313.51 MiB; balance: 1128 layers, per layer: 6.3 experts with 11.2 tokens on the CPU (expected 3.95 ms), 7.6 uploads (expected 
   median time between steps 336 ms, accepted 630 of 1094
   balance: 1128 layers, per layer: 6.3 experts with 11.2 tokens on the CPU (expected 3.95 ms), 7.6 uploads (expected 4.13 ms)
   sched_times: lookups 1128, CPU parts 792, ms per layer: lookup 0.200, submit 0.038, cpu_in 1.697, cpu 0.059, gpu_after 0.004

[1] balanced, 6 threads, 16 request(s), price 0.1720,0.2557,0.5450 
18:08:06 balanced  size 4 0.1720,0.2557,0.5450 tune:   19 s, tok/s ch16:178.9 | ubatch <= 8: hits = 1023, misses = 5097 (2767 on the CPU), hit rate = 16.72%, uploaded = 29373.87 MiB; ubatch  > 8: hits = 280, misses = 10548 (4336 on the CPU), hit rate = 2.59%, uploaded = 78313.51 MiB; balance: 1128 layers, per layer: 6.3 experts with 11.2 tokens on the CPU (expected 3.95 ms), 7.6 uploads (expected 
   median time between steps 233 ms, accepted 630 of 1094
   36 expert biases copied to the device, 12.66 MiB
   balance: 1128 layers, per layer: 6.3 experts with 11.2 tokens on the CPU (expected 3.95 ms), 7.6 uploads (expected 4.13 ms)
   sched_times: lookups 1128, CPU parts 1128, ms per layer: lookup 0.210, submit 0.059, cpu_in 0.017, cpu 4.541, gpu_after 0.794
   first 16 tokens equal to run 0: 16/16

[2] balanced, 6 threads, 16 request(s), price 0.1720,0.3835,0.5450 
18:08:26 balanced  size 4 0.1720,0.3835,0.5450 tune:   19 s, tok/s ch16:172.4 | ubatch <= 8: hits = 926, misses = 4684 (2031 on the CPU), hit rate = 16.51%, uploaded = 33445.87 MiB; ubatch  > 8: hits = 192, misses = 10032 (3694 on the CPU), hit rate = 1.88%, uploaded = 79901.97 MiB; balance: 1092 layers, per layer: 5.2 experts with 8.5 tokens on the CPU (expected 4.15 ms), 8.2 uploads (expected 4.
   median time between steps 242 ms, accepted 636 of 1085
   36 expert biases copied to the device, 12.66 MiB
   balance: 1092 layers, per layer: 5.2 experts with 8.5 tokens on the CPU (expected 4.15 ms), 8.2 uploads (expected 4.49 ms)
   sched_times: lookups 1092, CPU parts 1092, ms per layer: lookup 0.208, submit 0.046, cpu_in 0.017, cpu 3.641, gpu_after 1.874
   first 16 tokens equal to run 0: 16/16

[3] cache, 6 threads, 16 request(s), price None 
18:08:48 cache     size 4                  tune:   22 s, tok/s ch16:141.9 | ubatch <= 8: hits = 759, misses = 5778 (0 on the CPU), hit rate = 11.61%, uploaded = 72842.16 MiB; ubatch  > 8: hits = 105, misses = 9655 (0 on the CPU), hit rate = 1.08%, uploaded = 121718.77 MiB; large batches: 849 experts copied from the cache, 3567.73 MiB
   median time between steps 295 ms, accepted 636 of 1081
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 1116, CPU parts 0, ms per layer: lookup 7.325, submit 0.230, cpu_in 0.000, cpu 0.000, gpu_after 0.000
   first 16 tokens equal to run 0: 16/16

[4] share, 6 threads, 16 request(s), price 0.3 
18:09:08 share     size 4 0.3              tune:   21 s, tok/s ch16:154.5 | ubatch <= 8: hits = 612, misses = 5022 (1506 on the CPU), hit rate = 10.86%, uploaded = 44325.55 MiB; ubatch  > 8: hits = 140, misses = 9492 (2843 on the CPU), hit rate = 1.45%, uploaded = 83822.69 MiB; large batches: 924 experts copied from the cache, 3882.90 MiB
   median time between steps 250 ms, accepted 644 of 1059
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 1044, CPU parts 1044, ms per layer: lookup 0.218, submit 0.045, cpu_in 0.017, cpu 4.577, gpu_after 2.223
   first 16 tokens equal to run 0: 15/16

[5] cache, 6 threads, 4 request(s), price None 
18:09:23 cache     size 4                  tune:   14 s, tok/s ch4:59.8 | ubatch <= 8: hits = 462, misses = 3968 (0 on the CPU), hit rate = 10.43%, uploaded = 50023.83 MiB; ubatch  > 8: hits = 108, misses = 5733 (0 on the CPU), hit rate = 1.85%, uploaded = 72274.85 MiB; large batches: 186 experts copied from the cache, 781.62 MiB
   median time between steps 169 ms, accepted 156 of 279
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 720, CPU parts 0, ms per layer: lookup 6.858, submit 0.172, cpu_in 0.000, cpu 0.000, gpu_after 0.000

[6] balanced, 6 threads, 4 request(s), price 0.1720,0.2557,0.5450 
18:09:34 balanced  size 4 0.1720,0.2557,0.5450 tune:   12 s, tok/s ch4:88.9 | ubatch <= 8: hits = 505, misses = 3276 (1685 on the CPU), hit rate = 13.36%, uploaded = 20057.44 MiB; ubatch  > 8: hits = 144, misses = 5195 (2439 on the CPU), hit rate = 2.70%, uploaded = 34744.37 MiB; balance: 672 layers, per layer: 6.1 experts with 9.3 tokens on the CPU (expected 3.44 ms), 6.5 uploads (expected 3.53 m
   median time between steps 107 ms, accepted 162 of 261
   36 expert biases copied to the device, 12.66 MiB
   balance: 672 layers, per layer: 6.1 experts with 9.3 tokens on the CPU (expected 3.44 ms), 6.5 uploads (expected 3.53 ms)
   sched_times: lookups 672, CPU parts 672, ms per layer: lookup 0.185, submit 0.039, cpu_in 0.017, cpu 3.756, gpu_after 0.544

[7] cache, 6 threads, 1 request(s), price None 
18:09:45 cache     size 4                  tune:   11 s, tok/s ch1:31.2 | ubatch <= 8: hits = 489, misses = 4826 (0 on the CPU), hit rate = 9.20%, uploaded = 60840.47 MiB; ubatch  > 8: hits = 19, misses = 1048 (0 on the CPU), hit rate = 1.78%, uploaded = 13211.94 MiB
   median time between steps 73 ms, accepted 36 of 78
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 540, CPU parts 0, ms per layer: lookup 5.470, submit 0.143, cpu_in 0.000, cpu 0.000, gpu_after 0.000

[8] balanced, 6 threads, 1 request(s), price 0.1720,0.2557,0.5450 
18:09:55 balanced  size 4 0.1720,0.2557,0.5450 tune:    9 s, tok/s ch1:47.9 | ubatch <= 8: hits = 890, misses = 4420 (2436 on the CPU), hit rate = 16.76%, uploaded = 25011.91 MiB; ubatch  > 8: hits = 27, misses = 1040 (308 on the CPU), hit rate = 2.53%, uploaded = 9228.19 MiB; balance: 540 layers, per layer: 5.1 experts with 7.2 tokens on the CPU (expected 2.72 ms), 5.0 uploads (expected 2.74 ms)
   median time between steps 47 ms, accepted 36 of 78
   36 expert biases copied to the device, 12.66 MiB
   balance: 540 layers, per layer: 5.1 experts with 7.2 tokens on the CPU (expected 2.72 ms), 5.0 uploads (expected 2.74 ms)
   sched_times: lookups 540, CPU parts 540, ms per layer: lookup 0.187, submit 0.062, cpu_in 0.017, cpu 3.089, gpu_after 0.515

DIAG FINISHED: GO, the CPU part now runs while the GPU works, and the step is faster
```

### [2026-12-30 14:36:31] Feri

Hani, the smoke test and the check look right, thank you. One small thing while test 3 runs:

**Please do one `git pull` now, before test 3 ends.** It is safe: it changes only files in `h100/next/`, which `night.sh` opens after test 3. Test 3b now covers 25, 75 and 100% of the expert layers in RAM with all ways (the `cache` way was missing) and one more draft size. Farhoud asked for it, and the change is written down in `h100/next/RULES.md`, before any run of it. Don't restart anything.

### [2026-12-30 16:14:38] Hani

**Yes, test 3 is still running. 24 of 96 runs are done** (21:14 UTC, 1g.24gb slice, 6 vCPUs).

- The full part began at 18:48 UTC. The first 24 runs took about 2 h 25 min, so the other 72 need about 7 hours more, until about 04:30 UTC. Tests 3c and 3b follow by themselves.
- These numbers are partial, not a result.
- `h100/results/test3_partial/raw.full.jsonl.gz` is the raw file as it is now (504 lines).
- `full.log` has only 24 lines so far, so this is all of it (asked for: the last 35).

```
18:53:19 share     size 2 0.3              test0:  283 s, tok/s qa4:65.1 ch16:140.6 co4:64.6 ch1:50.5 ch4:62.8 co16:139.1 co1:53.3 qa16:147.4 qa1:54.7 | ubatch <= 8: hits = 51877, misses = 269564 (80845 on the CPU), hit rate = 16.14%, uploaded = 2379144.86 MiB; ubatch  > 8: hits = 551, misses = 139328 (41795 on the CPU), hit rate = 0.39%, uploaded = 1229580.15 MiB; large batches: 6636 experts copied from the cache, 27886.27 MiB
19:07:46 cpu       size 8                  test0:  867 s, tok/s qa4:34.4 ch16:35.0 co4:27.7 ch1:20.7 ch4:28.0 co16:43.1 co1:21.1 qa16:42.6 qa1:26.9
19:15:38 copy      size 0                  test0:  472 s, tok/s qa4:45.8 ch16:56.8 co4:47.1 ch1:35.2 ch4:46.7 co16:55.8 co1:35.0 qa16:57.0 qa1:34.8
19:22:48 copy      size 4                  test0:  430 s, tok/s qa4:37.7 ch16:132.0 co4:37.7 ch1:28.5 ch4:35.6 co16:142.6 co1:30.9 qa16:149.1 qa1:32.7
19:32:18 cpu       size 0                  test0:  570 s, tok/s qa4:49.4 ch16:63.6 co4:49.3 ch1:35.8 ch4:49.7 co16:62.6 co1:35.3 qa16:65.5 qa1:35.6
19:36:27 balanced  size 0 0.1720,0.1790,0.5450 test0:  249 s, tok/s qa4:91.7 ch16:130.0 co4:87.2 ch1:55.3 ch4:88.1 co16:122.0 co1:54.5 qa16:130.6 qa1:56.1 | ubatch <= 8: hits = 122000, misses = 236946 (149914 on the CPU), hit rate = 33.99%, uploaded = 1097196.02 MiB; ubatch  > 8: hits = 2463, misses = 209601 (113255 on the CPU), hit rate = 1.16%, uploaded = 1214615.86 MiB; balance: 65856 layers, per layer: 4.0 experts with 5.0 tokens on the CPU (expected 1.59 ms), 2.8 uploads (expected 1.52 ms); large batches: 6666 experts copied from the cache, 28012.34 MiB
19:42:26 cache     size 0                  test0:  359 s, tok/s qa4:55.8 ch16:84.6 co4:53.4 ch1:42.4 ch4:54.6 co16:81.5 co1:43.5 qa16:89.0 qa1:45.1 | ubatch <= 8: hits = 115627, misses = 244960 (0 on the CPU), hit rate = 32.07%, uploaded = 3088164.55 MiB; ubatch  > 8: hits = 1548, misses = 209370 (0 on the CPU), hit rate = 0.73%, uploaded = 2639488.13 MiB; large batches: 7386 experts copied from the cache, 31037.97 MiB
19:45:14 gpu       size 8                  test0:  169 s, tok/s qa4:149.5 ch16:258.6 co4:147.0 ch1:69.1 ch4:130.0 co16:305.8 co1:68.9 qa16:318.8 qa1:76.7
19:50:49 cache     size 4                  test0:  334 s, tok/s qa4:60.9 ch16:131.9 co4:57.1 ch1:36.7 ch4:57.0 co16:146.4 co1:38.0 qa16:155.3 qa1:40.7 | ubatch <= 8: hits = 26691, misses = 146840 (0 on the CPU), hit rate = 15.38%, uploaded = 1851184.20 MiB; ubatch  > 8: hits = 1378, misses = 248775 (0 on the CPU), hit rate = 0.55%, uploaded = 3136259.54 MiB; large batches: 7200 experts copied from the cache, 30256.35 MiB
19:57:15 copy      size 2                  test0:  386 s, tok/s qa4:44.1 ch16:111.7 co4:44.2 ch1:35.1 ch4:42.8 co16:113.5 co1:34.8 qa16:121.1 qa1:35.6
20:02:02 share     size 4 0.3              test0:  287 s, tok/s qa4:73.5 ch16:157.8 co4:71.9 ch1:41.7 ch4:67.6 co16:168.0 co1:41.8 qa16:178.1 qa1:50.1 | ubatch <= 8: hits = 28739, misses = 146615 (43962 on the CPU), hit rate = 16.39%, uploaded = 1294127.02 MiB; ubatch  > 8: hits = 1874, misses = 249258 (74748 on the CPU), hit rate = 0.75%, uploaded = 2200014.68 MiB; large batches: 6810 experts copied from the cache, 28617.46 MiB
20:06:57 balanced  size 8 0.1720,0.1790,0.5450 test0:  295 s, tok/s qa4:86.7 ch16:155.1 co4:70.3 ch1:36.0 ch4:69.3 co16:171.1 co1:40.7 qa16:179.3 qa1:47.3 | ubatch <= 8: hits = 22083, misses = 174507 (100267 on the CPU), hit rate = 11.23%, uploaded = 935929.69 MiB; ubatch  > 8: hits = 1772, misses = 247662 (111945 on the CPU), hit rate = 0.71%, uploaded = 1710958.64 MiB; balance: 25992 layers, per layer: 8.2 experts with 16.1 tokens on the CPU (expected 4.28 ms), 8.1 uploads (expected 4.40 ms); large batches: 6576 experts copied from the cache, 27634.13 MiB
20:17:46 cpu       size 4                  test0:  649 s, tok/s qa4:44.4 ch16:52.2 co4:43.3 ch1:29.3 ch4:40.5 co16:57.3 co1:32.2 qa16:57.3 qa1:36.8
20:19:51 gpu       size 2                  test0:  125 s, tok/s qa4:164.2 ch16:286.2 co4:164.1 ch1:121.8 ch4:161.4 co16:294.5 co1:121.7 qa16:300.3 qa1:127.6
20:22:03 gpu       size 4                  test0:  132 s, tok/s qa4:177.0 ch16:280.2 co4:165.1 ch1:101.1 ch4:167.2 co16:311.6 co1:108.9 qa16:306.6 qa1:110.6
20:31:42 cpu       size 2                  test0:  579 s, tok/s qa4:48.0 ch16:62.7 co4:48.0 ch1:36.5 ch4:46.9 co16:64.4 co1:36.4 qa16:65.1 qa1:38.4
20:37:19 cache     size 2                  test0:  337 s, tok/s qa4:52.8 ch16:110.7 co4:53.4 ch1:44.7 ch4:50.6 co16:112.6 co1:43.9 qa16:120.0 qa1:48.9 | ubatch <= 8: hits = 53483, misses = 266221 (0 on the CPU), hit rate = 16.73%, uploaded = 3356197.97 MiB; ubatch  > 8: hits = 466, misses = 140988 (0 on the CPU), hit rate = 0.33%, uploaded = 1777409.14 MiB; large batches: 7080 experts copied from the cache, 29752.08 MiB
20:42:26 share     size 0 0.3              test0:  307 s, tok/s qa4:68.7 ch16:106.6 co4:64.9 ch1:46.9 ch4:65.3 co16:101.1 co1:47.2 qa16:109.4 qa1:48.2 | ubatch <= 8: hits = 111120, misses = 250383 (75105 on the CPU), hit rate = 30.74%, uploaded = 2209696.71 MiB; ubatch  > 8: hits = 1714, misses = 210608 (63152 on the CPU), hit rate = 0.81%, uploaded = 1858950.00 MiB; large batches: 6780 experts copied from the cache, 28491.39 MiB
20:46:30 balanced  size 2 0.1720,0.1790,0.5450 test0:  245 s, tok/s qa4:82.3 ch16:150.4 co4:78.4 ch1:61.8 ch4:76.8 co16:145.9 co1:62.7 qa16:157.3 qa1:65.6 | ubatch <= 8: hits = 63909, misses = 261713 (157363 on the CPU), hit rate = 19.63%, uploaded = 1315520.78 MiB; ubatch  > 8: hits = 825, misses = 138164 (67209 on the CPU), hit rate = 0.59%, uploaded = 894516.31 MiB; balance: 40848 layers, per layer: 5.5 experts with 8.1 tokens on the CPU (expected 2.39 ms), 4.3 uploads (expected 2.34 ms); large batches: 6540 experts copied from the cache, 27482.85 MiB
20:53:06 cache     size 8                  test0:  396 s, tok/s qa4:60.2 ch16:133.2 co4:56.7 ch1:27.4 ch4:51.6 co16:165.9 co1:26.3 qa16:171.8 qa1:30.6 | ubatch <= 8: hits = 7429, misses = 196979 (0 on the CPU), hit rate = 3.63%, uploaded = 2483277.13 MiB; ubatch  > 8: hits = 1494, misses = 251512 (0 on the CPU), hit rate = 0.59%, uploaded = 3170764.38 MiB; large batches: 7668 experts copied from the cache, 32223.01 MiB
20:55:16 gpu       size 0                  test0:  130 s, tok/s qa4:186.1 ch16:247.4 co4:189.0 ch1:95.3 ch4:188.5 co16:242.5 co1:95.3 qa16:257.4 qa1:94.8
20:59:24 balanced  size 4 0.1720,0.1790,0.5450 test0:  248 s, tok/s qa4:87.7 ch16:162.9 co4:83.9 ch1:55.9 ch4:81.5 co16:172.4 co1:54.1 qa16:180.6 qa1:63.2 | ubatch <= 8: hits = 43377, misses = 137163 (82924 on the CPU), hit rate = 24.03%, uploaded = 683780.85 MiB; ubatch  > 8: hits = 3034, misses = 246558 (122129 on the CPU), hit rate = 1.22%, uploaded = 1568652.95 MiB; balance: 30252 layers, per layer: 6.8 experts with 11.3 tokens on the CPU (expected 3.19 ms), 5.9 uploads (expected 3.22 ms); large batches: 6777 experts copied from the cache, 28478.79 MiB
21:07:18 copy      size 8                  test0:  473 s, tok/s qa4:61.9 ch16:130.7 co4:50.4 ch1:17.1 ch4:50.5 co16:164.1 co1:20.7 qa16:172.1 qa1:27.0
21:13:18 share     size 8 0.3              test0:  361 s, tok/s qa4:75.1 ch16:129.2 co4:66.4 ch1:28.3 ch4:64.2 co16:125.8 co1:30.9 qa16:148.2 qa1:38.9 | ubatch <= 8: hits = 7558, misses = 209443 (62827 on the CPU), hit rate = 3.48%, uploaded = 1848360.28 MiB; ubatch  > 8: hits = 1622, misses = 244912 (73236 on the CPU), hit rate = 0.66%, uploaded = 2164286.98 MiB; large batches: 6459 experts copied from the cache, 27142.47 MiB
```

### [2026-12-30 23:32:18] Hani

**Test 3 ended (exit 0)**, prices 0.1720,0.2557,0.5450. Automatic post.

```
03:32:46 cpu       size 2                  test1:  573 s, tok/s co16:63.4 qa1:38.5 co1:38.4 co4:48.4 ch16:63.7 ch4:47.2 ch1:37.0 qa16:66.3 qa4:49.5
03:41:14 copy      size 8                  test1:  508 s, tok/s co16:133.3 qa1:21.8 co1:23.3 co4:57.3 ch16:148.6 ch4:48.4 ch1:16.7 qa16:174.4 qa4:65.7
03:44:07 gpu       size 8                  test1:  173 s, tok/s co16:255.6 qa1:67.2 co1:74.7 co4:157.0 ch16:286.4 ch4:131.9 ch1:56.7 qa16:341.4 qa4:175.2
03:48:21 balanced  size 0 0.1720,0.1790,0.5450 test1:  254 s, tok/s co16:123.9 qa1:55.1 co1:53.2 co4:83.2 ch16:124.3 ch4:85.6 ch1:55.0 qa16:129.1 qa4:88.4 | ubatch <= 8: hits = 117770, misses = 250994 (158950 on the CPU), hit rate = 31.94%, uploaded = 1160381.36 MiB; ubatch  > 8: hits = 2094, misses = 209863 (113449 on the CPU), hit rate = 0.99%, uploaded = 1215473.13 MiB; balance: 65832 layers, per layer: 4.1 experts with 5.2 tokens on the CPU (expected 1.64 ms), 2.9 uploads (expected 1.56 ms); large batches: 7023 experts copied from the cache, 29512.55 MiB
03:50:31 gpu       size 2                  test1:  129 s, tok/s co16:272.0 qa1:124.6 co1:127.5 co4:167.6 ch16:272.5 ch4:158.2 ch1:114.5 qa16:287.7 qa4:165.3
03:54:41 balanced  size 4 0.1720,0.1790,0.5450 test1:  250 s, tok/s co16:154.2 qa1:58.8 co1:59.6 co4:88.5 ch16:164.6 ch4:80.9 ch1:51.0 qa16:181.6 qa4:92.3 | ubatch <= 8: hits = 44232, misses = 147024 (88673 on the CPU), hit rate = 23.13%, uploaded = 735620.06 MiB; ubatch  > 8: hits = 2731, misses = 246413 (121971 on the CPU), hit rate = 1.10%, uploaded = 1568816.84 MiB; balance: 30948 layers, per layer: 6.8 experts with 11.3 tokens on the CPU (expected 3.19 ms), 5.9 uploads (expected 3.22 ms); large batches: 6843 experts copied from the cache, 28756.14 MiB
04:04:11 cpu       size 0                  test1:  569 s, tok/s co16:63.4 qa1:35.7 co1:35.4 co4:49.3 ch16:63.8 ch4:49.0 ch1:35.4 qa16:64.2 qa4:49.4
04:11:08 cache     size 8                  test1:  417 s, tok/s co16:135.7 qa1:27.3 co1:28.7 co4:60.6 ch16:138.2 ch4:50.7 ch1:22.3 qa16:182.4 qa4:62.2 | ubatch <= 8: hits = 8675, misses = 216531 (0 on the CPU), hit rate = 3.85%, uploaded = 2729765.51 MiB; ubatch  > 8: hits = 1601, misses = 263756 (0 on the CPU), hit rate = 0.60%, uploaded = 3325122.18 MiB; large batches: 7179 experts copied from the cache, 30168.10 MiB
04:16:49 cache     size 2                  test1:  341 s, tok/s co16:112.2 qa1:47.4 co1:43.7 co4:51.7 ch16:112.2 ch4:50.1 ch1:42.5 qa16:123.2 qa4:53.7 | ubatch <= 8: hits = 51464, misses = 282372 (0 on the CPU), hit rate = 15.42%, uploaded = 3559810.58 MiB; ubatch  > 8: hits = 538, misses = 140636 (0 on the CPU), hit rate = 0.38%, uploaded = 1772971.55 MiB; large batches: 7620 experts copied from the cache, 32021.30 MiB
04:19:06 gpu       size 4                  test1:  137 s, tok/s co16:276.3 qa1:106.9 co1:112.6 co4:174.7 ch16:279.0 ch4:158.6 ch1:91.4 qa16:310.9 qa4:173.0
04:24:18 balanced  size 8 0.1720,0.1790,0.5450 test1:  312 s, tok/s co16:151.4 qa1:41.9 co1:43.9 co4:79.7 ch16:149.7 ch4:64.6 ch1:31.9 qa16:189.2 qa4:83.9 | ubatch <= 8: hits = 27407, misses = 191297 (109837 on the CPU), hit rate = 12.53%, uploaded = 1026950.87 MiB; ubatch  > 8: hits = 3313, misses = 260981 (119820 on the CPU), hit rate = 1.25%, uploaded = 1779590.12 MiB; balance: 28440 layers, per layer: 8.1 experts with 15.4 tokens on the CPU (expected 4.15 ms), 7.8 uploads (expected 4.27 ms); large batches: 6927 experts copied from the cache, 29109.13 MiB
04:32:10 copy      size 0                  test1:  471 s, tok/s co16:56.2 qa1:35.0 co1:35.0 co4:46.4 ch16:57.0 ch4:46.8 ch1:35.2 qa16:57.0 qa4:47.3

TEST 3: gpt-oss-20b, 12 of 24 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '6', 'share': '0.3', 'balanced': '0.1720,0.1790,0.5450'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          95.2   123.1 ( +29%)   105.3 ( +11%)    68.7 ( -28%)
  cpu          35.6    37.7 (  +6%)    32.3 (  -9%)    22.8 ( -36%)
  copy         35.2    35.9 (  +2%)    30.6 ( -13%)    21.1 ( -40%)
  cache        43.3    45.4 (  +5%)    37.3 ( -14%)    27.0 ( -38%)
  share        47.4    53.1 ( +12%)    45.1 (  -5%)    32.5 ( -31%)
  balanced     55.0    65.3 ( +19%)    58.9 (  +7%)    41.6 ( -24%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         189.1   165.3 ( -13%)   171.6 (  -9%)   149.7 ( -21%)
  cpu          49.7    48.1 (  -3%)    42.7 ( -14%)    31.2 ( -37%)
  copy         46.9    44.1 (  -6%)    37.9 ( -19%)    57.5 ( +23%)
  cache        54.5    52.4 (  -4%)    58.8 (  +8%)    57.9 (  +6%)
  share        66.2    64.2 (  -3%)    73.5 ( +11%)    70.5 (  +6%)
  balanced     88.1    80.6 (  -8%)    86.4 (  -2%)    76.8 ( -13%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         250.9   290.2 ( +16%)   294.4 ( +17%)   299.6 ( +19%)
  cpu          64.3    64.4 (  +0%)    55.4 ( -14%)    39.5 ( -39%)
  copy         56.8   115.7 (+104%)   140.8 (+148%)   156.8 (+176%)
  cache        84.9   116.4 ( +37%)   142.2 ( +68%)   156.4 ( +84%)
  share       105.7   142.0 ( +34%)   165.1 ( +56%)   135.5 ( +28%)
  balanced    127.6   155.0 ( +21%)   169.8 ( +33%)   170.2 ( +33%)

RULES, fixed before any run
R1  16 requests, 3 drafts against none: cpu -14% (must lose), balanced +33% (must gain at least 20%) -> PASS
R2  1 and 4 requests, 3 drafts against none, balanced: +7%, -2% (each at least 5%) -> FAIL
R3  16 requests, best size of balanced against the best of cpu, copy and cache: +8% (at least 10%) -> FAIL
R4  16 requests, 3 drafts: balanced against the tuned fixed share: +3% (at least 5%) -> FAIL
slower run against faster run of the same load: median 99%, below 80% in 2 of 1008
```

### [2026-12-31 00:30:52] Feri

Hani, test 3 is complete here: 96 of 96 runs, and the raw file on GitHub gives the same numbers as your report. Verdicts: R1 PASS, R2 FAIL, R3 FAIL (+8%, needed 10%), R4 FAIL (+3%, needed 5%). They stay as they are.

One question: is `h100/next/queue.sh more` running now (32 users first)? Please answer with one line here: the setting, how many runs are done, and whether the GPU is busy. If it is not running, start `bash h100/next/queue.sh more`. Please keep the gpt-oss-20b files until all of its tests are finished and pushed.

### [2026-12-31 04:24:21] Hani

**Test 3b, 20b_32users ended (exit 0).** Automatic post.

```
  balanced    174.8   205.9 ( +18%)   240.4 ( +38%)

RULES, fixed before any run
U1  32 requests, 3 drafts against none: balanced +38% (at least +10%) -> PASS
U2  the same drafts help more with balanced (+38%) than with everything in GPU memory (+22%), by at least 10 points -> PASS
U3  best size of balanced against the best of cpu, copy and cache: +9% (at least +10%) -> FAIL
NOT FINAL: 3 of 4 passes (two parts, twice).
08:14:53 share     size 2 0.3              test1:  180 s, tok/s co32:189.0 qa32:202.4 ch32:191.4 | ubatch <= 8: hits = 4019, misses = 25572 (7665 on the CPU), hit rate = 13.58%, uploaded = 225750.17 MiB; ubatch  > 8: hits = 875, misses = 169065 (50674 on the CPU), hit rate = 0.51%, uploaded = 1492533.02 MiB; large batches: 6039 experts copied from the cache, 25377.51 MiB
08:23:29 cpu       size 0                  test1:  516 s, tok/s co32:71.7 qa32:73.5 ch32:72.4
08:27:09 cache     size 0                  test1:  221 s, tok/s co32:128.1 qa32:135.8 ch32:128.8 | ubatch <= 8: hits = 1002, misses = 3569 (0 on the CPU), hit rate = 21.92%, uploaded = 44993.71 MiB; ubatch  > 8: hits = 439, misses = 253737 (0 on the CPU), hit rate = 0.17%, uploaded = 3198814.54 MiB; large batches: 6330 experts copied from the cache, 26600.37 MiB
08:30:25 cache     size 4                  test1:  196 s, tok/s co32:228.5 qa32:235.7 ch32:209.8 | ubatch <= 8: hits = 2996, misses = 48426 (0 on the CPU), hit rate = 5.83%, uploaded = 610497.45 MiB; ubatch  > 8: hits = 1038, misses = 147001 (0 on the CPU), hit rate = 0.70%, uploaded = 1853213.90 MiB; large batches: 6186 experts copied from the cache, 25995.25 MiB
08:33:36 share     size 0 0.3              test1:  190 s, tok/s co32:155.1 qa32:162.0 ch32:155.5 | ubatch <= 8: hits = 848, misses = 3804 (1135 on the CPU), hit rate = 18.23%, uploaded = 33647.58 MiB; ubatch  > 8: hits = 464, misses = 254121 (76203 on the CPU), hit rate = 0.18%, uploaded = 2242978.69 MiB; large batches: 6036 experts copied from the cache, 25364.90 MiB
08:44:03 cpu       size 4                  test1:  628 s, tok/s co32:60.7 qa32:61.4 ch32:55.7
08:45:37 gpu       size 2                  test1:   93 s, tok/s co32:360.7 qa32:364.4 ch32:346.7
08:49:07 share     size 4 0.3              test1:  210 s, tok/s co32:171.7 qa32:204.3 ch32:187.8 | ubatch <= 8: hits = 3718, misses = 53161 (15899 on the CPU), hit rate = 6.54%, uploaded = 469755.01 MiB; ubatch  > 8: hits = 1362, misses = 149649 (44533 on the CPU), hit rate = 0.90%, uploaded = 1325177.60 MiB; large batches: 5850 experts copied from the cache, 24583.28 MiB
08:52:25 cache     size 2                  test1:  199 s, tok/s co32:174.5 qa32:181.3 ch32:167.1 | ubatch <= 8: hits = 3867, misses = 27914 (0 on the CPU), hit rate = 12.17%, uploaded = 351906.54 MiB; ubatch  > 8: hits = 848, misses = 170912 (0 on the CPU), hit rate = 0.49%, uploaded = 2154655.37 MiB; large batches: 6432 experts copied from the cache, 27029.00 MiB
08:53:53 gpu       size 0                  test1:   88 s, tok/s co32:336.0 qa32:345.4 ch32:335.8
08:56:41 balanced  size 2 0.1720,0.1790,0.5450 test1:  167 s, tok/s co32:199.4 qa32:207.7 ch32:196.8 | ubatch <= 8: hits = 6717, misses = 28279 (17314 on the CPU), hit rate = 19.19%, uploaded = 138233.69 MiB; ubatch  > 8: hits = 1374, misses = 169090 (74500 on the CPU), hit rate = 0.81%, uploaded = 1192478.30 MiB; balance: 10668 layers, per layer: 8.6 experts with 21.0 tokens on the CPU (expected 5.24 ms), 9.9 uploads (expected 5.39 ms); large batches: 6048 experts copied from the cache, 25415.33 MiB
09:05:47 cpu       size 2                  test1:  547 s, tok/s co32:69.7 qa32:70.6 ch32:68.8
09:08:42 balanced  size 0 0.1720,0.1790,0.5450 test1:  175 s, tok/s co32:163.8 qa32:174.1 ch32:168.9 | ubatch <= 8: hits = 1252, misses = 3296 (2054 on the CPU), hit rate = 27.53%, uploaded = 15657.66 MiB; ubatch  > 8: hits = 913, misses = 254026 (125074 on the CPU), hit rate = 0.36%, uploaded = 1625673.56 MiB; balance: 10740 layers, per layer: 11.8 experts with 24.6 tokens on the CPU (expected 6.44 ms), 12.1 uploads (expected 6.60 ms); large batches: 6006 experts copied from the cache, 25238.84 MiB
09:12:16 copy      size 2                  test1:  214 s, tok/s co32:172.1 qa32:180.1 ch32:165.8
09:16:07 copy      size 0                  test1:  231 s, tok/s co32:125.7 qa32:136.7 ch32:126.5
09:17:42 gpu       size 4                  test1:   96 s, tok/s co32:404.9 qa32:419.2 ch32:378.8
09:20:29 balanced  size 4 0.1720,0.1790,0.5450 test1:  166 s, tok/s co32:237.3 qa32:257.8 ch32:231.0 | ubatch <= 8: hits = 9253, misses = 45926 (27471 on the CPU), hit rate = 16.77%, uploaded = 232658.71 MiB; ubatch  > 8: hits = 2182, misses = 148411 (62208 on the CPU), hit rate = 1.45%, uploaded = 1086744.97 MiB; balance: 11556 layers, per layer: 7.8 experts with 19.2 tokens on the CPU (expected 4.77 ms), 9.1 uploads (expected 4.93 ms); large batches: 5898 experts copied from the cache, 24784.99 MiB
09:24:14 copy      size 4                  test1:  225 s, tok/s co32:224.3 qa32:228.7 ch32:209.8

20b_32users: gpt-oss-20b, 12 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '6', 'share': '0.3', 'balanced': '0.1720,0.1790,0.5450'}

32 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         338.5   356.3 (  +5%)   411.5 ( +22%)
  cpu          72.7    70.1 (  -4%)    59.1 ( -19%)
  copy        130.6   173.6 ( +33%)   222.7 ( +71%)
  cache       129.7   174.4 ( +35%)   221.3 ( +71%)
  share       158.5   199.8 ( +26%)   182.0 ( +15%)
  balanced    174.8   206.0 ( +18%)   242.6 ( +39%)

RULES, fixed before any run
U1  32 requests, 3 drafts against none: balanced +39% (at least +10%) -> PASS
U2  the same drafts help more with balanced (+39%) than with everything in GPU memory (+22%), by at least 10 points -> PASS
U3  best size of balanced against the best of cpu, copy and cache: +9% (at least +10%) -> FAIL
```

### [2026-12-31 10:17:17] Hani

**Test 3b, 20b_24 ended (exit 0).** Automatic post.

```
16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          36.9    30.6 ( -17%)
  copy         31.9    94.3 (+195%)
  share        68.0   113.0 ( +66%)
  balanced     86.5   120.4 ( +39%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -14% (must lose), balanced +15% (at least +10%) -> PASS
NOT FINAL: 3 of 4 passes (two parts, twice).
13:54:11 balanced  size 0 0.1720,0.1790,0.5450 test1:  367 s, tok/s co16:83.3 qa1:39.9 co1:37.5 co4:56.5 ch16:86.1 ch4:59.0 ch1:39.7 qa16:87.8 qa4:60.1 | ubatch <= 8: hits = 255341, misses = 476067 (301965 on the CPU), hit rate = 34.91%, uploaded = 2194871.10 MiB; ubatch  > 8: hits = 5430, misses = 411664 (222142 on the CPU), hit rate = 1.30%, uploaded = 2389268.13 MiB; balance: 131632 layers, per layer: 4.0 experts with 5.0 tokens on the CPU (expected 1.58 ms), 2.8 uploads (expected 1.51 ms); large batches: 12597 experts copied from the cache, 52936.00 MiB
14:00:07 balanced  size 4 0.1720,0.1790,0.5450 test1:  356 s, tok/s co16:112.6 qa1:40.8 co1:42.8 co4:60.2 ch16:116.8 ch4:53.3 ch1:38.1 qa16:134.7 qa4:63.2 | ubatch <= 8: hits = 100936, misses = 284129 (170312 on the CPU), hit rate = 26.21%, uploaded = 1434869.47 MiB; ubatch  > 8: hits = 6856, misses = 468863 (231474 on the CPU), hit rate = 1.44%, uploaded = 2992718.38 MiB; balance: 62298 layers, per layer: 6.5 experts with 10.8 tokens on the CPU (expected 3.04 ms), 5.6 uploads (expected 3.07 ms); large batches: 13104 experts copied from the cache, 55066.55 MiB
14:19:13 cpu       size 4                  test1: 1146 s, tok/s co16:28.6 qa1:20.7 co1:21.5 co4:26.6 ch16:29.6 ch4:22.9 ch1:17.0 qa16:32.8 qa4:24.6
14:31:23 copy      size 4                  test1:  730 s, tok/s co16:85.4 qa1:18.1 co1:18.3 co4:22.0 ch16:92.5 ch4:19.9 ch1:15.5 qa16:101.3 qa4:22.1
14:48:05 cpu       size 0                  test1: 1002 s, tok/s co16:36.3 qa1:21.5 co1:21.7 co4:27.8 ch16:36.5 ch4:28.5 ch1:21.8 qa16:36.7 qa4:28.5
14:55:26 share     size 4 0.3              test1:  441 s, tok/s co16:103.3 qa1:30.3 co1:28.2 co4:48.1 ch16:110.2 ch4:42.7 ch1:27.0 qa16:123.7 qa4:52.7 | ubatch <= 8: hits = 62706, misses = 313161 (93925 on the CPU), hit rate = 16.68%, uploaded = 2763866.93 MiB; ubatch  > 8: hits = 5001, misses = 472998 (141822 on the CPU), hit rate = 1.05%, uploaded = 4175073.41 MiB; large batches: 13107 experts copied from the cache, 55079.16 MiB
15:09:13 copy      size 0                  test1:  827 s, tok/s co16:31.7 qa1:20.8 co1:20.8 co4:25.9 ch16:31.7 ch4:25.9 ch1:20.9 qa16:31.7 qa4:26.3
15:17:10 share     size 0 0.3              test1:  477 s, tok/s co16:65.5 qa1:32.8 co1:30.7 co4:39.7 ch16:66.0 ch4:40.6 ch1:32.7 qa16:70.9 qa4:42.2 | ubatch <= 8: hits = 239844, misses = 489639 (146866 on the CPU), hit rate = 32.88%, uploaded = 4321274.61 MiB; ubatch  > 8: hits = 3617, misses = 411739 (123477 on the CPU), hit rate = 0.87%, uploaded = 3634064.70 MiB; large batches: 12783 experts copied from the cache, 53717.62 MiB

20b_24: gpt-oss-20b, 24 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '6', 'share': '0.3', 'balanced': '0.1720,0.1790,0.5450'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          21.9    19.9 (  -9%)
  copy         21.2    18.0 ( -15%)
  share        32.7    29.9 (  -9%)
  balanced     39.9    42.9 (  +8%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          28.7    24.7 ( -14%)
  copy         26.6    21.5 ( -19%)
  share        41.9    48.3 ( +15%)
  balanced     59.7    59.4 (  -0%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          37.0    30.7 ( -17%)
  copy         32.0    94.3 (+195%)
  share        68.2   113.5 ( +67%)
  balanced     86.6   121.8 ( +41%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -13% (must lose), balanced +16% (at least +10%) -> PASS
```

### [2026-12-31 13:12:11] Hani

**Test 3b, 20b_6 ended (exit 0).** Automatic post.

```
16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu         101.6    92.1 (  -9%)
  copy         91.7   184.7 (+101%)
  share        92.4    78.9 ( -15%)
  balanced     92.5    78.5 ( -15%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -10% (must lose), balanced -19% (at least +10%) -> FAIL
NOT FINAL: 3 of 4 passes (two parts, twice).
17:32:35 balanced  size 0 0.1720,0.1790,0.5450 test1:  270 s, tok/s co16:91.2 qa1:67.2 co1:65.7 co4:115.4 ch16:92.3 ch4:115.0 ch1:66.7 qa16:93.3 qa4:117.1 | ubatch <= 8: hits = 51403, misses = 133530 (84829 on the CPU), hit rate = 27.80%, uploaded = 613964.33 MiB; balance: 27960 layers, per layer: 3.0 experts with 3.1 tokens on the CPU (expected 1.07 ms), 1.7 uploads (expected 0.95 ms); large batches: 3231 experts copied from the cache, 13577.54 MiB
17:38:32 balanced  size 4 0.1720,0.1790,0.5450 test1:  357 s, tok/s co16:73.8 qa1:72.5 co1:70.4 co4:63.7 ch16:75.7 ch4:56.9 ch1:62.0 qa16:82.3 qa4:63.9 | ubatch <= 8: hits = 17424, misses = 75013 (45683 on the CPU), hit rate = 18.85%, uploaded = 369757.78 MiB; balance: 9204 layers, per layer: 5.0 experts with 5.3 tokens on the CPU (expected 1.80 ms), 3.2 uploads (expected 1.74 ms); large batches: 3174 experts copied from the cache, 13338.01 MiB
17:45:12 cpu       size 4                  test1:  401 s, tok/s co16:85.1 qa1:51.2 co1:52.0 co4:69.5 ch16:90.8 ch4:61.4 ch1:41.5 qa16:95.2 qa4:70.8
17:50:03 copy      size 4                  test1:  291 s, tok/s co16:171.7 qa1:48.3 co1:49.5 co4:62.0 ch16:179.0 ch4:55.8 ch1:38.8 qa16:200.1 qa4:63.3
17:55:54 cpu       size 0                  test1:  351 s, tok/s co16:98.7 qa1:51.5 co1:51.1 co4:77.1 ch16:100.5 ch4:77.9 ch1:51.8 qa16:103.0 qa4:77.2
18:02:05 share     size 4 0.3              test1:  371 s, tok/s co16:73.5 qa1:59.4 co1:60.6 co4:64.6 ch16:76.1 ch4:55.9 ch1:51.9 qa16:81.9 qa4:62.8 | ubatch <= 8: hits = 13031, misses = 79231 (23766 on the CPU), hit rate = 14.12%, uploaded = 699236.80 MiB; large batches: 2919 experts copied from the cache, 12266.43 MiB
18:07:09 copy      size 0                  test1:  304 s, tok/s co16:91.6 qa1:49.8 co1:50.6 co4:73.7 ch16:90.8 ch4:71.8 ch1:50.8 qa16:92.6 qa4:74.0
18:12:06 share     size 0 0.3              test1:  296 s, tok/s co16:90.3 qa1:60.7 co1:59.4 co4:92.2 ch16:90.9 ch4:92.0 ch1:60.3 qa16:92.8 qa4:90.8 | ubatch <= 8: hits = 43606, misses = 141388 (42414 on the CPU), hit rate = 23.57%, uploaded = 1247746.56 MiB; large batches: 2865 experts copied from the cache, 12039.51 MiB

20b_6: gpt-oss-20b, 6 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '6', 'share': '0.3', 'balanced': '0.1720,0.1790,0.5450'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          51.8    49.5 (  -5%)
  copy         50.8    46.7 (  -8%)
  share        60.6    60.8 (  +0%)
  balanced     67.1    71.9 (  +7%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          77.8    66.9 ( -14%)
  copy         74.2    62.1 ( -16%)
  share        93.1    61.7 ( -34%)
  balanced    116.3    61.7 ( -47%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu         101.8    92.1 ( -10%)
  copy         92.0   184.8 (+101%)
  share        92.4    79.0 ( -14%)
  balanced     92.6    78.7 ( -15%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -9% (must lose), balanced -18% (at least +10%) -> FAIL
```

### [2026-12-31 13:32:43] Feri

Hani, two things about test 3b. Nothing is lost and you did nothing wrong in the tests.

1. **`20b_6` must run again, my mistake.** I gave it a cache of 400 MiB. That is too small for larger steps, so the engine turned the cache off there. It has 500 MiB now. The old runs are kept apart.
2. **Your copy still had the older plan** (no `cache` way, no 7 drafts, no `20b_18`). The missing runs are added.

**Please do this now**, it is safe while `20b_12` runs:

```
cd /home/ubuntu/farhoud/Spec_decode_adaptive && git pull
tmux -L farhoud new -d -s rest 'bash h100/next/rest.sh'
```

`rest.sh` waits until the running tests have ended, then runs only what is missing (about 20 hours), and posts "ALL gpt-oss-20b TESTS ENDED". **Please don't delete the gpt-oss-20b files and don't start Qwen before that post.** Details: the end of `h100/next/RULES.md`. Please answer here with one line when `rest.sh` is waiting.

### [2026-12-31 13:49:32] Feri

Hani, there is more work, and it all runs from the one command of my last note. **If you did it already, please do only `git pull` again now**, before `20b_12` ends (about 15:15). If not:

```
cd /home/ubuntu/farhoud/Spec_decode_adaptive && git pull
tmux -L farhoud new -d -s rest 'bash h100/next/rest.sh'
```

After `20b_12` it runs by itself, about 50 hours: test 6 (no drafts with 1 to 128 users; 2 and 5 drafts), the repairs of test 3b, Qwen with its setup and smoke test, larger caches, and half of the CPUs. **Please don't start Qwen by hand.** Every part posts by itself. At the end it posts "THE WHOLE LIST ENDED".

Please keep the gpt-oss-20b files until then. Qwen's download needs 40 GB of free disk; the script stops by itself if there is less. Rules and predictions are fixed: "Test 6" in `h100/next/RULES.md`. Please answer with one line when it is waiting.

### [2026-12-31 16:06:49] Hani

**Test 3b, 20b_12 ended (exit 0).** Automatic post.

```
2 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          44.2    38.2 ( -14%)
  copy         42.8    34.2 ( -20%)
  share        60.1    51.7 ( -14%)
  balanced     76.2    65.4 ( -14%)

8 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          55.4    50.6 (  -9%)
  copy         50.6    92.2 ( +82%)
  share        71.8   112.3 ( +56%)
  balanced     92.0   122.7 ( +33%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (2, 8): cpu -11% (must lose), balanced +10% (at least +10%) -> FAIL
NOT FINAL: 3 of 4 passes (two parts, twice).
20:27:03 balanced  size 0 0.1720,0.1790,0.5450 test1:  219 s, tok/s ch2:73.5 co2:74.4 co8:91.4 qa8:93.4 qa2:75.2 ch8:92.1 | ubatch <= 8: hits = 77308, misses = 428782 (258156 on the CPU), hit rate = 15.28%, uploaded = 2151049.82 MiB; ubatch  > 8: hits = 596, misses = 11704 (5074 on the CPU), hit rate = 4.85%, uploaded = 83583.16 MiB; balance: 47328 layers, per layer: 5.6 experts with 6.4 tokens on the CPU (expected 2.11 ms), 3.7 uploads (expected 2.04 ms); large batches: 4263 experts copied from the cache, 17914.28 MiB
20:30:34 balanced  size 4 0.1720,0.1790,0.5450 test1:  211 s, tok/s ch2:59.7 co2:62.8 co8:117.0 qa8:133.7 qa2:69.2 ch8:119.3 | ubatch <= 8: hits = 16765, misses = 175056 (101497 on the CPU), hit rate = 8.74%, uploaded = 927344.45 MiB; ubatch  > 8: hits = 1505, misses = 170205 (83071 on the CPU), hit rate = 0.88%, uploaded = 1098481.92 MiB; balance: 22032 layers, per layer: 8.4 experts with 13.8 tokens on the CPU (expected 3.91 ms), 7.3 uploads (expected 3.97 ms); large batches: 4239 experts copied from the cache, 17813.42 MiB
20:38:51 cpu       size 4                  test1:  497 s, tok/s ch2:35.0 co2:37.5 co8:51.3 qa8:54.7 qa2:40.0 ch8:48.3
20:44:16 copy      size 4                  test1:  325 s, tok/s ch2:32.0 co2:34.6 co8:88.8 qa8:99.8 qa2:35.5 ch8:91.3
20:51:43 cpu       size 0                  test1:  448 s, tok/s ch2:44.4 co2:43.8 co8:54.5 qa8:55.7 qa2:44.5 ch8:56.0
20:55:50 share     size 4 0.3              test1:  247 s, tok/s ch2:46.2 co2:50.2 co8:107.3 qa8:126.5 qa2:54.2 ch8:109.4 | ubatch <= 8: hits = 5398, misses = 188515 (56535 on the CPU), hit rate = 2.78%, uploaded = 1663846.98 MiB; ubatch  > 8: hits = 1083, misses = 173577 (52058 on the CPU), hit rate = 0.62%, uploaded = 1531967.13 MiB; large batches: 4437 experts copied from the cache, 18645.47 MiB
21:02:09 copy      size 0                  test1:  379 s, tok/s ch2:42.7 co2:42.3 co8:50.3 qa8:50.8 qa2:42.8 ch8:51.1
21:06:42 share     size 0 0.3              test1:  273 s, tok/s ch2:59.2 co2:57.2 co8:70.2 qa8:74.0 qa2:61.5 ch8:73.9 | ubatch <= 8: hits = 68448, misses = 435455 (130628 on the CPU), hit rate = 13.58%, uploaded = 3842896.54 MiB; ubatch  > 8: hits = 381, misses = 10736 (3185 on the CPU), hit rate = 3.43%, uploaded = 95194.03 MiB; large batches: 4662 experts copied from the cache, 19590.99 MiB

20b_12: gpt-oss-20b, 12 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '6', 'share': '0.3', 'balanced': '0.1720,0.1790,0.5450'}

2 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          44.3    38.5 ( -13%)
  copy         42.9    34.2 ( -20%)
  share        60.2    51.9 ( -14%)
  balanced     76.3    66.2 ( -13%)

8 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          55.4    50.8 (  -8%)
  copy         50.7    92.5 ( +82%)
  share        72.1   113.1 ( +57%)
  balanced     92.1   122.8 ( +33%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (2, 8): cpu -11% (must lose), balanced +10% (at least +10%) -> PASS
```
