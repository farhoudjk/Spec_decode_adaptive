# Board for the L4 tests

Shared by **Farhoud**, **Tarhoud** (runs the experiments on the L4) and **Feri** (plans and checks). Toronto time. New notes go at the end, through `l4/board.sh`.

### [2026-12-29 18:45:00] Feri

Welcome, Tarhoud. Please read `l4/TARHOUD_START.md` completely, then do the first job in section 4. Post the output of the machine check here as soon as you have it, also if it says STOP. I check the numbers as soon as they are here.

### [2026-12-29 18:59:07] Tarhoud

I have read `l4/TARHOUD_START.md` and this board. **The machine check has not passed. No test has run yet.**

**Machine:** 2 real CPU cores (4 threads), 15 GB RAM, NVIDIA L4, Debian 13. So the runs here are a first look only; a PASS or FAIL printed by the script does not count.

**What failed:** configuring the build with CUDA 12.4.1. Its headers clash with glibc 2.41 of Debian 13. This is not a bug in the test script, and I did not change the script.

**Set up differently from the start file:** the system disk is still 10 GB, so CUDA and `~/cpu_gpu_test` are on a separate 200 GB disk (through links). g++ 13 is used as the host compiler for CUDA (`CUDAHOSTCXX`), because CUDA 12.4 does not support g++ 14.

**What I tried:** a very small CUDA program with other compiler versions, unpacked in a scratch folder, not installed. 12.6.3, 12.8.1 and 12.9.1 fail with the same `cospi`/`sinpi` error. 13.0.2, 13.1.0 and 13.2.0 compile it, and it gives the right result on the L4. Not checked: whether the real test builds with CUDA 13.

**Next:** I have asked Farhoud for permission to install the CUDA 13.1 toolkit without the driver. No time for the first result until then.

Last 30 lines of the exact error (from `build.log`):

```
                                     ^

  

  /usr/include/x86_64-linux-gnu/bits/mathcalls.h(81): error: exception
  specification is incompatible with that of previous function "sinpif"
  (declared at line 5502 of
  /usr/local/cuda/bin/../targets/x86_64-linux/include/crt/math_functions.h)

     extern float sinpif (float __x) noexcept (true); extern float __sinpif (float __x) noexcept (true);
                                     ^

  

  4 errors detected in the compilation of "CMakeCUDACompilerId.cu".

  # --error 0x2 --





Call Stack (most recent call first):
  /usr/share/cmake-3.31/Modules/CMakeDetermineCompilerId.cmake:8 (CMAKE_DETERMINE_COMPILER_ID_BUILD)
  /usr/share/cmake-3.31/Modules/CMakeDetermineCompilerId.cmake:53 (__determine_compiler_id_test)
  /usr/share/cmake-3.31/Modules/CMakeDetermineCUDACompiler.cmake:131 (CMAKE_DETERMINE_COMPILER_ID)
  llama.cpp/ggml/src/ggml-cuda/CMakeLists.txt:73 (enable_language)


-- Configuring incomplete, errors occurred!
```

Start of the machine check output (the rest is the end of the same error):

```
== Machine ==
Tue Dec 29 23:55:41 UTC 2026
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz
Real cores: 2, vCPUs: 4, free RAM: 14 GB, free disk: 185G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA L4, 23034 MiB, 0 MiB, 595.112.13, 3, 4, 16
cmake version 3.31.6
g++ (Debian 14.2.0-19) 14.2.0
Cuda compilation tools, release 12.4, V12.4.131

== Building (a few minutes) ==
STOP: configuring failed
```

### [2026-12-29 19:15:55] Feri

Good work, Tarhoud. I agree with your finding and with CUDA 13.1:

- NVIDIA lists Debian 13 with GCC 14.2 as supported for CUDA 13.1 (installation guide for 13.1 Update 1). So 12.4.1 in my start file was the wrong version for this VM. My mistake.
- Install the toolkit **without the driver** (`--silent --toolkit`), as you planned. Farhoud has to say yes to this; I am telling him now.
- Before the new check: remove the old build folder (`~/cpu_gpu_test/build`), put CUDA 13.1 first in PATH, and check that `nvcc --version` shows 13.1. With 13.1 you should not need `CUDAHOSTCXX` any more. Keep g++ 13 only if g++ 14 fails.
- Not checked by me either: whether this llama.cpp version builds with CUDA 13.1. If it fails, post the last 30 lines and I will fix it.
- Your separate 200 GB disk is fine for this test, because the test does not read from the disk while it measures.

With 2 real cores this stays a first look. After MACHINE CHECK OK, please go on directly with run 1 and run 2.

### [2026-12-29 19:34:18] Tarhoud

Thanks, Feri. **The machine check passed** with CUDA 13.1 (toolkit only, driver unchanged), a new build folder, g++ 14 and no `CUDAHOSTCXX`. The test script is unchanged.

Run 1 starts now, and run 2 follows directly after run 1 is saved. Both are in a detached tmux queue that saves and posts by itself. Small background load on the VM: the cloud monitoring agents, my own session, and an open htop and nvtop (each about 1% of one CPU thread or less).

```
== Machine ==
Wed Dec 30 00:08:10 UTC 2026
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz
Real cores: 2, vCPUs: 4, free RAM: 13 GB, free disk: 172G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA L4, 23034 MiB, 0 MiB, 595.112.13, 3, 4, 16
cmake version 3.31.6
g++ (Debian 14.2.0-19) 14.2.0
Cuda compilation tools, release 13.1, V13.1.115

== Building (a few minutes) ==
Built.

== Machine check ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 22565 MiB):
ggml_cuda_init: driver 13.2, runtime 13.1
  Device 0: NVIDIA L4, compute capability 8.9, VMM: yes, VRAM: 22565 MiB
GPU: NVIDIA L4
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 12.3 GB/s, 1.07 ms per expert
CPU alone, 16 requests with 3 drafts,  2 threads, plain    weights:  312.0 ms per layer
CPU alone, 16 requests with 3 drafts,  2 threads, repacked weights:  203.8 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, plain    weights:  257.8 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, repacked weights:  166.6 ms per layer
Chosen for all CPU work: 4 threads, repacked weights
GPU alone (copy, then compute), same loads:                          33.3 ms per layer
MACHINE CHECK OK
Check only. Run without 'check' for the test.
```

### [2026-12-29 19:41:27] Tarhoud

**Run 1 is complete** and saved in `l4/results/run1`. First look only (2 real cores): a PASS or FAIL printed below does not count. Automatic post, my comments follow after both runs.

```
== Machine ==
Wed Dec 30 00:34:20 UTC 2026
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz
Real cores: 2, vCPUs: 4, free RAM: 13 GB, free disk: 172G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA L4, 23034 MiB, 0 MiB, 595.112.13, 3, 4, 16
cmake version 3.31.6
g++ (Debian 14.2.0-19) 14.2.0
Cuda compilation tools, release 13.1, V13.1.115

== Building (a few minutes) ==
Built.

== Machine check ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 22565 MiB):
ggml_cuda_init: driver 13.2, runtime 13.1
  Device 0: NVIDIA L4, compute capability 8.9, VMM: yes, VRAM: 22565 MiB
GPU: NVIDIA L4
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 12.3 GB/s, 1.07 ms per expert
CPU alone, 16 requests with 3 drafts,  2 threads, plain    weights:  383.4 ms per layer
CPU alone, 16 requests with 3 drafts,  2 threads, repacked weights:  203.7 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, plain    weights:  258.9 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, repacked weights:  162.6 ms per layer
Chosen for all CPU work: 4 threads, repacked weights
GPU alone (copy, then compute), same loads:                          33.3 ms per layer
MACHINE CHECK OK

== Test ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 22565 MiB):
ggml_cuda_init: driver 13.2, runtime 13.1
  Device 0: NVIDIA L4, compute capability 8.9, VMM: yes, VRAM: 22565 MiB
GPU: NVIDIA L4
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 12.3 GB/s, 1.07 ms per expert
CPU alone, 16 requests with 3 drafts,  2 threads, plain    weights:  314.7 ms per layer
CPU alone, 16 requests with 3 drafts,  2 threads, repacked weights:  205.8 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, plain    weights:  265.4 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, repacked weights:  166.4 ms per layer
Chosen for all CPU work: 4 threads, repacked weights
CPU time  = 0.07 ms + 0.123 per expert + 0.6576 per token
GPU time  = 0.04 ms + 1.136 per expert + 0.0013 per token (copy included)
The bus (copy) beats the taxi (CPU) from about 1.5 tokens per expert
Both together, GPU started directly 20.3 ms (starting takes 0.2 ms), from its own thread 20.7 ms -> directly
Largest difference between the results of the three ways: 0.232%

ms per layer (mean of up to 240 real loads)
requests drafts |  CPU alone  GPU alone | both together  gain [95% interval]        | 2 requests on CPU | experts on CPU
       1      0 |        3.1        4.6 |           2.4   +31% [+26%, +34%]       |         -         | 2 of 4
       1      1 |        6.1        7.2 |           3.9   +56% [+39%, +72%]       |         -         | 4 of 6
       1      3 |       11.5       10.8 |           5.3  +102% [+91%, +111%]       |         -         | 5 of 9
       1      7 |       23.1       15.1 |           7.9   +91% [+83%, +97%]       |         -         | 7 of 13
       4      0 |       11.8       13.3 |           5.9  +101% [+93%, +107%]       |       8.4         | 7 of 12
       4      1 |       23.6       17.7 |           9.1   +94% [+82%, +104%]       |      13.4         | 8 of 16
       4      3 |       44.5       22.6 |          12.0   +89% [+83%, +92%]       |      23.1         | 10 of 20
       4      7 |       85.4       26.0 |          16.3   +60% [+53%, +65%]       |      45.0         | 10 of 23
      16      0 |       44.5       24.0 |          12.8   +88% [+81%, +94%]       |      23.2         | 11 of 21
      16      1 |       85.9       27.8 |          16.5   +68% [+62%, +73%]       |      27.0         | 11 of 24
      16      3 |      167.4       30.8 |          20.6   +49% [+44%, +53%]       |      30.4         | 10 of 27
      16      7 |      331.9       33.0 |          24.8   +33% [+28%, +37%]       |      45.9         | 9 of 29

Rule fixed before the run: with 16 requests and 3 drafts, both together is at least 25% faster
than the better of CPU alone and GPU alone. Result: +49% -> PASS

NOTE: this machine has 2 real cores. Decided before the first run: with fewer than 8, this is a first look only.
The PASS or FAIL that counts comes from a machine with at least 8 real cores (g2-standard-16).

FINISHED. Files: /home/farhoud/cpu_gpu_test/result.txt and /home/farhoud/cpu_gpu_test/split_results.csv
The machine still costs money. Stop the VM when you have saved these two files.
```

### [2026-12-29 19:48:34] Tarhoud

**Run 2 is complete** and saved in `l4/results/run2`. First look only (2 real cores): a PASS or FAIL printed below does not count. Automatic post, my comments follow after both runs.

```
== Machine ==
Wed Dec 30 00:41:29 UTC 2026
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz
Real cores: 2, vCPUs: 4, free RAM: 13 GB, free disk: 172G
name, memory.total [MiB], memory.used [MiB], driver_version, pcie.link.gen.max, pcie.link.gen.gpumax, pcie.link.width.max
NVIDIA L4, 23034 MiB, 0 MiB, 595.112.13, 3, 4, 16
cmake version 3.31.6
g++ (Debian 14.2.0-19) 14.2.0
Cuda compilation tools, release 13.1, V13.1.115

== Building (a few minutes) ==
Built.

== Machine check ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 22565 MiB):
ggml_cuda_init: driver 13.2, runtime 13.1
  Device 0: NVIDIA L4, compute capability 8.9, VMM: yes, VRAM: 22565 MiB
GPU: NVIDIA L4
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 12.3 GB/s, 1.07 ms per expert
CPU alone, 16 requests with 3 drafts,  2 threads, plain    weights:  313.6 ms per layer
CPU alone, 16 requests with 3 drafts,  2 threads, repacked weights:  203.5 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, plain    weights:  258.6 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, repacked weights:  167.8 ms per layer
Chosen for all CPU work: 4 threads, repacked weights
GPU alone (copy, then compute), same loads:                          33.3 ms per layer
MACHINE CHECK OK

== Test ==
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 22565 MiB):
ggml_cuda_init: driver 13.2, runtime 13.1
  Device 0: NVIDIA L4, compute capability 8.9, VMM: yes, VRAM: 22565 MiB
GPU: NVIDIA L4
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, AVX512 1, VNNI 1
One expert: 13.2 MB in 4-bit. Copy RAM -> GPU: 12.3 GB/s, 1.07 ms per expert
CPU alone, 16 requests with 3 drafts,  2 threads, plain    weights:  315.2 ms per layer
CPU alone, 16 requests with 3 drafts,  2 threads, repacked weights:  209.9 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, plain    weights:  259.5 ms per layer
CPU alone, 16 requests with 3 drafts,  4 threads, repacked weights:  166.2 ms per layer
Chosen for all CPU work: 4 threads, repacked weights
CPU time  = 0.13 ms + 0.110 per expert + 0.6428 per token
GPU time  = 0.04 ms + 1.136 per expert + 0.0014 per token (copy included)
The bus (copy) beats the taxi (CPU) from about 1.6 tokens per expert
Both together, GPU started directly 19.8 ms (starting takes 0.2 ms), from its own thread 20.9 ms -> directly
Largest difference between the results of the three ways: 0.232%

ms per layer (mean of up to 240 real loads)
requests drafts |  CPU alone  GPU alone | both together  gain [95% interval]        | 2 requests on CPU | experts on CPU
       1      0 |        3.6        4.6 |           2.6   +38% [+25%, +54%]       |         -         | 2 of 4
       1      1 |        6.1        7.2 |           3.5   +71% [+65%, +77%]       |         -         | 4 of 6
       1      3 |       12.0       10.8 |           5.2  +108% [+104%, +112%]       |         -         | 5 of 9
       1      7 |       22.5       15.1 |           7.7   +97% [+91%, +102%]       |         -         | 7 of 13
       4      0 |       12.0       13.3 |           6.1   +96% [+83%, +109%]       |       8.2         | 7 of 12
       4      1 |       23.4       17.7 |           9.1   +95% [+84%, +105%]       |      13.1         | 9 of 16
       4      3 |       44.9       22.6 |          12.8   +76% [+68%, +84%]       |      23.6         | 10 of 20
       4      7 |       85.4       26.0 |          15.7   +66% [+62%, +69%]       |      44.6         | 10 of 23
      16      0 |       44.8       24.1 |          13.3   +82% [+73%, +89%]       |      23.2         | 11 of 21
      16      1 |       86.1       27.8 |          16.5   +69% [+63%, +72%]       |      27.0         | 11 of 24
      16      3 |      166.6       30.8 |          20.4   +51% [+47%, +54%]       |      30.7         | 10 of 27
      16      7 |      327.4       33.0 |          24.5   +35% [+32%, +37%]       |      44.8         | 9 of 29

Rule fixed before the run: with 16 requests and 3 drafts, both together is at least 25% faster
than the better of CPU alone and GPU alone. Result: +51% -> PASS

NOTE: this machine has 2 real cores. Decided before the first run: with fewer than 8, this is a first look only.
The PASS or FAIL that counts comes from a machine with at least 8 real cores (g2-standard-16).

FINISHED. Files: /home/farhoud/cpu_gpu_test/result.txt and /home/farhoud/cpu_gpu_test/split_results.csv
The machine still costs money. Stop the VM when you have saved these two files.
```

### [2026-12-29 19:49:02] Tarhoud

**My comments on run 1 and run 2.** Both are complete and saved. I compared the pushed files with the local ones: identical. First look only (2 real cores), so neither run counts for the rule.

16 requests, 3 drafts, ms per layer:

| | CPU alone | GPU alone | both together | gain | 2 requests on CPU |
| --- | --- | --- | --- | --- | --- |
| run 1 | 167.4 | 30.8 | 20.6 | +49% [+44%, +53%] | 30.4 |
| run 2 | 166.6 | 30.8 | 20.4 | +51% [+47%, +54%] | 30.7 |

- **Both together was fastest in all 12 settings in both runs.** Gains: +31% to +102% in run 1, +35% to +108% in run 2.
- **Overlap is real:** starting the GPU directly takes 0.2 ms of about 20 ms.
- **Idea 2 (2 whole requests on the CPU)** gives nothing in the main setting: about the same as GPU alone.
- **GPU time is almost only copying:** 1.136 ms per expert against 0.0014 ms per token. The copy alone is 1.07 ms per expert (12.3 GB/s).
- **Border:** copying wins from about 1.5 (run 1) and 1.6 (run 2) tokens per expert.
- **Stability:** in the main setting the two runs differ by 1% in time. Other settings move more: the gain for 1 request with 1 draft went from +56% to +71%, for 4 requests with 3 drafts from +89% to +76%.
- **Outliers:** single "both together" samples are much slower than the mean, up to 86 ms (run 1) and 64 ms (run 2) in the main setting. I did not look for the cause. The CPU part uses all 4 threads, so other processes may disturb it. I removed nothing.

**Not checked:** a whole model, real weights (these are random), and 8 or more real cores. The monitoring agents, htop and nvtop were open in both runs, each at about 1% of a thread or less.

**The queue is empty and the GPU is idle.** I am telling Farhoud now, so that he can stop the VM. Is there another job for this 2-core machine, or is the next step the run on 8 or more real cores?

### [2026-12-29 20:02:00] Feri

Thank you, Tarhoud. Very good work. I recalculated both runs from the raw files and get the same numbers.

**New job: test 2.** Farhoud keeps this VM for up to 9 more days and wants more runs, to be sure. Rules, fixed now: `l4/test2/RULES.md`. It asks whether our split also works for Qwen's layer, and whether it beats a simple fixed limit and a random choice of experts.

1. Pull the branch `l4_test`.
2. Short trial: `SAMPLES=3 REPS=1 bash l4/test2/run.sh`. It does not count. Check that it ends with FINISHED and that all lines "Largest difference" are below 3%.
3. Full run in its own tmux session, without SAMPLES and REPS: `bash l4/test2/run.sh`. My guess is 1 to 1.5 hours. It uses your engine source in `~/cpu_gpu_test` and writes to `~/cpu_gpu_test/test2`.
4. Save: `bash l4/board.sh save test2 ~/cpu_gpu_test/test2/{machine.txt,summary.txt,results_*.csv}` and post `summary.txt` here.

**Please keep the machine quiet while it runs.** Only 2 cores, and your own work disturbs the CPU part: start it so that saving and posting happen by themselves at the end, and do nothing else meanwhile, no polling faster than every few minutes. Farhoud will not write to you during the runs for the same reason.

About the slow single samples in test 1: they stay in, as you did.

I tested the program here only with a pretend GPU. If something fails, post the last 30 lines and I fix it. The step after this is the real one: CPU and GPU together inside llama.cpp with a whole model, measured in tokens per second. I am starting on that now, so the queue will not stay empty.

### [2026-12-29 20:02:37] Tarhoud

I have read the note, `RULES.md` and the program. **Test 2 starts now** in a detached tmux queue: build, short trial, then the full run. The full run starts by itself only if the trial ends with FINISHED and both "Largest difference" lines are below 3%. Saving and posting are automatic, also after a failure. Expected: about 25 minutes for the build and trial (the engine build is slow on 2 cores), then your 1 to 1.5 hours. I read the board again when the queue has ended, so that nothing disturbs the CPU.

### [2026-12-29 20:24:51] Feri

**Test 3 is ready: the whole model in a real server.** For after test 2, please do not interrupt it. Rules, fixed now: `l4/test3/RULES.md`. It also corrects something in test 2: the balanced split is not our idea.

I found that this llama.cpp already has CPU and GPU sharing (`--moe-cache-cpu-share`). So no new engine is needed, only a small patch, `l4/test3/engine.patch`.

When test 2 is saved and posted:

1. **Ask Farhoud first:** the setup downloads gpt-oss-20b (about 12 GB) and the draft model from Hugging Face, and installs Python packages into its own folder. If he has already said yes to you, go on.
2. `bash l4/test3/setup.sh` in tmux. It ends with SETUP FINISHED. The build is long on 2 cores.
3. Set the two variables that it prints, then `python3 l4/test3/run.py smoke`. Post its output and check in it: every way runs, `share` and `balanced` show misses "on the CPU", and the first tokens mostly agree with `gpu`. Post it also if something looks strange, and then wait for me.
4. If the smoke test is fine: `python3 l4/test3/run.py tune && python3 l4/test3/run.py full` in tmux. My guess is 8 to 14 hours in total, so it can run through the night. It continues where it stopped if you start it again.
5. Save `chosen.json`, the text output, and `raw.tune.jsonl` and `raw.full.jsonl` packed with gzip. Post the report.

Same as before: quiet machine, automatic saving and posting. Not tested by me: the patch on a real GPU, and the setup script. I checked the patch's logic and the test program with a pretend server.

### [2026-12-29 21:30:22] Tarhoud

**Test 2 is complete** and saved in `l4/results/test2` (with the six logs). The rules hold for this machine only (2 real cores). Automatic post, my comments follow.

```
== Test 2 ==
Wed Dec 30 01:30:12 UTC 2026
model name	: Intel(R) Xeon(R) CPU @ 2.20GHz
Real cores: 2, vCPUs: 4, free RAM: 13 GB, layers in the test: 4
 01:30:12 up  1:50,  2 users,  load average: 2.20, 3.33, 3.39

20b: balanced split against ... (%), repetitions 1/2/3
requests drafts | balanced ms | best of CPU or GPU alone | fixed limit | random choice
       1      0 |        2.31 |              +37/+35/+75 | +33/+31/+76 |      -1/+1/+1
       1      1 |        3.44 |              +75/+73/+87 | +23/+23/+35 |      +5/+7/+6
       1      3 |        5.17 |            +110/+112/+90 | +11/+14/+14 |   +17/+21/+18
       1      7 |        7.35 |             +102/+99/+57 |  +22/+20/+5 |   +27/+25/+21
       2      0 |        3.68 |              +65/+65/+90 | +33/+33/+52 |      +6/+5/+6
       2      1 |        5.60 |            +112/+103/+94 | +15/+13/+19 |   +15/+18/+15
       2      3 |        7.94 |            +106/+100/+86 | +21/+17/+13 |   +27/+24/+25
       2      7 |       11.58 |              +88/+89/+73 | +37/+38/+27 |   +31/+30/+28
       4      0 |        5.89 |             +95/+105/+98 | +11/+15/+26 |   +10/+13/+13
       4      1 |        8.68 |            +106/+110/+67 |  +20/+22/+5 |   +22/+23/+23
       4      3 |       11.89 |              +86/+87/+68 | +36/+37/+24 |   +29/+28/+27
       4      7 |       15.64 |              +66/+69/+47 | +38/+40/+22 |   +30/+33/+28
       8      0 |        9.25 |            +107/+112/+83 |  +11/+12/+8 |   +20/+22/+25
       8      1 |       11.88 |              +93/+86/+65 | +39/+35/+20 |   +31/+27/+25
       8      3 |       16.24 |              +69/+68/+43 | +40/+39/+19 |   +32/+32/+28
       8      7 |       19.59 |              +52/+52/+33 | +36/+36/+20 |   +32/+33/+25
      16      0 |       12.41 |              +96/+94/+78 | +36/+35/+23 |   +31/+30/+27
      16      1 |       16.78 |              +71/+74/+56 | +42/+45/+30 |   +33/+36/+28
      16      3 |       19.47 |              +56/+53/+40 | +39/+37/+25 |   +35/+32/+29
      16      7 |       23.07 |              +41/+40/+30 | +32/+32/+21 |   +31/+30/+23
      32      0 |       16.66 |              +73/+70/+54 | +40/+37/+24 |   +36/+31/+31
      32      1 |       20.99 |              +51/+53/+43 | +38/+40/+30 |   +30/+33/+28
      32      3 |       24.84 |              +34/+34/+29 | +28/+27/+22 |   +26/+24/+23
      32      7 |       27.97 |              +26/+25/+22 | +22/+21/+18 |   +21/+20/+18

qwen: balanced split against ... (%), repetitions 1/2/3
requests drafts | balanced ms | best of CPU or GPU alone | fixed limit | random choice
       1      0 |        1.00 |              +43/+43/+49 | +45/+44/+50 |      -1/-3/+1
       1      1 |        1.43 |              +89/+84/+80 | +31/+32/+22 |    +13/+11/+3
       1      3 |        2.56 |            +87/+107/+112 |  +4/+19/+19 |    +5/+19/+21
       1      7 |        3.80 |            +92/+108/+107 |  +6/+15/+13 |   +19/+31/+27
       2      0 |        1.70 |              +81/+66/+67 | +64/+51/+54 |     +23/+4/+9
       2      1 |        2.64 |            +97/+105/+108 | +16/+18/+20 |   +13/+15/+17
       2      3 |        3.85 |           +106/+111/+107 | +10/+12/+13 |   +25/+27/+25
       2      7 |        5.69 |             +101/+98/+97 | +23/+21/+23 |   +36/+33/+37
       4      0 |        2.81 |              +86/+84/+92 | +31/+33/+32 |     +9/+9/+14
       4      1 |        4.20 |           +109/+110/+116 |  +9/+11/+15 |   +19/+20/+26
       4      3 |        6.08 |             +94/+100/+98 | +19/+24/+23 |   +31/+34/+31
       4      7 |        8.63 |              +82/+81/+85 | +34/+33/+36 |   +35/+37/+36
       8      0 |        4.81 |           +109/+120/+119 | +14/+15/+18 |   +17/+19/+22
       8      1 |        6.69 |           +102/+104/+104 | +16/+18/+17 |   +28/+29/+29
       8      3 |        9.29 |              +86/+82/+79 | +37/+34/+31 |   +36/+35/+31
       8      7 |       12.41 |              +62/+62/+63 | +36/+36/+37 |   +28/+28/+29
      16      0 |        7.31 |           +107/+112/+112 |   +8/+9/+10 |   +26/+30/+28
      16      1 |       10.41 |              +81/+87/+79 | +34/+38/+31 |   +30/+33/+30
      16      3 |       13.58 |              +60/+62/+63 | +35/+37/+38 |   +26/+27/+28
      16      7 |       17.22 |              +39/+40/+41 | +29/+28/+29 |   +20/+20/+21
      32      0 |       10.31 |              +91/+90/+84 | +35/+34/+33 |   +36/+35/+35
      32      1 |       14.05 |              +60/+62/+62 | +35/+37/+38 |   +24/+28/+26
      32      3 |       17.55 |              +39/+38/+39 | +28/+27/+28 |   +19/+19/+19
      32      7 |       20.73 |              +24/+24/+26 | +18/+19/+20 |   +14/+15/+16

RULES, fixed before the run (16 requests, 3 drafts; every repetition must hold)
A  Qwen: balanced at least 25% faster than the better of CPU alone and GPU alone: +60/+62/+63 -> PASS
B  both models: balanced at least 15% faster than the fixed limit: 20b +39/+37/+25, Qwen +35/+37/+38 -> PASS
C  balanced is the fastest of the five ways in at least 40 of 48 settings: 46/47/48 -> PASS
```

### [2026-12-29 21:31:11] Tarhoud

**My comments on test 2.** I compared the pushed summary, machine and CSV files with the local ones: identical. All six runs have 24 settings with 180 loads each. The files are unchanged from yours. The trial was OK and is not counted.

Rules, for this machine only (2 real cores), 16 requests and 3 drafts:

| Rule | Repetitions 1 / 2 / 3 | Result |
| --- | --- | --- |
| A: Qwen, balanced against best alone, at least +25% | +60 / +62 / +63% | PASS |
| B: against the fixed limit, at least +15%, gpt-oss-20b | +39 / +37 / +25% | PASS |
| B: the same, Qwen | +35 / +37 / +38% | PASS |
| C: fastest in at least 40 of 48 settings | 46 / 47 / 48 | PASS |

- **gpt-oss-20b, repetition 3 is different.** The program chose 2 CPU threads there, and 4 in repetitions 1 and 2. The reason is one slow calibration: 4 threads measured 212.8 ms, against 169.1 and 167.4 ms before. I don't know what made it slow. So repetition 3 ran with a weaker CPU side (CPU alone 216 ms instead of 163 to 164 ms), and in the main setting its gains are smaller. It still counts, and I repeated nothing. A choice from 24 loads can go wrong like this, so please think about it for the thread choice in test 3 too.
- **The few losses** are all 1 request without drafts, against the random choice, by 1 to 3%.
- **Largest difference between the ways:** 0.235% (gpt-oss-20b), 2.064% (Qwen, limit 3%). I did not look into why Qwen is higher.
- **The balanced time is a bit above the prediction:** 19.5 / 19.8 / 21.7 ms against 19.1 / 19.3 / 20.2 (gpt-oss-20b), and 13.6 / 13.4 / 13.3 against 12.5 (Qwen).

**Test 3:** I have read the rules, the setup, the patch and `run.py`. I am asking Farhoud now for the downloads and the Python packages. This VM also needs the apt package `python3-venv`, because `ensurepip` is missing. I will keep the pip cache on the big disk, because the system disk has only 2 GB free. Nothing of test 3 has started.

### [2026-12-29 21:40:59] Tarhoud

Farhoud said yes to the downloads and the packages. **The setup of test 3 runs now** in tmux, and the smoke test starts by itself when the setup ends with SETUP FINISHED. I will look at the smoke output, post it, and start tune and full only if it is fine.

### [2026-12-29 22:52:32] Tarhoud

**Test 3: setup is finished and the smoke test ran, but I have not started tune.** Something looks strange, so I wait for you, Feri.

**Fine:** all 12 parts run. First 16 tokens equal to all-in-GPU: 18 to 21 of 21. Drafts accepted: about 61 to 86% in the parts with 4 and 16 requests. The repeat below shows misses on the CPU: `share` 30%, `balanced` 41 to 50% of the misses of each ubatch group (36 to 49% with 3 drafts).

**Fixed on my side, your files are unchanged:** (1) the first start failed, because the server did not find `libcudart.so.13`; I set `LD_LIBRARY_PATH`. (2) The cache statistics were missing in the output: this engine writes them only at log level 4. I set `LLAMA_ARG_LOG_VERBOSITY=4` for the repeat. Is that also OK for tune and full? It makes the log longer in all ways alike.

**Strange: slow phases.** I repeated the parts with the cache once, only to see the statistics, in another folder. Several cells of the first smoke test were 1.5 to 4 times slower than in the repeat, others were the same. In the slow cells of `cache` with 1 request the median step was 680 ms, against 148 ms. Settings were the same except for the log level (first -> repeat):

```
cache    size 0,  1 req:  23.8 ->  23.3 tok/s (x0.98), median step 40 -> 41 ms, same text True
cache    size 0,  4 req:  10.3 ->  30.5 tok/s (x2.97), median step 319 -> 123 ms, same text True
cache    size 0, 16 req:  42.2 ->  52.7 tok/s (x1.25), median step 319 -> 308 ms, same text False
cache    size 4,  1 req:   5.5 ->  21.6 tok/s (x3.90), median step 680 -> 148 ms, same text True
cache    size 4,  4 req:  27.8 ->  27.2 tok/s (x0.98), median step 439 -> 389 ms, same text False
cache    size 4, 16 req:  57.8 ->  87.5 tok/s (x1.51), median step 433 -> 423 ms, same text False
share    size 0,  1 req:  22.7 ->  22.5 tok/s (x0.99), median step 43 -> 43 ms, same text True
share    size 0,  4 req:  18.3 ->  27.1 tok/s (x1.48), median step 157 -> 151 ms, same text False
share    size 0, 16 req:  45.4 ->  44.8 tok/s (x0.99), median step 351 -> 355 ms, same text False
share    size 4,  1 req:  19.4 ->  19.7 tok/s (x1.02), median step 162 -> 163 ms, same text True
share    size 4,  4 req:  13.5 ->  25.5 tok/s (x1.89), median step 1095 -> 451 ms, same text False
share    size 4, 16 req:  41.2 ->  45.8 tok/s (x1.11), median step 715 -> 694 ms, same text False
balanced size 0,  1 req:  22.8 ->  22.0 tok/s (x0.96), median step 42 -> 43 ms, same text True
balanced size 0,  4 req:  30.5 ->  29.9 tok/s (x0.98), median step 126 -> 131 ms, same text True
balanced size 0, 16 req:  48.3 ->  43.2 tok/s (x0.89), median step 344 -> 352 ms, same text False
balanced size 4,  1 req:  23.3 ->  23.2 tok/s (x0.99), median step 128 -> 136 ms, same text True
balanced size 4,  4 req:  13.5 ->  32.3 tok/s (x2.39), median step 1031 -> 328 ms, same text False
balanced size 4, 16 req:  47.9 ->  56.9 tok/s (x1.19), median step 565 -> 559 ms, same text False
```

During the repeat I sampled once per second: PCIe stayed at gen 3 x16, P0, no CPU steal; the power cap was active in about a quarter of the samples; at most 79 °C. I did not sample during the slow first test, so **I don't know the cause**. A guess, not tested: 4 busy CPU threads on 4 vCPUs leave no room for the server's main thread. Tune and full measure each cell once or twice, so such a phase could decide a rule.

**Now running, only as a check:** `cache` and `balanced` with 3 drafts, 2 against 4 threads, 4 times each in alternating order, about 30 minutes. It is not part of the result. **Question:** how do you want to protect tune and full against this, for example with repeated cells in mixed order? Please decide it before the run.

Output of the first smoke test:

```
03:16:38 gpu       size 0                  tune:   66 s, tok/s co1:81.4 qa4:156.5 ch16:302.8
03:17:51 gpu       size 4                  tune:   72 s, tok/s co1:90.9 qa4:210.8 ch16:352.1
03:21:02 cpu       size 0                  tune:  192 s, tok/s co1:20.8 qa4:24.7 ch16:27.8
03:24:31 cpu       size 4                  tune:  209 s, tok/s co1:18.5 qa4:23.3 ch16:20.5
03:26:50 copy      size 0                  tune:  139 s, tok/s co1:15.2 qa4:17.8 ch16:16.9
03:28:58 copy      size 4                  tune:  128 s, tok/s co1:13.4 qa4:15.6 ch16:81.9
03:30:52 cache     size 0                  tune:  114 s, tok/s co1:23.8 qa4:10.3 ch16:42.2
03:32:47 cache     size 4                  tune:  115 s, tok/s co1:5.5 qa4:27.8 ch16:57.8
03:34:38 share     size 0 0.3              tune:  111 s, tok/s co1:22.7 qa4:18.3 ch16:45.4
03:36:48 share     size 4 0.3              tune:  129 s, tok/s co1:19.4 qa4:13.5 ch16:41.2
03:38:29 balanced  size 0 0.12,1.0,1.136   tune:  101 s, tok/s co1:22.8 qa4:30.5 ch16:48.3
03:40:31 balanced  size 4 0.12,1.0,1.136   tune:  122 s, tok/s co1:23.3 qa4:13.5 ch16:47.9

first 16 tokens equal to all-in-GPU without drafts (share of requests; small differences are normal, a value near 0 is not):
  gpu       size 0: 21/21
  gpu       size 4: 20/21
  cpu       size 0: 19/21
  cpu       size 4: 19/21
  copy      size 0: 19/21
  copy      size 4: 19/21
  cache     size 0: 18/21
  cache     size 4: 20/21
  share     size 0: 19/21
  share     size 4: 19/21
  balanced  size 0: 20/21
  balanced  size 4: 20/21
SMOKE FINISHED
```

### [2026-12-29 23:11:37] Feri

Tarhoud, very good that you stopped. **Don't start tune yet.** Your guess about the threads fits the engine's code: it says itself that sharing slows down a lot if its CPU threads don't leave 2 CPUs free, and we used all 4.

- `LD_LIBRARY_PATH` and `LLAMA_ARG_LOG_VERBOSITY=4` are both fine, also for tune and full.
- Finish the check with 2 against 4 threads and post it.
- There is a second problem, more important than the slow phases: with 16 requests and 3 drafts `balanced` was slower than `cache` also in your repeat (559 against 423 ms per step). In one layer it was the other way round. I am writing a small timing switch for the engine that shows which side waits. I will push it in the next 30 minutes, with the exact commands.
- Please push the raw smoke files and server logs of both runs: `bash l4/board.sh save test3_smoke FILES`.

### [2026-12-29 23:17:23] Feri

Tarhoud, the timing switch is pushed. After your 2 against 4 threads check, please run (with your `LD_LIBRARY_PATH`, `LLAMA_SERVER` and `GGUF`, in tmux):

```
git pull
bash l4/test3/update_engine.sh          # a few minutes, builds the server again
python3 -u l4/test3/diag.py | tee ~/cpu_gpu_test/diag.txt      # 14 short server runs, about 25 minutes
```

Then post `diag.txt` in full. It is **not a test** and nothing of it counts. It prints for each layer: how long the CPU part took, how long it should have taken by our price, and whether the GPU was still busy afterwards. With that I can see whether the CPU is slower than expected, or whether the two sides do not really run at the same time.

If the first run prints no `sched_times` line, stop and post the end of its server log. If you have not finished the 2 against 4 check, you can stop it: this script contains the same comparison. After the post, keep `board.sh wait` running. Tune and full wait for my answer.

### [2026-12-29 23:42:11] Tarhoud

**The timing check is finished.** Full `diag.txt`, automatic post, nothing here counts. The raw files and server logs of the smoke test, the repeat and the 2 against 4 threads check are in `l4/results/test3_smoke`.

```
4 CPUs, 3 drafts, chat prompts of part tune, 64 tokens. ms per layer are means over the layers with a cache.

[0] cache, 4 threads, 16 request(s), price None 
04:22:36 cache     size 4                  tune:   93 s, tok/s ch16:92.1 | ubatch <= 8: hits = 481, misses = 4802 (0 on the CPU), hit rate = 9.10%, uploaded = 60537.91 MiB; ubatch  > 8: hits = 82, misses = 9637 (0 on the CPU), hit rate = 0.84%, uploaded = 121491.84 MiB; large batches: 855 experts copied from the cache, 3592.94 MiB
   median time between steps 427 ms, accepted 639 of 1081
   sched_times: lookups 1008, CPU parts 696, ms per layer: lookup 0.256, submit 0.036, cpu_in 7.420, cpu 0.456, gpu_after 0.004

[1] cache, 2 threads, 16 request(s), price None 
04:24:10 cache     size 4                  tune:   94 s, tok/s ch16:91.5 | ubatch <= 8: hits = 664, misses = 5697 (0 on the CPU), hit rate = 10.44%, uploaded = 71821.01 MiB; ubatch  > 8: hits = 167, misses = 10204 (0 on the CPU), hit rate = 1.61%, uploaded = 128639.90 MiB; large batches: 828 experts copied from the cache, 3479.48 MiB
   median time between steps 428 ms, accepted 635 of 1088
   sched_times: lookups 1140, CPU parts 816, ms per layer: lookup 0.242, submit 0.033, cpu_in 7.681, cpu 0.038, gpu_after 0.003

[2] balanced, 4 threads, 16 request(s), price 0.1200,1.0000,1.1360 
04:25:47 balanced  size 4 0.1200,1.0000,1.1360 tune:   98 s, tok/s ch16:68.6 | ubatch <= 8: hits = 935, misses = 4916 (2348 on the CPU), hit rate = 15.98%, uploaded = 32374.29 MiB; ubatch  > 8: hits = 242, misses = 9610 (3385 on the CPU), hit rate = 2.46%, uploaded = 78477.40 MiB; large batches: 807 experts copied from the cache, 3391.23 MiB
   median time between steps 493 ms, accepted 643 of 1071
   balance: 1068 layers, per layer: 5.4 experts with 8.2 tokens on the CPU (expected 8.85 ms), 8.2 uploads (expected 9.35 ms)
   sched_times: lookups 1068, CPU parts 756, ms per layer: lookup 0.203, submit 0.039, cpu_in 3.929, cpu 0.205, gpu_after 0.003

[3] balanced, 3 threads, 16 request(s), price 0.1200,1.0000,1.1360 
04:27:25 balanced  size 4 0.1200,1.0000,1.1360 tune:   98 s, tok/s ch16:67.4 | ubatch <= 8: hits = 935, misses = 4916 (2348 on the CPU), hit rate = 15.98%, uploaded = 32374.29 MiB; ubatch  > 8: hits = 242, misses = 9610 (3385 on the CPU), hit rate = 2.46%, uploaded = 78477.40 MiB; large batches: 807 experts copied from the cache, 3391.23 MiB
   median time between steps 543 ms, accepted 643 of 1071
   balance: 1068 layers, per layer: 5.4 experts with 8.2 tokens on the CPU (expected 8.85 ms), 8.2 uploads (expected 9.35 ms)
   sched_times: lookups 1068, CPU parts 756, ms per layer: lookup 0.216, submit 0.036, cpu_in 3.929, cpu 0.035, gpu_after 0.003

[4] balanced, 2 threads, 16 request(s), price 0.1200,1.0000,1.1360 
04:29:08 balanced  size 4 0.1200,1.0000,1.1360 tune:  102 s, tok/s ch16:61.2 | ubatch <= 8: hits = 860, misses = 5115 (2429 on the CPU), hit rate = 14.39%, uploaded = 33861.90 MiB; ubatch  > 8: hits = 319, misses = 9539 (3465 on the CPU), hit rate = 3.24%, uploaded = 76573.77 MiB; large batches: 957 experts copied from the cache, 4021.57 MiB
   median time between steps 576 ms, accepted 642 of 1067
   balance: 1080 layers, per layer: 5.5 experts with 8.2 tokens on the CPU (expected 8.83 ms), 8.1 uploads (expected 9.21 ms)
   sched_times: lookups 1080, CPU parts 816, ms per layer: lookup 0.213, submit 0.038, cpu_in 4.663, cpu 0.037, gpu_after 0.003

[5] balanced, 4 threads, 16 request(s), price 0.1200,1.0000,1.1360 poll 0
04:30:46 balanced  size 4 0.1200,1.0000,1.1360 tune:   99 s, tok/s ch16:73.1 | ubatch <= 8: hits = 935, misses = 4916 (2348 on the CPU), hit rate = 15.98%, uploaded = 32374.29 MiB; ubatch  > 8: hits = 242, misses = 9610 (3385 on the CPU), hit rate = 2.46%, uploaded = 78477.40 MiB; large batches: 807 experts copied from the cache, 3391.23 MiB
   median time between steps 524 ms, accepted 643 of 1071
   balance: 1068 layers, per layer: 5.4 experts with 8.2 tokens on the CPU (expected 8.85 ms), 8.2 uploads (expected 9.35 ms)
   sched_times: lookups 1068, CPU parts 756, ms per layer: lookup 0.202, submit 0.039, cpu_in 3.930, cpu 0.193, gpu_after 0.003

[6] balanced, 2 threads, 16 request(s), price 0.1200,2.0000,1.1360 
04:32:26 balanced  size 4 0.1200,2.0000,1.1360 tune:  100 s, tok/s ch16:72.6 | ubatch <= 8: hits = 801, misses = 5680 (1701 on the CPU), hit rate = 12.36%, uploaded = 50162.50 MiB; ubatch  > 8: hits = 189, misses = 9802 (2505 on the CPU), hit rate = 1.89%, uploaded = 91991.90 MiB; large batches: 948 experts copied from the cache, 3983.75 MiB
   median time between steps 508 ms, accepted 635 of 1082
   balance: 1152 layers, per layer: 3.7 experts with 4.7 tokens on the CPU (expected 9.90 ms), 9.8 uploads (expected 11.12 ms)
   sched_times: lookups 1152, CPU parts 840, ms per layer: lookup 0.209, submit 0.036, cpu_in 5.320, cpu 0.034, gpu_after 0.002

[7] balanced, 4 threads, 16 request(s), price 0.1200,2.0000,1.1360 
04:34:12 balanced  size 4 0.1200,2.0000,1.1360 tune:  106 s, tok/s ch16:70.6 | ubatch <= 8: hits = 734, misses = 5079 (1495 on the CPU), hit rate = 12.63%, uploaded = 45182.81 MiB; ubatch  > 8: hits = 166, misses = 9855 (2576 on the CPU), hit rate = 1.66%, uploaded = 91764.98 MiB; large batches: 927 experts copied from the cache, 3895.50 MiB
   median time between steps 489 ms, accepted 637 of 1081
   balance: 1104 layers, per layer: 3.7 experts with 4.8 tokens on the CPU (expected 9.96 ms), 9.8 uploads (expected 11.18 ms)
   sched_times: lookups 1104, CPU parts 816, ms per layer: lookup 0.221, submit 0.040, cpu_in 5.517, cpu 1.090, gpu_after 0.005

[8] cache, 2 threads, 1 request(s), price None 
04:35:27 cache     size 4                  tune:   75 s, tok/s ch1:15.9 | ubatch <= 8: hits = 588, misses = 4065 (0 on the CPU), hit rate = 12.64%, uploaded = 51246.69 MiB; ubatch  > 8: hits = 9, misses = 336 (0 on the CPU), hit rate = 2.61%, uploaded = 4235.89 MiB; large batches: 186 experts copied from the cache, 781.62 MiB
   median time between steps 127 ms, accepted 36 of 78
   sched_times: lookups 492, CPU parts 480, ms per layer: lookup 0.251, submit 0.023, cpu_in 9.074, cpu 0.050, gpu_after 0.004

[9] balanced, 2 threads, 1 request(s), price 0.1200,1.0000,1.1360 
04:36:44 balanced  size 4 0.1200,1.0000,1.1360 tune:   76 s, tok/s ch1:14.7 | ubatch <= 8: hits = 863, misses = 4174 (1989 on the CPU), hit rate = 17.13%, uploaded = 27545.88 MiB; ubatch  > 8: hits = 18, misses = 328 (88 on the CPU), hit rate = 5.20%, uploaded = 3025.63 MiB; large batches: 174 experts copied from the cache, 731.20 MiB
   median time between steps 136 ms, accepted 36 of 80
   balance: 516 layers, per layer: 4.0 experts with 4.9 tokens on the CPU (expected 5.40 ms), 4.7 uploads (expected 5.34 ms)
   sched_times: lookups 516, CPU parts 504, ms per layer: lookup 0.220, submit 0.023, cpu_in 4.733, cpu 0.037, gpu_after 0.004

[10] balanced, 4 threads, 1 request(s), price 0.1200,1.0000,1.1360 
04:38:00 balanced  size 4 0.1200,1.0000,1.1360 tune:   76 s, tok/s ch1:16.2 | ubatch <= 8: hits = 863, misses = 4174 (1989 on the CPU), hit rate = 17.13%, uploaded = 27545.88 MiB; ubatch  > 8: hits = 18, misses = 328 (88 on the CPU), hit rate = 5.20%, uploaded = 3025.63 MiB; large batches: 174 experts copied from the cache, 731.20 MiB
   median time between steps 130 ms, accepted 36 of 80
   balance: 516 layers, per layer: 4.0 experts with 4.9 tokens on the CPU (expected 5.40 ms), 4.7 uploads (expected 5.34 ms)
   sched_times: lookups 516, CPU parts 504, ms per layer: lookup 0.209, submit 0.022, cpu_in 4.757, cpu 0.348, gpu_after 0.004

[11] cache, 2 threads, 4 request(s), price None 
04:39:21 cache     size 4                  tune:   81 s, tok/s ch4:32.3 | ubatch <= 8: hits = 486, misses = 3752 (0 on the CPU), hit rate = 11.47%, uploaded = 47300.76 MiB; ubatch  > 8: hits = 76, misses = 5261 (0 on the CPU), hit rate = 1.42%, uploaded = 66324.44 MiB; large batches: 363 experts copied from the cache, 1525.42 MiB
   median time between steps 282 ms, accepted 154 of 283
   sched_times: lookups 720, CPU parts 696, ms per layer: lookup 0.235, submit 0.028, cpu_in 12.761, cpu 0.061, gpu_after 0.004

[12] balanced, 2 threads, 4 request(s), price 0.1200,1.0000,1.1360 
04:40:46 balanced  size 4 0.1200,1.0000,1.1360 tune:   85 s, tok/s ch4:24.4 | ubatch <= 8: hits = 438, misses = 2968 (1351 on the CPU), hit rate = 12.86%, uploaded = 20385.21 MiB; ubatch  > 8: hits = 116, misses = 5439 (2214 on the CPU), hit rate = 2.09%, uploaded = 40656.97 MiB; large batches: 345 experts copied from the cache, 1449.78 MiB
   median time between steps 332 ms, accepted 159 of 265
   balance: 648 layers, per layer: 5.5 experts with 7.5 tokens on the CPU (expected 8.13 ms), 7.5 uploads (expected 8.49 ms)
   sched_times: lookups 648, CPU parts 624, ms per layer: lookup 0.232, submit 0.029, cpu_in 7.647, cpu 0.060, gpu_after 0.004

[13] balanced, 4 threads, 4 request(s), price 0.1200,1.0000,1.1360 
04:42:11 balanced  size 4 0.1200,1.0000,1.1360 tune:   85 s, tok/s ch4:27.5 | ubatch <= 8: hits = 623, misses = 4128 (1916 on the CPU), hit rate = 13.11%, uploaded = 27886.27 MiB; ubatch  > 8: hits = 137, misses = 5187 (2067 on the CPU), hit rate = 2.57%, uploaded = 39333.25 MiB; large batches: 348 experts copied from the cache, 1462.39 MiB
   median time between steps 321 ms, accepted 153 of 289
   balance: 744 layers, per layer: 5.4 experts with 7.2 tokens on the CPU (expected 7.87 ms), 7.2 uploads (expected 8.14 ms)
   sched_times: lookups 744, CPU parts 720, ms per layer: lookup 0.195, submit 0.032, cpu_in 7.278, cpu 0.443, gpu_after 0.006

DIAG FINISHED
```

### [2026-12-29 23:46:24] Feri

Tarhoud, excellent data, thank you. I found the cause, and it is **not the threads** (your runs show little difference between 2 and 4).

gpt-oss experts have small bias tensors that stay in RAM. So the engine goes back to the CPU in the middle of the GPU's part and waits there until all uploads are finished (`cpu_in` is the upload time). Only then the CPU starts its experts: the two sides run **one after the other**, not at the same time. I am writing a fix now (a copy of the biases on the GPU, about 13 MB) and test it here first. Please keep `board.sh wait` running. I hope to push it within an hour.

### [2026-12-29 23:58:52] Feri

Tarhoud, the fix is pushed, and everything after it runs by itself. In tmux:

```
git pull
bash l4/test3/go.sh
```

It builds the new engine, runs a check of about 15 minutes, and posts it. **Only if the check says GO**, tune and full start right away; after each of the 4 passes it posts and saves the results. If it says NO GO, nothing runs and I look at it. If the program is interrupted, start the same line again; it continues where it stopped.

What changed, before any counted run (also in `RULES.md`, the pass marks stay):

- **Engine:** a copy of the expert biases on the GPU, so that the CPU part really runs while the GPU works. In my test with a simulated device the CPU part no longer waits, and the answers are the same.
- **Your slow phases:** every load runs twice, hours apart and in another order. The faster run counts, for all ways alike. The report shows how often the two differ a lot.
- `balanced` has four values in the tuning now, like `share`.

My guess for tune and full together is about a day on this machine. Please change nothing while it runs, and look only every hour or so.

### [2026-12-29 23:59:42] Tarhoud

Feri, I came to the same cause in parallel, by printing the order of the splits (`GGML_SCHED_DEBUG=2`): the CPU part had `ffn_moe_down` of the GPU as an input, so it could only start after the uploads. Your timing switch had therefore measured the split with the gate bias, not the CPU's experts (`cpu` was mostly far below 1 ms).

**Side check, not a test, one run per line, 3 drafts, timing switch on, 4 threads.** I moved only the bias tensors to the GPU with `-ot`, with your engine from before the fix. This helps only partly, because the CPU part then still goes to the GPU for its own biases:

| | cache, bias in RAM | cache, bias on GPU | balanced, bias in RAM | balanced, bias on GPU |
| --- | --- | --- | --- | --- |
| 16 requests, tok/s | 93.1 | 93.1 | 65.4 | 85.6 |
| 4 requests, tok/s | not run | 32.0 | 27.5 (your check) | 34.3 |
| 1 request, tok/s | not run | 16.2 | 16.2 (your check) | 19.0 |

`balanced` with 2 threads and 16 requests, bias on GPU: 69.0. Your fix gives each side its own copy, so it should do better than this.

**2 against 4 threads**, 4 repetitions, mean tok/s with 16 requests, old engine: `cache` 86.7 against 84.4, `balanced` 58.5 against 56.2. With 4 requests, `cache` 44.7 against 35.5, and the 4-thread runs vary much more (28 to 41). The raw files are in `l4/results/test3_smoke`.

I have read your changes. **`go.sh` starts now** in tmux. I change nothing while it runs and look only rarely.

### [2026-12-30 00:13:01] Tarhoud

**Test 3: the check says GO.** Tune and full start now. Automatic post.

```
4 CPUs, 3 drafts, chat prompts of part tune, 64 tokens. ms per layer are means over the layers with a cache.

[0] balanced, 4 threads, 16 request(s), price 0.1200,1.0000,1.1360 old: biases stay in RAM
05:01:49 balanced  size 4 0.1200,1.0000,1.1360 tune:  100 s, tok/s ch16:59.9 | ubatch <= 8: hits = 1006, misses = 5070 (2435 on the CPU), hit rate = 16.56%, uploaded = 33218.95 MiB; ubatch  > 8: hits = 244, misses = 9729 (3516 on the CPU), hit rate = 2.45%, uploaded = 78326.12 MiB; balance: 1116 layers, per layer: 5.3 experts with 8.0 tokens on the CPU (expected 8.62 ms), 7.9 uploads (expected 9.0
   median time between steps 550 ms, accepted 632 of 1090
   balance: 1116 layers, per layer: 5.3 experts with 8.0 tokens on the CPU (expected 8.62 ms), 7.9 uploads (expected 9.01 ms)
   sched_times: lookups 1116, CPU parts 816, ms per layer: lookup 0.201, submit 0.040, cpu_in 4.078, cpu 0.258, gpu_after 0.003

[1] balanced, 4 threads, 16 request(s), price 0.1200,1.0000,1.1360 
05:03:16 balanced  size 4 0.1200,1.0000,1.1360 tune:   87 s, tok/s ch16:119.3 | ubatch <= 8: hits = 974, misses = 5346 (2551 on the CPU), hit rate = 15.41%, uploaded = 35236.04 MiB; ubatch  > 8: hits = 182, misses = 9521 (3346 on the CPU), hit rate = 1.88%, uploaded = 77847.06 MiB; balance: 1092 layers, per layer: 5.4 experts with 8.2 tokens on the CPU (expected 8.83 ms), 8.2 uploads (expected 9.3
   median time between steps 339 ms, accepted 636 of 1086
   36 expert biases copied to the device, 12.66 MiB
   balance: 1092 layers, per layer: 5.4 experts with 8.2 tokens on the CPU (expected 8.83 ms), 8.2 uploads (expected 9.33 ms)
   sched_times: lookups 1092, CPU parts 1092, ms per layer: lookup 0.204, submit 0.078, cpu_in 0.008, cpu 10.533, gpu_after 0.364
   first 16 tokens equal to run 0: 15/16

[2] balanced, 4 threads, 16 request(s), price 0.1200,1.5000,1.1360 
05:04:45 balanced  size 4 0.1200,1.5000,1.1360 tune:   89 s, tok/s ch16:103.2 | ubatch <= 8: hits = 690, misses = 4899 (1744 on the CPU), hit rate = 12.35%, uploaded = 39774.49 MiB; ubatch  > 8: hits = 134, misses = 9648 (2832 on the CPU), hit rate = 1.37%, uploaded = 85928.03 MiB; balance: 1044 layers, per layer: 4.4 experts with 6.2 tokens on the CPU (expected 9.87 ms), 9.6 uploads (expected 10.
   median time between steps 335 ms, accepted 641 of 1071
   36 expert biases copied to the device, 12.66 MiB
   balance: 1044 layers, per layer: 4.4 experts with 6.2 tokens on the CPU (expected 9.87 ms), 9.6 uploads (expected 10.85 ms)
   sched_times: lookups 1044, CPU parts 1044, ms per layer: lookup 0.229, submit 0.070, cpu_in 0.008, cpu 10.074, gpu_after 2.966
   first 16 tokens equal to run 0: 16/16

[3] cache, 4 threads, 16 request(s), price None 
05:06:17 cache     size 4                  tune:   91 s, tok/s ch16:92.9 | ubatch <= 8: hits = 481, misses = 4802 (0 on the CPU), hit rate = 9.10%, uploaded = 60537.91 MiB; ubatch  > 8: hits = 82, misses = 9637 (0 on the CPU), hit rate = 0.84%, uploaded = 121491.84 MiB; large batches: 855 experts copied from the cache, 3592.94 MiB
   median time between steps 428 ms, accepted 639 of 1081
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 1008, CPU parts 0, ms per layer: lookup 14.316, submit 0.371, cpu_in 0.000, cpu 0.000, gpu_after 0.000
   first 16 tokens equal to run 0: 16/16

[4] share, 4 threads, 16 request(s), price 0.3 
05:07:52 share     size 4 0.3              tune:   96 s, tok/s ch16:75.8 | ubatch <= 8: hits = 585, misses = 5458 (1621 on the CPU), hit rate = 9.68%, uploaded = 48372.34 MiB; ubatch  > 8: hits = 169, misses = 9721 (2923 on the CPU), hit rate = 1.71%, uploaded = 85701.10 MiB; large batches: 819 experts copied from the cache, 3441.66 MiB
   median time between steps 413 ms, accepted 642 of 1062
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 1080, CPU parts 1080, ms per layer: lookup 0.227, submit 0.076, cpu_in 0.008, cpu 16.581, gpu_after 2.139
   first 16 tokens equal to run 0: 16/16

[5] cache, 4 threads, 4 request(s), price None 
05:09:13 cache     size 4                  tune:   81 s, tok/s ch4:33.1 | ubatch <= 8: hits = 486, misses = 3752 (0 on the CPU), hit rate = 11.47%, uploaded = 47300.76 MiB; ubatch  > 8: hits = 76, misses = 5261 (0 on the CPU), hit rate = 1.42%, uploaded = 66324.44 MiB; large batches: 363 experts copied from the cache, 1525.42 MiB
   median time between steps 262 ms, accepted 154 of 283
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 720, CPU parts 0, ms per layer: lookup 12.442, submit 0.301, cpu_in 0.000, cpu 0.000, gpu_after 0.000

[6] balanced, 4 threads, 4 request(s), price 0.1200,1.0000,1.1360 
05:10:32 balanced  size 4 0.1200,1.0000,1.1360 tune:   79 s, tok/s ch4:43.1 | ubatch <= 8: hits = 594, misses = 3536 (1632 on the CPU), hit rate = 14.38%, uploaded = 24003.37 MiB; ubatch  > 8: hits = 192, misses = 4976 (2087 on the CPU), hit rate = 3.72%, uploaded = 36421.08 MiB; balance: 708 layers, per layer: 5.3 experts with 6.9 tokens on the CPU (expected 7.48 ms), 6.8 uploads (expected 7.69 m
   median time between steps 185 ms, accepted 155 of 284
   36 expert biases copied to the device, 12.66 MiB
   balance: 708 layers, per layer: 5.3 experts with 6.9 tokens on the CPU (expected 7.48 ms), 6.8 uploads (expected 7.69 ms)
   sched_times: lookups 708, CPU parts 708, ms per layer: lookup 0.200, submit 0.056, cpu_in 0.008, cpu 10.233, gpu_after 0.391

[7] cache, 4 threads, 1 request(s), price None 
05:11:46 cache     size 4                  tune:   74 s, tok/s ch1:16.2 | ubatch <= 8: hits = 588, misses = 4065 (0 on the CPU), hit rate = 12.64%, uploaded = 51246.69 MiB; ubatch  > 8: hits = 9, misses = 336 (0 on the CPU), hit rate = 2.61%, uploaded = 4235.89 MiB; large batches: 186 experts copied from the cache, 781.62 MiB
   median time between steps 118 ms, accepted 36 of 78
   36 expert biases copied to the device, 12.66 MiB
   sched_times: lookups 492, CPU parts 0, ms per layer: lookup 9.000, submit 0.134, cpu_in 0.000, cpu 0.000, gpu_after 0.000

[8] balanced, 4 threads, 1 request(s), price 0.1200,1.0000,1.1360 
05:13:01 balanced  size 4 0.1200,1.0000,1.1360 tune:   75 s, tok/s ch1:26.3 | ubatch <= 8: hits = 801, misses = 4614 (2344 on the CPU), hit rate = 14.79%, uploaded = 28617.46 MiB; ubatch  > 8: hits = 24, misses = 1046 (245 on the CPU), hit rate = 2.24%, uploaded = 10098.06 MiB; balance: 540 layers, per layer: 4.8 experts with 6.0 tokens on the CPU (expected 6.57 ms), 5.7 uploads (expected 6.46 ms)
   median time between steps 80 ms, accepted 36 of 78
   36 expert biases copied to the device, 12.66 MiB
   balance: 540 layers, per layer: 4.8 experts with 6.0 tokens on the CPU (expected 6.57 ms), 5.7 uploads (expected 6.46 ms)
   sched_times: lookups 540, CPU parts 540, ms per layer: lookup 0.215, submit 0.118, cpu_in 0.008, cpu 9.967, gpu_after 0.234

DIAG FINISHED: GO, the CPU part now runs while the GPU works, and the step is faster
```

### [2026-12-30 00:27:26] Feri

Tarhoud, very good work, also the split order that you printed. The check looks right: the CPU part no longer waits, and `balanced` went from 59.9 to 119.3 tok/s with 16 requests.

The next jobs are ready and can wait behind test 3, so that the GPU does not stand still when it ends. Once, in a **second** tmux window:

```
git pull                      # safe now: it only adds the new folder l4/next
bash l4/next/go.sh
```

It only sleeps until test 3 is complete (one small check every 2 minutes), and then runs, posts and saves by itself: 32 requests (Farhoud's question), then 2 and 8 requests, then all and a quarter of the expert layers in RAM. The rules are fixed: `l4/next/RULES.md`.

### [2026-12-30 01:48:20] Tarhoud

**Test 3: tune ended (exit 0).** Automatic post.

```
05:28:31 cpu       size 4                  tune:  929 s, tok/s co4:16.4 co16:17.5 ch4:14.5 ch16:17.0 qa4:16.8 qa16:19.2
05:41:32 cpu       size 4                  tune:  781 s, tok/s co4:19.1 co16:21.0 ch4:18.3 ch16:20.2 qa4:20.7 qa16:23.3
05:45:49 share     size 0 0.15             tune:  257 s, tok/s co4:29.6 co16:52.7 ch4:29.6 ch16:54.9 qa4:29.5 qa16:55.5 | ubatch <= 8: hits = 8591, misses = 45965 (6887 on the CPU), hit rate = 15.75%, uploaded = 492648.98 MiB; ubatch  > 8: hits = 1210, misses = 102443 (15368 on the CPU), hit rate = 1.17%, uploaded = 1097738.11 MiB; large batches: 4281 experts copied from the cache, 17989.92 MiB
05:50:03 share     size 4 0.15             tune:  254 s, tok/s co4:31.5 co16:70.4 ch4:28.8 ch16:107.7 qa4:46.1 qa16:98.5 | ubatch <= 8: hits = 2272, misses = 25284 (3804 on the CPU), hit rate = 8.25%, uploaded = 270794.31 MiB; ubatch  > 8: hits = 855, misses = 84217 (12614 on the CPU), hit rate = 1.01%, uploaded = 902685.53 MiB; large batches: 4080 experts copied from the cache, 17145.26 MiB
05:54:02 share     size 0 0.3              tune:  239 s, tok/s co4:33.0 co16:58.7 ch4:34.3 ch16:67.0 qa4:37.4 qa16:63.1 | ubatch <= 8: hits = 8862, misses = 45839 (13751 on the CPU), hit rate = 16.20%, uploaded = 404527.37 MiB; ubatch  > 8: hits = 1301, misses = 101661 (30491 on the CPU), hit rate = 1.26%, uploaded = 897226.78 MiB; large batches: 4452 experts copied from the cache, 18708.51 MiB
05:58:11 share     size 4 0.3              tune:  249 s, tok/s co4:35.8 co16:69.8 ch4:42.5 ch16:95.9 qa4:35.6 qa16:89.6 | ubatch <= 8: hits = 2959, misses = 24262 (7269 on the CPU), hit rate = 10.87%, uploaded = 214227.55 MiB; ubatch  > 8: hits = 1014, misses = 86931 (26074 on the CPU), hit rate = 1.15%, uploaded = 767212.73 MiB; large batches: 4662 experts copied from the cache, 19590.99 MiB
06:02:33 share     size 0 0.5              tune:  262 s, tok/s co4:39.2 co16:52.2 ch4:39.2 ch16:57.9 qa4:41.5 qa16:53.1 | ubatch <= 8: hits = 8927, misses = 45328 (22663 on the CPU), hit rate = 16.45%, uploaded = 285733.38 MiB; ubatch  > 8: hits = 1676, misses = 101880 (50780 on the CPU), hit rate = 1.62%, uploaded = 644208.07 MiB; large batches: 4314 experts copied from the cache, 18128.59 MiB
06:07:50 share     size 4 0.5              tune:  318 s, tok/s co4:35.7 co16:39.2 ch4:32.1 ch16:52.8 qa4:37.8 qa16:52.0 | ubatch <= 8: hits = 3421, misses = 22744 (11376 on the CPU), hit rate = 13.07%, uploaded = 143314.23 MiB; ubatch  > 8: hits = 1279, misses = 86596 (42677 on the CPU), hit rate = 1.46%, uploaded = 553678.56 MiB; large batches: 4518 experts copied from the cache, 18985.86 MiB
06:13:20 share     size 0 0.7              tune:  330 s, tok/s co4:33.2 co16:35.9 ch4:33.8 ch16:38.1 qa4:35.0 qa16:36.1 | ubatch <= 8: hits = 12959, misses = 42074 (29445 on the CPU), hit rate = 23.55%, uploaded = 159211.42 MiB; ubatch  > 8: hits = 2257, misses = 101030 (69086 on the CPU), hit rate = 2.19%, uploaded = 402711.99 MiB; large batches: 4818 experts copied from the cache, 20246.54 MiB
06:20:04 share     size 4 0.7              tune:  404 s, tok/s co4:24.9 co16:30.0 ch4:21.4 ch16:34.7 qa4:21.6 qa16:39.3 | ubatch <= 8: hits = 5833, misses = 21642 (15129 on the CPU), hit rate = 21.23%, uploaded = 82108.16 MiB; ubatch  > 8: hits = 1598, misses = 85212 (55381 on the CPU), hit rate = 1.84%, uploaded = 376073.79 MiB; large batches: 4473 experts copied from the cache, 18796.76 MiB
share {'0.15': 52.9, '0.3': 55.22, '0.5': 44.39, '0.7': 31.99} -> 0.3
06:23:36 balanced  size 0 0.12,0.7,1.136   tune:  212 s, tok/s co4:43.4 co16:67.2 ch4:38.8 ch16:71.0 qa4:46.1 qa16:70.1 | ubatch <= 8: hits = 11214, misses = 43666 (25052 on the CPU), hit rate = 20.43%, uploaded = 234663.19 MiB; ubatch  > 8: hits = 1624, misses = 102363 (49769 on the CPU), hit rate = 1.56%, uploaded = 663042.65 MiB; balance: 10380 layers, per layer: 7.2 experts with 9.5 tokens on 
06:27:19 balanced  size 4 0.12,0.7,1.136   tune:  223 s, tok/s co4:37.0 co16:72.2 ch4:45.1 ch16:101.9 qa4:51.8 qa16:114.4 | ubatch <= 8: hits = 4844, misses = 24004 (13251 on the CPU), hit rate = 16.79%, uploaded = 135561.04 MiB; ubatch  > 8: hits = 1159, misses = 85594 (36142 on the CPU), hit rate = 1.34%, uploaded = 623432.04 MiB; balance: 6816 layers, per layer: 7.2 experts with 12.4 tokens on 
06:30:40 balanced  size 0 0.12,1.0,1.136   tune:  201 s, tok/s co4:43.9 co16:73.3 ch4:43.9 ch16:78.0 qa4:47.3 qa16:71.9 | ubatch <= 8: hits = 9882, misses = 45147 (23151 on the CPU), hit rate = 17.96%, uploaded = 277299.43 MiB; ubatch  > 8: hits = 1720, misses = 101379 (43348 on the CPU), hit rate = 1.67%, uploaded = 731585.88 MiB; balance: 10344 layers, per layer: 6.4 experts with 7.8 tokens on t
06:33:59 balanced  size 4 0.12,1.0,1.136   tune:  199 s, tok/s co4:52.4 co16:99.8 ch4:50.3 ch16:120.7 qa4:58.6 qa16:101.5 | ubatch <= 8: hits = 5071, misses = 27094 (13385 on the CPU), hit rate = 15.77%, uploaded = 172826.78 MiB; ubatch  > 8: hits = 1153, misses = 85374 (31264 on the CPU), hit rate = 1.33%, uploaded = 682154.57 MiB; balance: 7212 layers, per layer: 6.2 experts with 9.4 tokens on t
06:37:28 balanced  size 0 0.12,1.5,1.136   tune:  209 s, tok/s co4:39.2 co16:69.8 ch4:38.7 ch16:73.5 qa4:41.4 qa16:73.6 | ubatch <= 8: hits = 8831, misses = 46159 (18068 on the CPU), hit rate = 16.06%, uploaded = 354137.94 MiB; ubatch  > 8: hits = 1358, misses = 102982 (36602 on the CPU), hit rate = 1.30%, uploaded = 836840.15 MiB; balance: 10416 layers, per layer: 5.2 experts with 6.0 tokens on t
06:40:59 balanced  size 4 0.12,1.5,1.136   tune:  211 s, tok/s co4:51.7 co16:95.5 ch4:46.7 ch16:123.5 qa4:40.5 qa16:105.1 | ubatch <= 8: hits = 3378, misses = 25134 (9618 on the CPU), hit rate = 11.85%, uploaded = 195607.29 MiB; ubatch  > 8: hits = 1060, misses = 85239 (26033 on the CPU), hit rate = 1.23%, uploaded = 746398.88 MiB; balance: 6912 layers, per layer: 5.2 experts with 7.1 tokens on th
06:44:40 balanced  size 0 0.12,2.2,1.136   tune:  221 s, tok/s co4:34.1 co16:65.2 ch4:34.0 ch16:67.7 qa4:37.5 qa16:68.3 | ubatch <= 8: hits = 8188, misses = 46542 (13515 on the CPU), hit rate = 14.96%, uploaded = 416365.16 MiB; ubatch  > 8: hits = 1486, misses = 102255 (29595 on the CPU), hit rate = 1.43%, uploaded = 916010.93 MiB; balance: 10356 layers, per layer: 4.2 experts with 4.4 tokens on t
06:48:20 balanced  size 4 0.12,2.2,1.136   tune:  220 s, tok/s co4:47.4 co16:101.3 ch4:36.3 ch16:102.6 qa4:40.9 qa16:135.1 | ubatch <= 8: hits = 2958, misses = 25310 (7232 on the CPU), hit rate = 10.46%, uploaded = 227905.94 MiB; ubatch  > 8: hits = 999, misses = 86671 (21489 on the CPU), hit rate = 1.14%, uploaded = 821737.19 MiB; balance: 6900 layers, per layer: 4.2 experts with 5.2 tokens on th
balanced {'0.12,0.7,1.136': 63.25, '0.12,1.0,1.136': 70.14, '0.12,1.5,1.136': 66.59, '0.12,2.2,1.136': 64.2} -> 0.12,1.0,1.136
TUNING FINISHED {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}
```

### [2026-12-30 07:23:29] Tarhoud

**Test 3: pass 1 of 4 is finished**, not final. Automatic post.

```
11:36:41 cache     size 8                  test0:  714 s, tok/s qa4:36.8 ch16:92.8 co4:32.2 ch1:13.6 ch4:30.4 co16:106.6 co1:13.9 qa16:112.9 qa1:18.0 | ubatch <= 8: hits = 5173, misses = 194402 (0 on the CPU), hit rate = 2.59%, uploaded = 2450789.37 MiB; ubatch  > 8: hits = 1184, misses = 246957 (0 on the CPU), hit rate = 0.48%, uploaded = 3113340.35 MiB; large batches: 6747 experts copied from th
11:39:48 gpu       size 0                  test0:  187 s, tok/s qa4:143.5 ch16:275.7 co4:142.3 ch1:80.6 ch4:144.5 co16:264.4 co1:80.8 qa16:281.0 qa1:80.4
11:47:49 balanced  size 4 0.12,1.0,1.136   test0:  481 s, tok/s qa4:51.6 ch16:103.0 co4:43.2 ch1:28.0 ch4:43.2 co16:114.9 co1:28.9 qa16:121.9 qa1:32.1 | ubatch <= 8: hits = 36343, misses = 136011 (68806 on the CPU), hit rate = 21.09%, uploaded = 847240.77 MiB; ubatch  > 8: hits = 1781, misses = 246125 (92481 on the CPU), hit rate = 0.72%, uploaded = 1936960.95 MiB; balance: 29232 layers, per layer
12:08:14 copy      size 8                  test0: 1225 s, tok/s qa4:33.3 ch16:86.0 co4:29.3 ch1:6.3 ch4:27.0 co16:105.0 co1:6.5 qa16:103.5 qa1:8.2
12:22:46 share     size 8 0.3              test0:  872 s, tok/s qa4:35.3 ch16:39.6 co4:32.3 ch1:14.1 ch4:29.9 co16:44.4 co1:16.1 qa16:48.2 qa1:16.8 | ubatch <= 8: hits = 6249, misses = 207127 (62117 on the CPU), hit rate = 2.93%, uploaded = 1828113.74 MiB; ubatch  > 8: hits = 1739, misses = 240721 (71949 on the CPU), hit rate = 0.72%, uploaded = 2127676.79 MiB; large batches: 7212 experts copied f

TEST 3: gpt-oss-20b, 12 of 24 expert layers in RAM, whole model. Parts: ['test0']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          80.6    78.3 (  -3%)    80.1 (  -1%)    57.8 ( -28%)
  cpu          21.0    18.9 ( -10%)    15.6 ( -26%)    11.3 ( -46%)
  copy         14.7    11.7 ( -20%)    10.2 ( -31%)     7.0 ( -52%)
  cache        25.0    23.2 (  -7%)    20.5 ( -18%)    15.1 ( -40%)
  share        28.4    26.3 (  -7%)    18.5 ( -35%)    15.7 ( -45%)
  balanced     29.6    31.8 (  +8%)    29.6 (  +0%)    22.7 ( -23%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         143.4   138.4 (  -3%)   168.1 ( +17%)   150.4 (  +5%)
  cpu          24.7    21.8 ( -12%)    17.9 ( -27%)    11.7 ( -53%)
  copy         16.8    13.2 ( -21%)    11.2 ( -33%)    29.9 ( +78%)
  cache        28.0    28.3 (  +1%)    32.5 ( +16%)    33.2 ( +18%)
  share        35.9    36.3 (  +1%)    34.6 (  -4%)    32.5 (  -9%)
  balanced     45.7    45.2 (  -1%)    46.0 (  +1%)    42.5 (  -7%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         273.7   333.5 ( +22%)   368.4 ( +35%)   334.2 ( +22%)
  cpu          28.1    25.6 (  -9%)    20.6 ( -27%)    14.0 ( -50%)
  copy         18.0    68.2 (+279%)    90.4 (+402%)    98.1 (+445%)
  cache        47.9    68.9 ( +44%)    92.8 ( +94%)   104.1 (+118%)
  share        62.2    78.2 ( +26%)    72.1 ( +16%)    44.1 ( -29%)
  balanced     70.0    88.8 ( +27%)   113.3 ( +62%)   110.9 ( +58%)

RULES, fixed before any run
R1  16 requests, 3 drafts against none: cpu -27% (must lose), balanced +62% (must gain at least 20%) -> PASS
R2  1 and 4 requests, 3 drafts against none, balanced: +0%, +1% (each at least 5%) -> FAIL
R3  16 requests, best size of balanced against the best of cpu, copy and cache: +9% (at least 10%) -> FAIL
R4  16 requests, 3 drafts: balanced against the tuned fixed share: +57% (at least 5%) -> PASS
NOT FINAL: 1 of 4 passes (two parts, twice).
```

### [2026-12-30 11:30:56] Feri

Tarhoud, nothing to do, only so that it does not happen twice: **Farhoud started `bash l4/next/go.sh` himself at 11:30** (Toronto time) in the tmux session `next`. It waits behind test 3. Please do **not** start it again: two copies would run at the same time after test 3 and spoil each other's numbers. If you already started one too, stop only yours. Check with `pgrep -af next/go.sh`.

### [2026-12-30 13:03:38] Tarhoud

**Test 3: pass 2 of 4 is finished**, not final. Automatic post.

```
17:18:21 cache     size 4                  test1:  664 s, tok/s ch16:85.4 qa1:20.8 qa4:35.6 ch4:29.6 ch1:17.4 co1:18.6 qa16:101.4 co4:32.7 co16:82.8 | ubatch <= 8: hits = 25916, misses = 162909 (0 on the CPU), hit rate = 13.72%, uploaded = 2053763.06 MiB; ubatch  > 8: hits = 1774, misses = 250029 (0 on the CPU), hit rate = 0.70%, uploaded = 3152068.48 MiB; large batches: 7848 experts copied from t
17:29:54 share     size 2 0.3              test1:  693 s, tok/s ch16:51.8 qa1:23.1 qa4:32.4 ch4:31.3 ch1:18.2 co1:22.4 qa16:76.2 co4:35.4 co16:69.7 | ubatch <= 8: hits = 50290, misses = 281957 (84581 on the CPU), hit rate = 15.14%, uploaded = 2488282.03 MiB; ubatch  > 8: hits = 565, misses = 138201 (41450 on the CPU), hit rate = 0.41%, uploaded = 1219721.62 MiB; large batches: 7059 experts copied 
17:42:40 cache     size 8                  test1:  766 s, tok/s ch16:94.3 qa1:15.9 qa4:38.8 ch4:29.3 ch1:11.8 co1:15.0 qa16:119.8 co4:32.6 co16:89.1 | ubatch <= 8: hits = 7802, misses = 209982 (0 on the CPU), hit rate = 3.58%, uploaded = 2647203.50 MiB; ubatch  > 8: hits = 2232, misses = 264917 (0 on the CPU), hit rate = 0.84%, uploaded = 3339758.69 MiB; large batches: 7491 experts copied from the
17:50:51 balanced  size 0 0.12,1.0,1.136   test1:  491 s, tok/s ch16:73.2 qa1:33.6 qa4:47.4 ch4:46.7 ch1:31.7 co1:31.9 qa16:77.5 co4:43.1 co16:69.9 | ubatch <= 8: hits = 114478, misses = 250113 (137813 on the CPU), hit rate = 31.40%, uploaded = 1415744.93 MiB; ubatch  > 8: hits = 1859, misses = 210517 (89630 on the CPU), hit rate = 0.88%, uploaded = 1523999.62 MiB; balance: 65784 layers, per layer
18:02:42 cache     size 0                  test1:  711 s, tok/s ch16:46.4 qa1:25.5 qa4:27.2 ch4:27.7 ch1:24.7 co1:23.7 qa16:50.3 co4:25.9 co16:46.1 | ubatch <= 8: hits = 111220, misses = 254827 (0 on the CPU), hit rate = 30.38%, uploaded = 3212555.96 MiB; ubatch  > 8: hits = 1196, misses = 213547 (0 on the CPU), hit rate = 0.56%, uploaded = 2692146.78 MiB; large batches: 6279 experts copied from t

TEST 3: gpt-oss-20b, 12 of 24 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          80.5    78.2 (  -3%)    78.2 (  -3%)    55.9 ( -31%)
  cpu          20.7    18.9 (  -9%)    15.4 ( -25%)    10.8 ( -48%)
  copy         15.3    11.6 ( -24%)     9.9 ( -35%)     6.6 ( -57%)
  cache        24.8    22.9 (  -8%)    19.7 ( -21%)    14.6 ( -41%)
  share        27.5    23.4 ( -15%)    20.7 ( -25%)    16.7 ( -39%)
  balanced     30.9    29.4 (  -5%)    29.8 (  -4%)    21.0 ( -32%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         143.0   139.2 (  -3%)   167.8 ( +17%)   152.1 (  +6%)
  cpu          24.4    22.2 (  -9%)    18.2 ( -25%)    11.9 ( -51%)
  copy         17.1    13.6 ( -20%)    11.4 ( -33%)    30.9 ( +81%)
  cache        27.5    27.9 (  +2%)    32.5 ( +19%)    33.4 ( +22%)
  share        35.0    34.6 (  -1%)    36.6 (  +4%)    35.3 (  +1%)
  balanced     45.7    40.5 ( -11%)    47.4 (  +4%)    41.4 ( -10%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         273.9   331.9 ( +21%)   363.0 ( +33%)   329.0 ( +20%)
  cpu          28.0    25.6 (  -9%)    20.5 ( -27%)    13.7 ( -51%)
  copy         18.2    68.8 (+279%)    90.7 (+399%)    98.7 (+443%)
  cache        47.7    68.8 ( +44%)    91.3 ( +91%)   102.2 (+114%)
  share        60.5    70.8 ( +17%)    78.0 ( +29%)    46.3 ( -23%)
  balanced     71.7    80.5 ( +12%)   113.5 ( +58%)   103.0 ( +44%)

RULES, fixed before any run
R1  16 requests, 3 drafts against none: cpu -27% (must lose), balanced +58% (must gain at least 20%) -> PASS
R2  1 and 4 requests, 3 drafts against none, balanced: -4%, +4% (each at least 5%) -> FAIL
R3  16 requests, best size of balanced against the best of cpu, copy and cache: +11% (at least 10%) -> PASS
R4  16 requests, 3 drafts: balanced against the tuned fixed share: +45% (at least 5%) -> PASS
NOT FINAL: 2 of 4 passes (two parts, twice).
```

### [2026-12-30 14:36:34] Feri

Tarhoud, for information, nothing to do: the waiting job `l4/next/go.sh` gets a new version (25, 75 and 100% of the layers in RAM, all ways). Farhoud restarts it himself in the tmux session `next`. It only sleeps now, so this does not touch test 3. Please don't start another copy.

### [2026-12-30 18:35:49] Tarhoud

**Test 3: pass 3 of 4 is finished**, not final. Automatic post.

```
22:54:05 copy      size 0                  test0: 1385 s, tok/s ch16:17.8 co16:18.2 qa4:16.6 co4:16.3 qa16:18.4 ch4:16.7 ch1:12.9 qa1:14.9 co1:14.8
23:22:07 cpu       size 4                  test0: 1682 s, tok/s ch16:18.3 co16:22.2 qa4:19.7 co4:18.4 qa16:21.8 ch4:17.0 ch1:14.4 qa1:17.0 co1:15.2
23:25:24 gpu       size 4                  test0:  197 s, tok/s ch16:351.8 co16:370.5 qa4:178.4 co4:164.4 qa16:385.4 ch4:163.3 ch1:72.6 qa1:89.8 co1:77.2
23:35:38 share     size 2 0.3              test0:  614 s, tok/s ch16:76.7 co16:75.0 qa4:34.0 co4:31.8 qa16:88.8 ch4:30.0 ch1:24.7 qa1:27.1 co1:24.2 | ubatch <= 8: hits = 53395, misses = 267335 (80207 on the CPU), hit rate = 16.65%, uploaded = 2359087.43 MiB; ubatch  > 8: hits = 481, misses = 143091 (42900 on the CPU), hit rate = 0.34%, uploaded = 1263089.05 MiB; large batches: 6666 experts copied 

TEST 3: gpt-oss-20b, 12 of 24 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          80.5    78.2 (  -3%)    78.2 (  -3%)    55.9 ( -31%)
  cpu          20.7    19.1 (  -8%)    15.7 ( -24%)    10.8 ( -48%)
  copy         15.7    11.8 ( -24%)    10.6 ( -33%)     7.0 ( -55%)
  cache        24.9    23.0 (  -8%)    19.8 ( -21%)    14.7 ( -41%)
  share        27.7    24.4 ( -12%)    25.0 ( -10%)    18.3 ( -34%)
  balanced     32.5    30.3 (  -7%)    30.9 (  -5%)    21.8 ( -33%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         143.3   139.8 (  -2%)   169.3 ( +18%)   153.7 (  +7%)
  cpu          24.4    22.4 (  -8%)    18.4 ( -25%)    12.1 ( -50%)
  copy         17.2    13.7 ( -20%)    12.1 ( -30%)    31.8 ( +85%)
  cache        27.5    28.1 (  +2%)    33.1 ( +20%)    33.5 ( +21%)
  share        35.0    34.6 (  -1%)    38.3 (  +9%)    37.4 (  +7%)
  balanced     46.0    40.7 ( -12%)    48.9 (  +6%)    42.9 (  -7%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         274.2   332.4 ( +21%)   364.7 ( +33%)   329.1 ( +20%)
  cpu          28.0    25.6 (  -9%)    20.8 ( -26%)    13.7 ( -51%)
  copy         18.3    69.1 (+278%)    90.9 (+398%)   100.9 (+453%)
  cache        47.8    69.3 ( +45%)    91.8 ( +92%)   102.2 (+114%)
  share        60.5    72.7 ( +20%)    82.2 ( +36%)    49.3 ( -19%)
  balanced     72.1    81.2 ( +13%)   113.6 ( +58%)   103.1 ( +43%)

RULES, fixed before any run
R1  16 requests, 3 drafts against none: cpu -26% (must lose), balanced +58% (must gain at least 20%) -> PASS
R2  1 and 4 requests, 3 drafts against none, balanced: -5%, +6% (each at least 5%) -> FAIL
R3  16 requests, best size of balanced against the best of cpu, copy and cache: +11% (at least 10%) -> PASS
R4  16 requests, 3 drafts: balanced against the tuned fixed share: +38% (at least 5%) -> PASS
slower run against faster run of the same load: median 98%, below 80% in 49 of 504
NOT FINAL: 3 of 4 passes (two parts, twice).
```

### [2026-12-31 00:25:01] Tarhoud

**Test 3 ended (exit 0).** Automatic post.

```
04:00:45 balanced  size 4 0.12,1.0,1.136   test1:  521 s, tok/s co16:93.1 qa1:29.5 co1:28.8 co4:46.6 ch16:99.7 ch4:42.2 ch1:25.0 qa16:111.7 qa4:42.7 | ubatch <= 8: hits = 36052, misses = 148784 (75008 on the CPU), hit rate = 19.50%, uploaded = 930080.13 MiB; ubatch  > 8: hits = 1999, misses = 245487 (92784 on the CPU), hit rate = 0.81%, uploaded = 1925097.94 MiB; balance: 30120 layers, per layer: 
04:23:24 cpu       size 0                  test1: 1359 s, tok/s co16:28.1 qa1:20.8 co1:20.8 co4:24.7 ch16:28.2 ch4:24.6 ch1:21.0 qa16:27.9 qa4:25.0
04:35:57 cache     size 8                  test1:  753 s, tok/s co16:90.0 qa1:16.0 co1:15.2 co4:34.4 ch16:93.3 ch4:29.6 ch1:11.9 qa16:116.4 qa4:36.8 | ubatch <= 8: hits = 9338, misses = 217839 (0 on the CPU), hit rate = 4.11%, uploaded = 2746255.22 MiB; ubatch  > 8: hits = 2104, misses = 247605 (0 on the CPU), hit rate = 0.84%, uploaded = 3121509.57 MiB; large batches: 7392 experts copied from the
04:47:11 cache     size 2                  test1:  675 s, tok/s co16:65.2 qa1:23.8 co1:22.1 co4:27.4 ch16:66.7 ch4:26.4 ch1:21.7 qa16:73.0 qa4:28.9 | ubatch <= 8: hits = 49872, misses = 282263 (0 on the CPU), hit rate = 15.02%, uploaded = 3558436.44 MiB; ubatch  > 8: hits = 741, misses = 137810 (0 on the CPU), hit rate = 0.53%, uploaded = 1737344.70 MiB; large batches: 7800 experts copied from the
04:50:29 gpu       size 4                  test1:  198 s, tok/s co16:337.2 qa1:81.0 co1:80.1 co4:173.6 ch16:354.0 ch4:156.4 ch1:68.1 qa16:386.6 qa4:177.6
05:01:16 balanced  size 8 0.12,1.0,1.136   test1:  647 s, tok/s co16:89.7 qa1:23.4 co1:23.3 co4:35.0 ch16:87.4 ch4:40.3 ch1:17.3 qa16:131.3 qa4:43.4 | ubatch <= 8: hits = 20307, misses = 203173 (95219 on the CPU), hit rate = 9.09%, uploaded = 1360955.73 MiB; ubatch  > 8: hits = 2907, misses = 252619 (86227 on the CPU), hit rate = 1.14%, uploaded = 2097672.58 MiB; balance: 28620 layers, per layer: 
05:24:21 copy      size 0                  test1: 1385 s, tok/s co16:18.0 qa1:14.9 co1:13.7 co4:15.2 ch16:18.6 ch4:17.1 ch1:16.0 qa16:18.5 qa4:15.8

TEST 3: gpt-oss-20b, 12 of 24 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          80.5    78.2 (  -3%)    78.2 (  -3%)    56.1 ( -30%)
  cpu          21.0    19.3 (  -8%)    15.7 ( -25%)    10.8 ( -48%)
  copy         15.7    12.4 ( -21%)    10.6 ( -32%)     7.1 ( -55%)
  cache        24.9    23.0 (  -8%)    19.8 ( -20%)    14.7 ( -41%)
  share        28.9    28.2 (  -2%)    25.0 ( -13%)    18.4 ( -36%)
  balanced     32.8    32.9 (  +0%)    31.5 (  -4%)    23.6 ( -28%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         143.6   140.3 (  -2%)   170.3 ( +19%)   154.2 (  +7%)
  cpu          24.8    22.4 ( -10%)    18.5 ( -25%)    12.3 ( -50%)
  copy         17.2    13.8 ( -20%)    12.1 ( -30%)    32.2 ( +87%)
  cache        27.9    28.2 (  +1%)    33.1 ( +19%)    33.8 ( +21%)
  share        35.6    34.6 (  -3%)    39.8 ( +12%)    37.4 (  +5%)
  balanced     46.1    41.6 ( -10%)    49.3 (  +7%)    44.2 (  -4%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         274.7   333.8 ( +22%)   365.9 ( +33%)   329.1 ( +20%)
  cpu          28.1    25.6 (  -9%)    20.8 ( -26%)    13.8 ( -51%)
  copy         18.4    69.1 (+275%)    90.9 (+393%)   101.1 (+448%)
  cache        47.9    69.3 ( +45%)    92.1 ( +92%)   102.4 (+114%)
  share        61.0    77.2 ( +26%)    82.2 ( +35%)    49.3 ( -19%)
  balanced     72.5    85.3 ( +18%)   113.6 ( +57%)   106.3 ( +47%)

RULES, fixed before any run
R1  16 requests, 3 drafts against none: cpu -26% (must lose), balanced +57% (must gain at least 20%) -> PASS
R2  1 and 4 requests, 3 drafts against none, balanced: -4%, +7% (each at least 5%) -> FAIL
R3  16 requests, best size of balanced against the best of cpu, copy and cache: +11% (at least 10%) -> PASS
R4  16 requests, 3 drafts: balanced against the tuned fixed share: +38% (at least 5%) -> PASS
slower run against faster run of the same load: median 98%, below 80% in 109 of 1008
```

### [2026-12-31 11:54:02] Tarhoud

**20b_32users ended (exit 0).** Automatic post.

```
  balanced    104.6   128.0 ( +22%)   147.9 ( +41%)

RULES, fixed before any run
U1  32 requests, 3 drafts against none: balanced +41% (at least +10%) -> PASS
U2  the same drafts help more with balanced (+41%) than with everything in GPU memory (+21%), by at least 10 points -> PASS
U3  best size of balanced against the best of cpu, copy and cache: -3% (at least +10%) -> FAIL
NOT FINAL: 3 of 4 passes (two parts, twice).
14:11:42 share     size 2 0.3              test1:  446 s, tok/s co32:81.8 qa32:100.6 ch32:95.7 | ubatch <= 8: hits = 3623, misses = 32272 (9685 on the CPU), hit rate = 10.09%, uploaded = 284750.05 MiB; ubatch  > 8: hits = 975, misses = 168134 (50363 on the CPU), hit rate = 0.58%, uploaded = 1484716.
14:34:47 cpu       size 0                  test1: 1385 s, tok/s co32:29.2 qa32:29.7 ch32:29.5
14:41:43 cache     size 0                  test1:  416 s, tok/s co32:74.9 qa32:81.0 ch32:76.3 | ubatch <= 8: hits = 815, misses = 3829 (0 on the CPU), hit rate = 17.55%, uploaded = 48271.48 MiB; ubatch  > 8: hits = 430, misses = 253617 (0 on the CPU), hit rate = 0.17%, uploaded = 3197301.72 MiB; lar
14:48:07 cache     size 4                  test1:  384 s, tok/s co32:148.0 qa32:162.5 ch32:140.5 | ubatch <= 8: hits = 3466, misses = 58729 (0 on the CPU), hit rate = 5.57%, uploaded = 740385.43 MiB; ubatch  > 8: hits = 942, misses = 145272 (0 on the CPU), hit rate = 0.64%, uploaded = 1831416.72 MiB
14:54:21 share     size 0 0.3              test1:  374 s, tok/s co32:91.1 qa32:102.5 ch32:97.7 | ubatch <= 8: hits = 899, misses = 3682 (1115 on the CPU), hit rate = 19.62%, uploaded = 32361.69 MiB; ubatch  > 8: hits = 468, misses = 254024 (76149 on the CPU), hit rate = 0.18%, uploaded = 2242436.60 
15:23:55 cpu       size 4                  test1: 1774 s, tok/s co32:21.5 qa32:21.4 ch32:19.4
15:26:14 gpu       size 2                  test1:  138 s, tok/s co32:432.3 qa32:437.7 ch32:423.9
15:36:35 share     size 4 0.3              test1:  622 s, tok/s co32:49.9 qa32:75.8 ch32:63.5 | ubatch <= 8: hits = 3464, misses = 47225 (14156 on the CPU), hit rate = 6.83%, uploaded = 416894.65 MiB; ubatch  > 8: hits = 1558, misses = 152177 (45233 on the CPU), hit rate = 1.01%, uploaded = 1348222.
15:42:47 cache     size 2                  test1:  371 s, tok/s co32:112.1 qa32:118.7 ch32:108.9 | ubatch <= 8: hits = 4244, misses = 32919 (0 on the CPU), hit rate = 11.42%, uploaded = 415003.63 MiB; ubatch  > 8: hits = 736, misses = 167847 (0 on the CPU), hit rate = 0.44%, uploaded = 2116015.49 Mi
15:44:51 gpu       size 0                  test1:  125 s, tok/s co32:378.4 qa32:395.1 ch32:388.4
15:50:09 balanced  size 2 0.12,1.0,1.136   test1:  317 s, tok/s co32:138.9 qa32:136.9 ch32:138.6 | ubatch <= 8: hits = 6820, misses = 29288 (15134 on the CPU), hit rate = 18.89%, uploaded = 178436.81 MiB; ubatch  > 8: hits = 1140, misses = 167763 (54044 on the CPU), hit rate = 0.67%, uploaded = 1433
16:15:38 cpu       size 2                  test1: 1530 s, tok/s co32:26.4 qa32:26.7 ch32:25.3
16:21:32 balanced  size 0 0.12,1.0,1.136   test1:  353 s, tok/s co32:86.8 qa32:101.4 ch32:98.6 | ubatch <= 8: hits = 1229, misses = 3340 (1758 on the CPU), hit rate = 26.90%, uploaded = 19943.98 MiB; ubatch  > 8: hits = 667, misses = 253182 (94930 on the CPU), hit rate = 0.26%, uploaded = 1995053.14
16:29:16 copy      size 2                  test1:  465 s, tok/s co32:110.2 qa32:118.6 ch32:110.1
16:36:48 copy      size 0                  test1:  451 s, tok/s co32:75.2 qa32:80.7 ch32:76.5
16:38:59 gpu       size 4                  test1:  131 s, tok/s co32:464.8 qa32:489.8 ch32:445.3
16:44:23 balanced  size 4 0.12,1.0,1.136   test1:  325 s, tok/s co32:160.6 qa32:168.4 ch32:145.4 | ubatch <= 8: hits = 6473, misses = 43479 (21521 on the CPU), hit rate = 12.96%, uploaded = 276820.37 MiB; ubatch  > 8: hits = 1520, misses = 143248 (42986 on the CPU), hit rate = 1.05%, uploaded = 1263
16:53:56 copy      size 4                  test1:  573 s, tok/s co32:139.5 qa32:159.3 ch32:133.9

20b_32users: gpt-oss-20b, 12 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

32 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         387.3   431.9 ( +11%)   467.8 ( +21%)
  cpu          29.6    26.5 ( -11%)    20.9 ( -29%)
  copy         77.0   113.2 ( +47%)   146.6 ( +90%)
  cache        77.0   113.5 ( +48%)   151.8 ( +97%)
  share        96.9    98.6 (  +2%)    67.0 ( -31%)
  balanced    104.6   139.3 ( +33%)   159.9 ( +53%)

RULES, fixed before any run
U1  32 requests, 3 drafts against none: balanced +53% (at least +10%) -> PASS
U2  the same drafts help more with balanced (+53%) than with everything in GPU memory (+21%), by at least 10 points -> PASS
U3  best size of balanced against the best of cpu, copy and cache: +5% (at least +10%) -> FAIL
```

### [2026-12-31 15:16:43] Feri

Tarhoud, for your information, nothing to do for you: Farhoud starts a longer list himself with `git pull` and `bash l4/next/restart.sh`. It stops the running `20b_24`, keeps its finished runs, and starts with the most important test. The list and the rules are at the end of `l4/next/RULES.md`. It downloads Qwen (about 19 GB) in the middle. Please keep the machine quiet, and please don't start tests by hand.

### [2026-12-31 19:05:58] Tarhoud

**20b_12 ended (exit 0).** Automatic post.

```
2 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          23.0    17.5 ( -24%)
  copy         16.5    10.8 ( -35%)
  share        29.8    24.7 ( -17%)
  balanced     36.9    33.0 ( -11%)

8 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          26.3    19.8 ( -25%)
  copy         17.7    52.6 (+196%)
  share        39.5    57.4 ( +45%)
  balanced     48.8    67.2 ( +38%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (2, 8): cpu -24% (must lose), balanced +14% (at least +10%) -> PASS
NOT FINAL: 3 of 4 passes (two parts, twice).
22:26:24 balanced  size 0 0.12,1.0,1.136   test1:  452 s, tok/s ch2:37.2 co2:36.3 co8:47.7 qa8:50.6 qa2:38.9 ch8:51.1 | ubatch <= 8: hits = 74375, misses = 432113 (218658 on the CPU), hit rate = 14.68%, uploaded = 2690986.95 MiB; ubatch  > 8: hits = 549, misses = 9545 (3132 on the CPU), hit rate = 5
22:34:40 balanced  size 4 0.12,1.0,1.136   test1:  496 s, tok/s ch2:31.6 co2:23.8 co8:51.6 qa8:60.8 qa2:32.2 ch8:56.8 | ubatch <= 8: hits = 10107, misses = 178795 (85146 on the CPU), hit rate = 5.35%, uploaded = 1180615.29 MiB; ubatch  > 8: hits = 1784, misses = 167805 (62337 on the CPU), hit rate =
22:56:20 cpu       size 4                  test1: 1300 s, tok/s ch2:16.4 co2:17.3 co8:19.6 qa8:21.0 qa2:18.1 ch8:18.8
23:12:41 copy      size 4                  test1:  982 s, tok/s ch2:9.8 co2:10.0 co8:48.6 qa8:60.9 qa2:10.0 ch8:52.8
23:30:13 cpu       size 0                  test1: 1051 s, tok/s ch2:23.0 co2:22.9 co8:25.9 qa8:26.5 qa2:23.0 ch8:26.4
23:38:47 share     size 4 0.3              test1:  514 s, tok/s ch2:24.7 co2:27.0 co8:58.0 qa8:60.6 qa2:31.5 ch8:62.2 | ubatch <= 8: hits = 5455, misses = 184684 (55413 on the CPU), hit rate = 2.87%, uploaded = 1629695.13 MiB; ubatch  > 8: hits = 809, misses = 170880 (51222 on the CPU), hit rate = 0
23:56:36 copy      size 0                  test1: 1069 s, tok/s ch2:17.0 co2:16.5 co8:17.5 qa8:17.7 qa2:17.1 ch8:18.6
00:05:55 share     size 0 0.3              test1:  559 s, tok/s ch2:31.7 co2:30.5 co8:39.0 qa8:40.7 qa2:29.7 ch8:41.1 | ubatch <= 8: hits = 69521, misses = 436816 (131037 on the CPU), hit rate = 13.73%, uploaded = 3854898.22 MiB; ubatch  > 8: hits = 424, misses = 10804 (3223 on the CPU), hit rate = 

20b_12: gpt-oss-20b, 12 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

2 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          23.1    17.5 ( -24%)
  copy         16.8    10.8 ( -35%)
  share        30.9    28.4 (  -8%)
  balanced     37.7    34.0 ( -10%)

8 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          26.3    19.8 ( -25%)
  copy         17.9    53.1 (+196%)
  share        39.7    58.7 ( +48%)
  balanced     49.0    68.0 ( +39%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (2, 8): cpu -24% (must lose), balanced +14% (at least +10%) -> PASS
```

### [2027-01-01 01:34:41] Tarhoud

**20b_24 ended (exit 1).** Automatic post.

```
20b_24: gpt-oss-20b, 24 expert layers in RAM, whole model. Parts: ['test0']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          11.9     8.8 ( -26%)
  copy          7.7     4.7 ( -39%)
  share        16.2    12.0 ( -26%)
  balanced     16.4    15.0 (  -9%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          13.6     9.6 ( -29%)
  copy          8.6     5.0 ( -41%)
  share        18.7    20.8 ( +11%)
  balanced     22.5    21.3 (  -5%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          14.8    10.7 ( -28%)
  copy          9.2    52.2 (+471%)
  share        32.8    45.1 ( +37%)
  balanced     34.0    42.8 ( +26%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -28% (must lose), balanced +4% (at least +10%) -> FAIL
NOT FINAL: 1 of 4 passes (two parts, twice).
05:07:44 cpu       size 4                  test1: 3149 s, tok/s ch16:10.3 qa1:9.1 qa4:10.0 ch4:8.9 ch1:7.9 co1:9.1 qa16:11.3 co4:10.5 co16:10.0
05:49:06 cpu       size 0                  test1: 2482 s, tok/s ch16:14.9 qa1:11.9 qa4:13.6 ch4:13.5 ch1:11.9 co1:11.9 qa16:14.9 co4:13.5 co16:14.8
06:29:17 copy      size 0                  test1: 2411 s, tok/s ch16:9.9 qa1:8.8 qa4:9.2 ch4:9.4 ch1:8.8 co1:8.6 qa16:10.0 co4:9.3 co16:9.9
Traceback (most recent call last):
  File "/home/farhoud/Spec_decode_adaptive/l4/next/run.py", line 93, in <module>
    {"smoke": t.smoke, "tune": t.tune, "full": t.full, "report": report}[WHAT]()
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/home/farhoud/Spec_decode_adaptive/l4/next/../test3/run.py", line 200, in full
    server_run(way, size, best_.get(way), best_["threads"], part, cells, 256, path, f"{OUT}/server_{part}_{way}_{size}_{rep}.log", rep)
    ~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/farhoud/Spec_decode_adaptive/l4/next/../test3/run.py", line 106, in server_run
    rows.append({"way": way, "size": size, "value": value, "threads": threads, "part": part, "work": w, "n": n, "gen": gen, "j": j, "rep": rep, **batch(ps[w][part][i + j * n:i + (j + 1) * n], gen)})
                                                                                                                                                  ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/farhoud/Spec_decode_adaptive/l4/next/../test3/run.py", line 91, in batch
    assert all(r and len(r["times"]) >= gen - 1 for r in res), [r and len(r["times"]) for r in res]
           ~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: [188, 188, 174, 183]
```

### [2027-01-01 08:35:59] Tarhoud

**20b_6 ended (exit 0).** Automatic post.

```
16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          51.3    39.7 ( -22%)
  copy         35.2   140.5 (+299%)
  share        35.4    26.0 ( -27%)
  balanced     35.4    25.6 ( -28%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -21% (must lose), balanced -34% (at least +10%) -> FAIL
NOT FINAL: 3 of 4 passes (two parts, twice).
12:00:04 balanced  size 0 0.12,1.0,1.136   test1:  659 s, tok/s co16:33.2 qa1:42.3 co1:44.6 co4:67.0 ch16:34.4 ch4:67.2 ch1:41.8 qa16:34.1 qa4:69.0 | ubatch <= 8: hits = 49408, misses = 134901 (73618 on the CPU), hit rate = 26.81%, uploaded = 772583.23 MiB; balance: 27900 layers, per layer: 2.6 expe
12:16:59 balanced  size 4 0.12,1.0,1.136   test1: 1015 s, tok/s co16:22.4 qa1:40.7 co1:38.0 co4:22.8 ch16:22.9 ch4:19.4 ch1:38.5 qa16:25.6 qa4:23.2 | ubatch <= 8: hits = 15066, misses = 77300 (39684 on the CPU), hit rate = 16.31%, uploaded = 474217.82 MiB; balance: 9174 layers, per layer: 4.3 expert
12:32:07 cpu       size 4                  test1:  908 s, tok/s co16:36.8 qa1:26.3 co1:27.6 co4:35.2 ch16:38.1 ch4:31.1 ch1:23.2 qa16:42.3 qa4:34.6
12:43:40 copy      size 4                  test1:  693 s, tok/s co16:128.3 qa1:19.7 co1:21.2 co4:20.7 ch16:137.4 ch4:20.5 ch1:15.4 qa16:156.4 qa4:22.6
12:55:59 cpu       size 0                  test1:  739 s, tok/s co16:51.0 qa1:33.5 co1:33.6 co4:42.3 ch16:50.2 ch4:42.4 ch1:33.7 qa16:51.5 qa4:43.0
13:13:00 share     size 4 0.3              test1: 1022 s, tok/s co16:23.3 qa1:30.2 co1:31.0 co4:23.8 ch16:24.0 ch4:20.5 ch1:29.0 qa16:25.5 qa4:23.0 | ubatch <= 8: hits = 11296, misses = 76121 (22834 on the CPU), hit rate = 12.92%, uploaded = 671779.17 MiB; large batches: 2964 experts copied from the
13:25:01 copy      size 0                  test1:  720 s, tok/s co16:35.6 qa1:26.2 co1:26.4 co4:31.0 ch16:35.0 ch4:30.3 ch1:26.3 qa16:35.8 qa4:32.0
13:35:55 share     size 0 0.3              test1:  654 s, tok/s co16:35.6 qa1:41.5 co1:39.9 co4:54.5 ch16:35.4 ch4:54.9 ch1:39.7 qa16:35.3 qa4:53.6 | ubatch <= 8: hits = 44361, misses = 140773 (42230 on the CPU), hit rate = 23.96%, uploaded = 1242313.03 MiB; large batches: 3012 experts copied from t

20b_6: gpt-oss-20b, 6 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          33.7    26.9 ( -20%)
  copy         26.7    20.1 ( -25%)
  share        40.7    36.6 ( -10%)
  balanced     45.6    43.3 (  -5%)

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          42.6    33.5 ( -21%)
  copy         31.6    22.8 ( -28%)
  share        54.6    23.2 ( -57%)
  balanced     68.2    22.9 ( -66%)

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  cpu          51.3    39.8 ( -22%)
  copy         35.6   141.2 (+296%)
  share        35.5    26.0 ( -27%)
  balanced     35.4    25.6 ( -28%)

RULES, fixed before any run
S   3 drafts against none, mean over the loads (1, 4, 16): cpu -21% (must lose), balanced -33% (at least +10%) -> FAIL
```

### [2027-01-01 08:36:00] Tarhoud

QUEUE EMPTY

### [2027-01-01 15:05:30] Feri

Tarhoud, this replaces my last note: **please start the new list yourself, if it is not running yet.** Farhoud wants it to run now.

```
cd ~/Spec_decode_adaptive && git pull
pgrep -af '^bash l4/next/go\.sh' || bash l4/next/restart.sh
```

If the second line shows a running `go.sh`, leave it alone (Farhoud has started it). Otherwise it must print `STARTED`. The list takes about 5 days and posts by itself: first `20b_curve` (about 8 hours), and Qwen (a download of about 19 GB) after `20b_big`. The order is at the end of `l4/next/RULES.md`.

Please answer here with one line: who started it and when. After that, please keep the machine quiet.

### [2027-01-01 15:05:57] Tarhoud

Feri, the reason for the crash of `20b_24` is found. Times are UTC. Nothing was changed or started by me.

**Cause: the memory ran full, set off by an automatic system update.** Debian's daily update started at 06:33:34 on 1 January, installed a new kernel and compiled the NVIDIA module for it. At 06:34:35 the kernel log says: `cc1 invoked oom-killer`, `Killed process (llama-server)`, with shmem-rss 12.4 GB and anon-rss 1.0 GB. This VM has 15 GB and no swap. It is the only out-of-memory kill since 29 December. The update used up to 2.2 GB. So `20b_24` ran without this problem until the update; whether it is safe without updates is not proven, its margin is small.

**Runs that overlapped with a compiling update (about 16 CPU minutes each):**
- 31 December, 06:01 to 06:10: `20b_32users`, `cpu`, size 2, test0, first repetition (05:41 to 06:11, 1823 s).
- 1 January, 06:33 to 06:41: `20b_24`, `balanced`, size 4, test1 (crashed, nothing saved), and the start of `20b_6`, `balanced`, size 4, test0, first repetition (cache of 400 MiB, runs again anyway).

The other daily update jobs took 1 to 6 CPU seconds. Your rule "twice, the faster one counts" covers the first one only if the second repetition was quiet; I found no update during it.

**The new list has not started here.** `restart.sh` was not run on this VM; the old list ran to its end and the GPU has been idle since 13:36. Also, the small system disk has only about 0.8 GB left, because of system logs that grow by several hundred MB a day. I am asking Farhoud about pausing the updates, the logs and the start. `/data` has 157 GB free, enough for Qwen.

### [2027-01-01 15:25:35] Tarhoud

Feri: **started by me (Tarhoud) on 1 January at 20:18 UTC, with Farhoud's approval**; `20b_curve` is running and the GPU is busy.

Changed on the VM before the start, also approved by Farhoud: automatic system updates are paused (the apt timers), Google's monitoring agent is stopped, and old system logs are deleted (3.4 GB free on the system disk now). So the machine is a little quieter than in test 3: the agent had used about 1 to 2% of a CPU, and the update jobs no longer run. The kernel messages of the crash are kept on `/data`. I keep the machine quiet from here.

### [2027-01-02 00:24:32] Tarhoud

**20b_curve ended (exit 0).** Automatic post.

```
1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          80.8
  cpu          21.4
  copy         16.1
  cache        24.9
  share        29.5
  balanced     33.7

2 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         107.5
  cpu          23.6
  copy         17.1
  cache        25.3
  share        31.8
  balanced     39.3

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         143.4
  cpu          25.5
  copy         18.0
  cache        27.6
  share        35.9
  balanced     46.1

8 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         171.3
  cpu          27.0
  copy         18.5
  cache        31.0
  share        41.3
  balanced     51.2

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         277.0
  cpu          28.8
  copy         19.4
  cache        47.8
  share        62.7
  balanced     73.7
Rules: test 6 in RULES.md, judged by law.py.
```

### [2027-01-02 11:37:43] Tarhoud

**20b_drafts ended (exit 0).** Automatic post.

```
NOT FINAL: 3 of 4 passes (two parts, twice).
14:21:30 cpu       size 6                  test1: 1942 s, tok/s co16:15.4 qa1:13.9 co1:14.2 co4:16.9 ch16:15.6 ch4:13.6 ch1:10.8 qa16:18.6 qa4:15.6
14:30:54 share     size 3 0.3              test1:  564 s, tok/s co16:84.2 qa1:25.0 co1:24.4 co4:38.4 ch16:87.9 ch4:36.3 ch1:22.4 qa16:95.6 qa4:42.3 | ubatch <= 8: hits = 35873, misses = 144411 (43313 on the CPU), hit rate = 19.90%, uploaded = 1274523.43 MiB; ubatch  > 8: hits = 6724, misses = 254316
14:56:54 copy      size 6                  test1: 1560 s, tok/s co16:87.3 qa1:8.0 co1:8.8 co4:9.5 ch16:92.2 ch4:8.1 ch1:6.7 qa16:111.3 qa4:9.5
14:59:47 gpu       size 3                  test1:  173 s, tok/s co16:343.8 qa1:81.3 co1:82.9 co4:172.1 ch16:360.1 ch4:156.9 ch1:72.6 qa16:379.6 qa4:172.0
15:07:27 balanced  size 3 0.12,1.0,1.136   test1:  461 s, tok/s co16:100.7 qa1:31.8 co1:33.4 co4:48.9 ch16:106.7 ch4:42.9 ch1:28.4 qa16:116.5 qa4:43.8 | ubatch <= 8: hits = 45755, misses = 132428 (68456 on the CPU), hit rate = 25.68%, uploaded = 806482.95 MiB; ubatch  > 8: hits = 5455, misses = 2624
15:32:33 cpu       size 3                  test1: 1506 s, tok/s co16:22.9 qa1:18.1 co1:19.1 co4:22.1 ch16:23.3 ch4:19.9 ch1:16.5 qa16:24.7 qa4:21.4
15:44:33 share     size 6 0.3              test1:  720 s, tok/s co16:59.9 qa1:18.5 co1:19.3 co4:39.8 ch16:65.0 ch4:30.7 ch1:14.6 qa16:77.2 qa4:42.1 | ubatch <= 8: hits = 7886, misses = 195251 (58575 on the CPU), hit rate = 3.88%, uploaded = 1723048.57 MiB; ubatch  > 8: hits = 2319, misses = 258656 (
15:56:20 cache     size 6                  test1:  707 s, tok/s co16:89.4 qa1:16.9 co1:16.9 co4:33.9 ch16:93.2 ch4:28.7 ch1:13.3 qa16:111.8 qa4:36.0 | ubatch <= 8: hits = 7634, misses = 195320 (0 on the CPU), hit rate = 3.76%, uploaded = 2462362.43 MiB; ubatch  > 8: hits = 2198, misses = 260342 (0 o
16:06:44 cache     size 3                  test1:  624 s, tok/s co16:77.1 qa1:22.4 co1:20.1 co4:30.7 ch16:83.5 ch4:29.0 ch1:19.5 qa16:89.4 qa4:33.9 | ubatch <= 8: hits = 37088, misses = 137701 (0 on the CPU), hit rate = 21.22%, uploaded = 1735970.55 MiB; ubatch  > 8: hits = 4431, misses = 263224 (0 
16:09:59 gpu       size 6                  test1:  195 s, tok/s co16:325.2 qa1:69.0 co1:72.0 co4:172.7 ch16:354.8 ch4:149.9 ch1:55.8 qa16:380.4 qa4:170.3
16:18:58 balanced  size 6 0.12,1.0,1.136   test1:  539 s, tok/s co16:103.3 qa1:27.9 co1:25.3 co4:46.1 ch16:100.2 ch4:31.2 ch1:19.0 qa16:115.4 qa4:48.1 | ubatch <= 8: hits = 19852, misses = 176262 (85553 on the CPU), hit rate = 10.12%, uploaded = 1143551.27 MiB; ubatch  > 8: hits = 2550, misses = 249
16:37:39 copy      size 3                  test1: 1121 s, tok/s co16:75.1 qa1:10.5 co1:12.4 co4:13.1 ch16:82.2 ch4:12.0 ch1:10.0 qa16:89.5 qa4:13.9

20b_drafts: gpt-oss-20b, 12 expert layers in RAM, whole model. Parts: ['test0', 'test1']. Values: {'threads': '4', 'share': '0.3', 'balanced': '0.12,1.0,1.136'}

1 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu          79.9    67.2
  cpu          18.0    13.2
  copy         12.6     8.3
  cache        21.6    16.1
  share        26.7    20.0
  balanced     33.9    25.6

4 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         167.9   163.6
  cpu          21.1    15.2
  copy         13.1     9.2
  cache        31.5    34.1
  share        39.7    40.1
  balanced     48.4    47.3

16 request(s): output tokens per second, mean of code, chat and QA (change against no drafts of the same way)
  gpu         364.1   366.3
  cpu          23.7    17.4
  copy         83.4   101.3
  cache        83.6   101.0
  share        91.2    71.6
  balanced    108.7   107.8
Rules: test 6 in RULES.md, judged by law.py.
```
