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
