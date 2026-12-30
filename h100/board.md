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
