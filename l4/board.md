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
