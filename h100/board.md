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
