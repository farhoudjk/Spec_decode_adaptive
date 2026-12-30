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
