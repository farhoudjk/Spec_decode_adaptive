# source /home/ubuntu/farhoud/Spec_decode_adaptive/h100/env.sh      (first thing in every new shell)
# Everything stays in Farhoud's folder: HOME points there, so settings, logins, downloads and results go there too.
export HOME=/home/ubuntu/farhoud; mkdir -p "$HOME/tmp" "$HOME/results"; unset XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME XDG_STATE_HOME PIP_CACHE_DIR HF_HOME
export TMPDIR="$HOME/tmp" ME=Hani BOARD_BRANCH=h100_test REPO="$HOME/Spec_decode_adaptive"
[ ! -d "$HOME/cuda/lib64" ] || export LD_LIBRARY_PATH="$HOME/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$HOME/.local/bin:$HOME/cuda/bin:$PATH:/usr/local/cuda/bin"
export LLAMA_SERVER="$HOME/cpu_gpu_test/engine3/build/bin/llama-server" GGUF="$HOME/cpu_gpu_test/gguf" OUT="$HOME/cpu_gpu_test/test3"
alias tm='tmux -L farhoud'      # own tmux server, apart from the owner's
# the GPU slice: only this one is visible to our programs
_mig=$(nvidia-smi -L 2>/dev/null | grep -o 'MIG-[0-9A-Za-z/-]*' || true)
case "$(printf '%s' "$_mig" | grep -c .)" in
  0) echo "note: no MIG slice listed by nvidia-smi -L" ;;
  1) export CUDA_VISIBLE_DEVICES="$_mig"; echo "GPU slice: $_mig" ;;
  *) [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && echo "GPU slice: $CUDA_VISIBLE_DEVICES" || { echo "STOP: more than one slice. Ask Farhoud which one is his, then: export CUDA_VISIBLE_DEVICES=MIG-..."; printf '%s\n' "$_mig"; } ;;
esac
# pick_cores N: N real cores (one CPU of each) on the GPU's memory node, for taskset -c. Leaves the other cores to other users.
pick_cores() { python3 - "${1:-8}" <<'PY'
import glob, os, subprocess, sys
want, ok = int(sys.argv[1]), os.sched_getaffinity(0)
rows = [tuple(int(x or 0) for x in l.split(",")) for l in subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], text=True).splitlines() if l and l[0] != "#"]
core = {}
for cpu, c, s, node in rows:
    if cpu in ok:
        core.setdefault((node, s, c), cpu)
gpu = -1
for f in glob.glob("/sys/bus/pci/devices/*/vendor"):
    d = os.path.dirname(f)
    if open(f).read().strip() == "0x10de" and open(d + "/class").read().startswith("0x03"):
        gpu = int(open(d + "/numa_node").read())
nodes = sorted({k[0] for k in core}, key=lambda n: (n != gpu, -sum(k[0] == n for k in core)))
order = [core[k] for n in nodes for k in sorted((k for k in core if k[0] == n), reverse=True)]
print(",".join(map(str, sorted(order[:want]))))
PY
}
