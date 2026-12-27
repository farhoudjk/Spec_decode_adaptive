"""Start/stop an SGLang server with the revision hooks."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
sys.path.insert(0, os.path.dirname(HERE))
from sweep_sglang_depth_width import send_one, stop_server, wait_for_server  # noqa: E402,F401

MODEL = "openai/gpt-oss-20b"
COMMON = ["--attention-backend", "triton",
          "--moe-runner-backend", "triton", "--context-length", "2048", "--mem-fraction-static", "0.90"]


def launch(port, log_path, env_extra, extra_args=(), model=MODEL):
    env = os.environ.copy()
    env.update(env_extra)
    env["PYTHONPATH"] = os.pathsep.join(p for p in [os.path.join(HERE, "hooks"), env.get("PYTHONPATH")] if p)
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", model,
           *(["--dtype", "bfloat16"] if model == MODEL else []), *COMMON, "--port", str(port), *extra_args]
    return subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
