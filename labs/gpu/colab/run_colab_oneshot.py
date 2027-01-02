#!/usr/bin/env python3
"""[GPU] Colab one-shot driver for labs/gpu (used with Colab CLI in WSL).

    colab run --gpu T4 --timeout 600 -s llm-learning-gpu labs/gpu/colab/run_colab_oneshot.py

`colab run` = create a fresh GPU VM + execute THIS file on the VM + release the VM
afterwards (whether the script succeeds or fails).  On the VM this script:
  1) prints GPU / torch / triton / nvcc info;
  2) git-clones the public repo `edidada/llm-learning-notes` (branch main) to /content;
  3) runs labs/gpu/triton/{01,02,03,04}_*.py one by one, then compiles+runs
     labs/gpu/cuda/01_softmax.cu with nvcc;
  4) writes /content/gpu_lab_results.md and prints it.

Note: child stdout MUST be streamed line by line with print(flush=True); the Colab
kernel only relays this Python process's own stdout (iopub), and 30 s of silence
makes the CLI time out.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

REPO_URL = "https://github.com/edidada/llm-learning-notes.git"
BRANCH = "main"
REPO_DIR = "/content/llm-learning-notes"
REPORT = "/content/gpu_lab_results.md"
STEP_TIMEOUT = 600

_buf: list[str] = []


def run(cmd: str, timeout: int = STEP_TIMEOUT) -> tuple[int, str]:
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(
        ["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert proc.stdout is not None
    lines: list[str] = []
    t0 = time.time()
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
        if time.time() - t0 > timeout:
            proc.kill()
            lines.append(f"\n[timeout after {timeout}s]\n")
            break
    rc = proc.wait()
    print(f"[exit {rc}]", flush=True)
    out = "".join(lines)
    _buf.append(f"$ {cmd}\n{out}[exit {rc}]\n")
    return rc, out


def main() -> int:
    run("nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true", 30)
    run('python3 -c "import torch, triton; print(\'torch\', torch.__version__, \'cuda\', torch.version.cuda, \'avail\', torch.cuda.is_available(), \'triton\', triton.__version__)"', 120)
    run("nvcc --version | tail -2 || true", 30)

    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        rc, _ = run(f"git clone -q --branch {BRANCH} {REPO_URL} {REPO_DIR}", 180)
        if rc != 0:
            print("[colab-run] git clone failed", flush=True)
            return 2
    run(f"git -C {REPO_DIR} log --oneline -1", 30)

    gpu = f"{REPO_DIR}/labs/gpu"
    rcs: dict[str, int] = {}
    for name in ("01_fused_softmax.py", "02_flash_attention_lite.py", "03_kv_cache_bench.py",
                 "04_paged_attention_decode.py"):
        rcs[name], _ = run(f"cd {gpu}/triton && python3 -u {name}")

    rcs["nvcc compile"], _ = run(f"nvcc -O2 -o /content/cuda_01_softmax {gpu}/cuda/01_softmax.cu", 300)
    if rcs["nvcc compile"] == 0:
        rcs["cuda run"], _ = run("/content/cuda_01_softmax", 180)
    else:
        rcs["cuda run"] = -1

    summary = "\n".join(f"- {k}: {'OK' if v == 0 else f'FAILED (rc={v})'}" for k, v in rcs.items())
    body = "# labs/gpu Colab one-shot report\n\n## Steps\n" + summary + "\n\n## Output\n```\n" + "\n".join(_buf) + "\n```\n"
    try:
        with open(REPORT, "w", encoding="utf-8") as f:
            f.write(body)
    except OSError as e:
        print(f"[colab-run] could not write {REPORT}: {e}", flush=True)

    print("\n===== SUMMARY =====\n" + summary, flush=True)
    return 0 if all(v == 0 for v in rcs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
