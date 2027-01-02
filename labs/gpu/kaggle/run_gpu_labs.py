"""[GPU] Kaggle script-kernel entrypoint: run every labs/gpu experiment in one session.

Push with the Kaggle CLI (see labs/gpu/kaggle/README.md):
    kaggle kernels push -p labs/gpu/kaggle --accelerator NvidiaTeslaT4

The kernel mounts the private dataset `wdidada/llm-learning-notes-gpu-labs`
(a snapshot of labs/gpu/) at /kaggle/input/llm-learning-notes-gpu-labs, so it
does NOT need internet access inside Kaggle.

Outputs written to /kaggle/working (saved as kernel output):
    gpu_lab_results.md   human-readable report (env + every step's stdout)
    gpu_lab_results.json machine-readable report
"""
from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time

WORK = "/kaggle/working"
if not os.path.isdir(WORK):
    WORK = os.path.dirname(os.path.abspath(__file__))

STEP_TIMEOUT = 600  # seconds per step


def sh(cmd: list[str], cwd: str | None = None, timeout: int = 120) -> tuple[int, str]:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    try:
        p = subprocess.run(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout, env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return 124, out + f"\n[timeout after {timeout}s]"
    except FileNotFoundError as e:
        return 127, f"[command not found] {e}"


def find_gpu_root() -> str:
    """Locate labs/gpu: local repo checkout first, then mounted Kaggle dataset."""
    here = os.path.dirname(os.path.abspath(__file__))          # .../labs/gpu/kaggle
    candidates = [
        os.environ.get("GPU_LAB_ROOT", ""),
        os.path.dirname(here),                                 # repo checkout: .../labs/gpu
        "/kaggle/input/llm-learning-notes-gpu-labs",           # private dataset snapshot of labs/gpu
    ]
    candidates += sorted(glob.glob("/kaggle/input/*"))
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "triton", "01_fused_softmax.py")) \
                and os.path.isfile(os.path.join(c, "cuda", "01_softmax.cu")):
            return c
    raise SystemExit("cannot locate labs/gpu (looked in repo checkout and /kaggle/input/*)")


def env_report() -> dict:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    rc, out = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"], timeout=30)
    info["nvidia_smi"] = out.strip() if rc == 0 else f"[rc={rc}] {out.strip()}"
    try:
        import torch  # noqa: PLC0415
        info["torch"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
            info["device_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = repr(e)
    try:
        import triton  # noqa: PLC0415
        info["triton"] = triton.__version__
    except Exception as e:  # noqa: BLE001
        info["triton_error"] = repr(e)
    rc, out = sh(["nvcc", "--version"], timeout=30)
    info["nvcc"] = out.strip() if rc == 0 else f"[rc={rc}] {out.strip()}"
    return info


def main() -> int:
    gpu_root = find_gpu_root()
    print(f"[runner] gpu_root={gpu_root}", flush=True)
    info = env_report()
    print("[runner] env=" + json.dumps(info, indent=2), flush=True)

    if not info.get("cuda_available"):
        print("[runner] CUDA not available -> aborting before GPU steps", flush=True)

    steps: list[dict] = []

    def step(name: str, cmd: list[str], cwd: str, timeout: int = STEP_TIMEOUT) -> None:
        t0 = time.time()
        rc, out = sh(cmd, cwd=cwd, timeout=timeout)
        print(out, flush=True)
        steps.append({"name": name, "cmd": cmd, "cwd": cwd, "rc": rc, "seconds": round(time.time() - t0, 2), "output": out})
        print(f"[runner] {name}: rc={rc} elapsed={steps[-1]['seconds']}s", flush=True)

    triton_dir = os.path.join(gpu_root, "triton")
    cuda_dir = os.path.join(gpu_root, "cuda")

    # --- Triton experiments (preinstalled torch/triton on the Kaggle GPU image) ---
    step("01_fused_softmax", [sys.executable, "-u", "01_fused_softmax.py"], triton_dir)
    step("02_flash_attention_lite", [sys.executable, "-u", "02_flash_attention_lite.py"], triton_dir)
    step("03_kv_cache_bench", [sys.executable, "-u", "03_kv_cache_bench.py"], triton_dir)
    step("04_paged_attention_decode", [sys.executable, "-u", "04_paged_attention_decode.py"], triton_dir)

    # --- CUDA C++ experiment: compile with nvcc if present, then run ---
    softmax_bin = os.path.join(WORK, "cuda_01_softmax")
    if shutil.which("nvcc"):
        step("cuda_01_softmax_compile", ["nvcc", "-O2", "-o", softmax_bin, os.path.join(cuda_dir, "01_softmax.cu")], WORK, timeout=300)
        if os.path.isfile(softmax_bin):
            step("cuda_01_softmax_run", [softmax_bin], WORK, timeout=180)
    else:
        steps.append({
            "name": "cuda_01_softmax_compile", "cmd": ["nvcc"], "cwd": WORK, "rc": 127, "seconds": 0.0,
            "output": "[skip] nvcc not found in this image; CUDA lab not compiled",
        })
        print("[runner] nvcc not found -> skip CUDA lab", flush=True)

    # --- write reports ---
    summary = {
        "env": info,
        "gpu_root": gpu_root,
        "steps": [{k: v for k, v in s.items() if k != "output"} for s in steps],
    }
    with open(os.path.join(WORK, "gpu_lab_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "steps": steps}, f, ensure_ascii=False, indent=2)

    lines = ["# labs/gpu Kaggle run report", ""]
    lines.append("## Environment")
    lines.append("```json")
    lines.append(json.dumps(info, indent=2, ensure_ascii=False))
    lines.append("```")
    lines.append("")
    lines.append("## Steps")
    for s in steps:
        lines.append(f"### {s['name']} (rc={s['rc']}, {s['seconds']}s)")
        lines.append("```")
        lines.append(s["output"].rstrip())
        lines.append("```")
        lines.append("")
    with open(os.path.join(WORK, "gpu_lab_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n[runner] wrote gpu_lab_results.md / gpu_lab_results.json", flush=True)
    failed = [s["name"] for s in steps if s["rc"] != 0]
    print(f"[runner] failed steps: {failed}" if failed else "[runner] ALL STEPS OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
