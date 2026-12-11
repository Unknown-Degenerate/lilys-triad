"""Find thread / kernel settings under which torch's CPU math does not hang.

Seen in the wild: inside the container a plain QR / matmul ran for 17+ minutes at 100% of one core.
Each candidate configuration is tried in a *subprocess* with a timeout, so a hang costs seconds, not
an evening. The first configuration that finishes fast is applied to os.environ before torch is
imported in the trainer, and remembered in data/torch_env.json for the next start.

  python -m roguebot.core.torch_env --all     # table of every configuration + CPU / cgroup info
"""
import json
import os
import subprocess
import sys
import time

PROBE = r'''
import time, torch
t = time.time(); a = torch.randn(512, 512)
for _ in range(5): a @ a
mm = time.time() - t; t = time.time()
torch.linalg.qr(torch.randn(1500, 192)); qr = time.time() - t; t = time.time()
torch.nn.Conv2d(14, 32, 3, padding=1)(torch.randn(8, 14, 12, 27)); cv = time.time() - t
print(torch.get_num_threads(), f"{mm:.3f}", f"{qr:.3f}", f"{cv:.3f}")
'''

_ONE = {"OMP_THREAD_LIMIT": None, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
CONFIGS = [
    ("as configured", {}),
    ("single-threaded math", dict(_ONE)),
    ("single-threaded + AVX2 kernels", {**_ONE, "ATEN_CPU_CAPABILITY": "avx2", "DNNL_MAX_CPU_ISA": "AVX2"}),
    ("single-threaded + portable kernels", {**_ONE, "ATEN_CPU_CAPABILITY": "default", "DNNL_MAX_CPU_ISA": "DEFAULT"}),
]
CACHE = os.path.join(os.environ.get("DATA_DIR", "data"), "torch_env.json")
SLOW = 5.0           # seconds: any single probe step above this counts as broken


def probe(overrides, timeout=60, code=PROBE):
    """-> (timings, error). timings = [threads, matmul_s, qr_s, conv_s] as strings."""
    env = dict(os.environ)
    for k, v in overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    try:
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"no answer after {timeout}s"
    if r.returncode != 0:
        return None, (r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1][:200]
    parts = r.stdout.split()
    if len(parts) != 4:
        return None, f"unexpected output {r.stdout!r}"
    return parts, None


def _healthy(res):
    return res is not None and max(float(x) for x in res[1:]) < SLOW


def _cached():
    try:
        return json.load(open(CACHE)).get("config")
    except (OSError, ValueError):
        return None


def ensure_torch_works(timeout=None):
    """Pick the first working configuration and apply it. Exits with a clear message if none works."""
    if os.environ.get("TORCH_ENV_PROBE", "1") == "0":
        return
    timeout = timeout or int(os.environ.get("TORCH_PROBE_TIMEOUT", "60"))
    order = sorted(CONFIGS, key=lambda c: c[0] != _cached())          # last known good first
    for name, overrides in order:
        t = time.time()
        res, err = probe(overrides, timeout)
        if _healthy(res):
            for k, v in overrides.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            try:
                os.makedirs(os.path.dirname(CACHE) or ".", exist_ok=True)
                json.dump({"config": name}, open(CACHE, "w"))
            except OSError:
                pass
            print(f"[TorchEnv] using '{name}' (threads={res[0]} matmul={res[1]}s qr={res[2]}s conv={res[3]}s, "
                  f"probe {time.time() - t:.0f}s)", flush=True)
            return
        print(f"[TorchEnv] '{name}' does not work: {err or 'too slow: ' + ' '.join(res)}", flush=True)
    sys.exit("[TorchEnv] torch's CPU math hangs or crashes under every configuration tried. Run "
             "'./rebuild_bots.sh probe' and send the table; the cause is probably the host CPU / container CPU limits.")


def diagnostics():
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        except subprocess.SubprocessError:
            return "?"
    print("cpus visible:", os.cpu_count(), "| affinity:", len(os.sched_getaffinity(0)))
    print("cgroup cpu limit:", sh("cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null"))
    print("model:", sh("grep -m1 'model name' /proc/cpuinfo"))
    print("flags:", sh("grep -m1 -o -w -E 'avx512f|avx2|avx|sse4_2' /proc/cpuinfo | sort -u | tr '\\n' ' '"))
    print("env:", {k: os.environ.get(k) for k in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    print("torch:", sh(f"{sys.executable} -c 'import torch;print(torch.__version__)'"))


if __name__ == "__main__":
    diagnostics()
    print(f"{'configuration':38s} threads  matmul     qr    conv")
    for name, ov in CONFIGS:
        res, err = probe(ov, int(os.environ.get("TORCH_PROBE_TIMEOUT", "40")))
        print(f"{name:38s} " + (f"{res[0]:>7s} {res[1]:>7s} {res[2]:>6s} {res[3]:>6s}" if res else f"  {err}"))
