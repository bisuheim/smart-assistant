#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sys_cap_check.py
Quick capability & micro-benchmark for your machine (Linux/macOS/Windows).
- Reports CPU, RAM, Disk, OS, Python, and (if available) GPU info.
- Runs small CPU/Numpy micro-benchmarks (+ optional PyTorch).
- Estimates a composite "score" so you can compare after upgrades.
"""

import os, sys, time, platform, subprocess, json, shutil
from datetime import datetime


# ---------- optional imports ----------
def try_import(name):
    try:
        return __import__(name)
    except Exception:
        return None


psutil = try_import("psutil")
numpy = try_import("numpy")
torch = try_import("torch")
faiss = try_import("faiss") or try_import("faiss_cpu")
pynvml = try_import("pynvml")


# ---------- helpers ----------
def hr_bytes(n):
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    n = float(n)
    while n >= 1024 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    return f"{n:.2f} {units[i]}"


def safe_call(cmd):
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.STDOUT, shell=True, timeout=5
        )
        return out.decode(errors="ignore").strip()
    except Exception:
        return ""


def has_cuda():
    if torch is not None:
        try:
            return torch.cuda.is_available()
        except Exception:
            return False
    return False


def cpu_info():
    cpu = {}
    try:
        cpu["model"] = (
            platform.processor()
            or safe_call("lscpu | grep 'Model name' | cut -d: -f2").strip()
        )
    except Exception:
        cpu["model"] = platform.processor()
    cpu["cores_logical"] = os.cpu_count() or 1
    # physical cores via psutil if available
    if psutil and hasattr(psutil, "cpu_count"):
        try:
            cpu["cores_physical"] = (
                psutil.cpu_count(logical=False) or cpu["cores_logical"]
            )
        except Exception:
            cpu["cores_physical"] = cpu["cores_logical"]
    else:
        cpu["cores_physical"] = cpu["cores_logical"]
    return cpu


def ram_info():
    if psutil:
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        return {
            "total": vm.total,
            "available": vm.available,
            "swap_total": getattr(sm, "total", 0),
        }
    # fallback
    return {"total": 0, "available": 0, "swap_total": 0}


def disk_info():
    try:
        total, used, free = shutil.disk_usage("/")
        return {"total": total, "free": free}
    except Exception:
        return {"total": 0, "free": 0}


def gpu_info():
    info = {"available": False}
    # Torch CUDA
    if has_cuda():
        try:
            num = torch.cuda.device_count()
            info["available"] = True
            info["count"] = num
            info["devices"] = []
            for i in range(num):
                name = torch.cuda.get_device_name(i)
                cap_major, cap_minor = torch.cuda.get_device_capability(i)
                info["devices"].append(
                    {"id": i, "name": name, "capability": f"{cap_major}.{cap_minor}"}
                )
        except Exception:
            pass
    # NVML (more details)
    if pynvml:
        try:
            pynvml.nvmlInit()
            nvcount = pynvml.nvmlDeviceGetCount()
            info["available"] = True
            info.setdefault("devices", [])
            for i in range(nvcount):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(h).decode()
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                info["devices"].append(
                    {
                        "id": i,
                        "name": name,
                        "vram_total": mem.total,
                        "vram_free": mem.free,
                    }
                )
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return info


# ---------- micro benchmarks ----------
def bench_cpu_python(n=5_000_00):  # 500k ops
    t0 = time.perf_counter()
    s = 0
    for i in range(n):
        s += (i % 7) * (i % 13)
    dt = time.perf_counter() - t0
    return {"ops": n, "time_s": dt, "ops_per_s": n / dt if dt > 0 else float("inf")}


def bench_numpy_matmul(size=1024):
    if numpy is None:
        return {"error": "numpy not installed"}
    a = numpy.random.rand(size, size).astype("float32")
    b = numpy.random.rand(size, size).astype("float32")
    t0 = time.perf_counter()
    c = a @ b
    dt = time.perf_counter() - t0
    gflops = (2.0 * size**3) / (dt * 1e9)  # naive GFLOPS estimate
    # free memory
    del a, b, c
    return {"size": size, "time_s": dt, "est_gflops": gflops}


def bench_numpy_mem_bw(n_elems=100_000_000):  # ~400MB float32
    if numpy is None:
        return {"error": "numpy not installed"}
    try:
        a = numpy.ones(n_elems, dtype="float32")
        b = numpy.ones(n_elems, dtype="float32")
        t0 = time.perf_counter()
        c = a + b
        dt = time.perf_counter() - t0
        bytes_moved = a.nbytes + b.nbytes + c.nbytes
        gbps = bytes_moved / dt / 1e9
        del a, b, c
        return {"bytes": bytes_moved, "time_s": dt, "throughput_GBps": gbps}
    except MemoryError:
        return {"error": "MemoryError (reduce n_elems)"}


def bench_disk(tmpfile="._bench_tmp.bin", size_mb=512):
    buf = os.urandom(1024 * 1024)  # 1MB buffer
    t0 = time.perf_counter()
    with open(tmpfile, "wb") as f:
        for _ in range(size_mb):
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
    write_dt = time.perf_counter() - t0

    t1 = time.perf_counter()
    with open(tmpfile, "rb") as f:
        while f.read(1024 * 1024):
            pass
    read_dt = time.perf_counter() - t1

    try:
        os.remove(tmpfile)
    except Exception:
        pass

    return {
        "size_mb": size_mb,
        "write_MBps": size_mb / write_dt,
        "read_MBps": size_mb / read_dt,
    }


def bench_torch_matmul(size=2048):
    if torch is None:
        return {"error": "torch not installed"}
    dev = "cuda" if has_cuda() else "cpu"
    a = torch.rand(size, size, device=dev)
    b = torch.rand(size, size, device=dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ops = 2.0 * size**3
    gflops = ops / dt / 1e9
    del a, b, c
    return {"device": dev, "size": size, "time_s": dt, "est_gflops": gflops}


# ---------- composite score ----------
def compute_score(results):
    # Normalize to reference targets to get a 0..100 score per test, then average
    # Reference values (rough, CPU-only baseline):
    ref = {
        "py_ops_per_s": 25_000_000,  # Python loop ops/s
        "np_gflops": 20.0,  # matrix 1024x1024 on mid CPU
        "mem_gbps": 15.0,  # memory throughput
        "disk_read_MBps": 500.0,  # SSD
        "disk_write_MBps": 400.0,  # SSD
        "torch_gflops_cpu": 30.0,  # matmul 2048 on CPU
    }

    scores = []

    if "bench_cpu_python" in results:
        v = results["bench_cpu_python"]["ops_per_s"]
        scores.append(min(100.0, 100.0 * v / ref["py_ops_per_s"]))

    if (
        "bench_numpy_matmul" in results
        and "est_gflops" in results["bench_numpy_matmul"]
    ):
        v = results["bench_numpy_matmul"]["est_gflops"]
        scores.append(min(100.0, 100.0 * v / ref["np_gflops"]))

    if (
        "bench_numpy_mem_bw" in results
        and "throughput_GBps" in results["bench_numpy_mem_bw"]
    ):
        v = results["bench_numpy_mem_bw"]["throughput_GBps"]
        scores.append(min(100.0, 100.0 * v / ref["mem_gbps"]))

    if "bench_disk" in results:
        rd = results["bench_disk"]["read_MBps"]
        wr = results["bench_disk"]["write_MBps"]
        scores.append(min(100.0, 100.0 * rd / ref["disk_read_MBps"]))
        scores.append(min(100.0, 100.0 * wr / ref["disk_write_MBps"]))

    if (
        "bench_torch_matmul" in results
        and "est_gflops" in results["bench_torch_matmul"]
    ):
        v = results["bench_torch_matmul"]["est_gflops"]
        scores.append(min(100.0, 100.0 * v / ref["torch_gflops_cpu"]))

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


# ---------- main ----------
def main():
    print("=" * 100)
    print("System Capability Check — Local AI readiness")
    print(f"Time: {datetime.now().isoformat(sep=' ', timespec='seconds')}")
    print("=" * 100)

    # System info
    print("\n[ System ]")
    print(f"OS      : {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python  : {platform.python_version()}")
    ci = cpu_info()
    print(f"CPU     : {ci.get('model','?').strip()}")
    print(
        f"Cores   : {ci.get('cores_physical','?')} physical / {ci.get('cores_logical','?')} logical"
    )
    ri = ram_info()
    print(
        f"RAM     : total={hr_bytes(ri['total'])}, available={hr_bytes(ri['available'])}, swap={hr_bytes(ri['swap_total'])}"
    )
    di = disk_info()
    print(f"Disk    : total={hr_bytes(di['total'])}, free={hr_bytes(di['free'])}")

    # GPU
    gi = gpu_info()
    print("\n[ GPU ]")
    if gi.get("available"):
        for d in gi.get("devices", []):
            vram = (
                f", vram_total={hr_bytes(d['vram_total'])}" if "vram_total" in d else ""
            )
            print(
                f"- id={d.get('id','?')} name={d.get('name','?')}{vram} cap={d.get('capability','?')}"
            )
    else:
        print("No CUDA-capable GPU detected (or not configured).")

    # Libraries availability
    print("\n[ Libraries ]")
    print(f"psutil      : {'OK' if psutil else 'missing'}")
    print(f"numpy       : {'OK' if numpy else 'missing'}")
    print(
        f"torch       : {'OK' if torch else 'missing'} | CUDA: {'yes' if has_cuda() else 'no'}"
    )
    print(f"faiss       : {'OK' if faiss else 'missing'}")
    print(f"pynvml      : {'OK' if pynvml else 'missing'}")

    # Benchmarks
    results = {}
    print("\n[ Benchmarks ]")
    # 1) Python loops
    r = bench_cpu_python(n=500_000)
    results["bench_cpu_python"] = r
    print(f"- Python loops: {r['ops_per_s']/1e6:.2f} Mops/s  (time {r['time_s']:.3f}s)")

    # 2) Numpy matmul
    if numpy:
        r = bench_numpy_matmul(size=1024)
        results["bench_numpy_matmul"] = r
        if "error" in r:
            print(f"- NumPy matmul: ERROR {r['error']}")
        else:
            print(
                f"- NumPy matmul: {r['est_gflops']:.2f} GFLOPS  (time {r['time_s']:.3f}s)"
            )

        r = bench_numpy_mem_bw(n_elems=50_000_000)  # ~200MB
        results["bench_numpy_mem_bw"] = r
        if "error" in r:
            print(f"- NumPy memory BW: ERROR {r['error']}")
        else:
            print(
                f"- NumPy memory BW: {r['throughput_GBps']:.2f} GB/s  (time {r['time_s']:.3f}s)"
            )
    else:
        print("- NumPy tests skipped (numpy missing)")

    # 3) Disk R/W
    r = bench_disk(size_mb=256)
    results["bench_disk"] = r
    print(
        f"- Disk write: {r['write_MBps']:.1f} MB/s, read: {r['read_MBps']:.1f} MB/s (file 256MB)"
    )

    # 4) Torch matmul
    if torch:
        r = bench_torch_matmul(size=1024 if not has_cuda() else 2048)
        results["bench_torch_matmul"] = r
        if "error" in r:
            print(f"- Torch matmul: ERROR {r['error']}")
        else:
            print(
                f"- Torch matmul [{r['device']}]: {r['est_gflops']:.2f} GFLOPS (time {r['time_s']:.3f}s)"
            )
    else:
        print("- Torch test skipped (torch missing)")

    score = compute_score(results)
    print("\n[ Composite Score ]")
    print(f"Local AI readiness score: {score:.1f} / 100")
    if score < 25:
        print("→ مناسب لمهام نصية خفيفة جدًا (نماذج صغيرة مثل distilgpt2).")
    elif score < 50:
        print("→ جيد لمهام محلية خفيفة/متوسطة (استرجاع + توليد صغير).")
    elif score < 75:
        print("→ قوي لتجارب نماذج 7B مضغوطة وRAG جاد.")
    else:
        print("→ ممتاز لتشغيل نماذج أكبر أو مهام رؤية/صوت محليًا.")

    print("\nDone.")
    # Optionally dump JSON
    if "--json" in sys.argv:
        print(json.dumps({"results": results, "score": score}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
