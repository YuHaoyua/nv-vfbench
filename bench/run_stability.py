#!/usr/bin/env python3
"""Concurrent multi-GPU deterministic stability & telemetry suite.

Runs multi-precision cuBLAS/cuBLASLt GEMM verification, hot-restart FP32, and
SplitMix64 VRAM integrity verification concurrently across all selected GPUs
while sampling power, clocks, temperature, core voltage, and NVIDIA Xid logs.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nv_vfbench.nvapi import NvApiBackend, NvApiError  # noqa: E402

DEFAULT_MODES = ("fp8", "fp16", "bf16", "tf32", "fp32")
TFLOPS_RE = re.compile(r"TFLOPS=([0-9.]+)")
CYCLES_RE = re.compile(r"CYCLES=([0-9]+)")


def detect_gpu_count() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        text=True,
        timeout=5,
    )
    return len([line for line in out.splitlines() if line.strip()])


def check_new_xids(since_epoch: float) -> Tuple[Optional[List[str]], Optional[str]]:
    """Best-effort check of kernel journal for NVIDIA Xid lines since ``since_epoch``."""
    try:
        out = subprocess.check_output(
            [
                "journalctl",
                "-k",
                "--no-pager",
                "--since",
                f"@{int(since_epoch)}",
                "-g",
                "NVRM: Xid",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        lines = [ln.strip() for ln in out.splitlines() if "Xid" in ln]
        return lines, None
    except subprocess.CalledProcessError as exc:
        # journalctl exits 1 when no matches found
        if exc.returncode == 1:
            return [], None
        return None, f"journalctl exited {exc.returncode}"
    except Exception as exc:
        return None, str(exc)


class TelemetrySampler:
    """Background sampler collecting nvidia-smi metrics and optional NVAPI voltage."""

    def __init__(self, gpu_indices: Sequence[int], interval_s: float = 0.5) -> None:
        self.gpu_indices = list(gpu_indices)
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: Dict[int, List[Dict[str, float]]] = {i: [] for i in self.gpu_indices}
        self._nvapi: Optional[NvApiBackend] = None
        self._nvapi_handles: List[int] = []
        try:
            backend = NvApiBackend()
            devices = backend.enum_gpus()
            ordered_handles = [devices[bus] for bus in sorted(devices)]
            if len(ordered_handles) >= max(self.gpu_indices) + 1:
                self._nvapi = backend
                self._nvapi_handles = ordered_handles
        except Exception:
            self._nvapi = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,power.draw,clocks.gr,temperature.gpu,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                )
                elapsed = time.monotonic() - t0
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) != 5:
                        continue
                    idx = int(parts[0])
                    if idx not in self.samples:
                        continue
                    util = float(parts[4])
                    if elapsed < 2.5 or util < 50.0:
                        continue
                    row = {
                        "power_w": float(parts[1]),
                        "core_mhz": float(parts[2]),
                        "core_c": float(parts[3]),
                    }
                    if self._nvapi is not None:
                        try:
                            row["voltage_mv"] = self._nvapi.get_core_voltage_uv(
                                self._nvapi_handles[idx]
                            ) / 1000.0
                        except NvApiError:
                            pass
                    self.samples[idx].append(row)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summarize(self, gpu_idx: int) -> Dict[str, str]:
        rows = self.samples.get(gpu_idx, [])
        if not rows:
            return {
                "core_mhz_median": "",
                "voltage_mv_median": "",
                "power_w_median": "",
                "core_c_peak": "",
            }
        volts = [r["voltage_mv"] for r in rows if "voltage_mv" in r]
        return {
            "core_mhz_median": f"{statistics.median(r['core_mhz'] for r in rows):.1f}",
            "voltage_mv_median": f"{statistics.median(volts):.1f}" if volts else "",
            "power_w_median": f"{statistics.median(r['power_w'] for r in rows):.2f}",
            "core_c_peak": f"{max(r['core_c'] for r in rows):.1f}",
        }


def run_stage(
    name: str,
    gpu_indices: Sequence[int],
    cmd_builder,
    expected_unit: str,
    value_regex: re.Pattern,
) -> List[Dict[str, str]]:
    print(f"\n==> Running stage '{name}' concurrently on GPUs {list(gpu_indices)} ...", flush=True)
    sampler = TelemetrySampler(gpu_indices)
    sampler.start()
    procs: Dict[int, subprocess.Popen] = {}
    base_env = os.environ.copy()
    base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    for idx in gpu_indices:
        env = base_env.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(idx)
        procs[idx] = subprocess.Popen(
            cmd_builder(idx),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

    rows: List[Dict[str, str]] = []
    failed = False
    for idx, proc in procs.items():
        stdout, stderr = proc.communicate()
        ok = proc.returncode == 0 and "CHECK=OK" in stdout
        if not ok:
            failed = True
        match = value_regex.search(stdout)
        val = match.group(1) if match else ""
        tel = sampler.summarize(idx)
        row = {
            "stage": name,
            "gpu": str(idx),
            "check": "OK" if ok else f"FAIL({proc.returncode})",
            "unit": expected_unit,
            "result": val,
            **tel,
        }
        rows.append(row)
        print(
            f"  GPU {idx}: {row['check']} {val} {expected_unit} | "
            f"clk={tel['core_mhz_median']} MHz v={tel['voltage_mv_median'] or 'n/a'} mV "
            f"pwr={tel['power_w_median']} W peak={tel['core_c_peak']} C",
            flush=True,
        )
        if not ok and stderr.strip():
            print(f"  GPU {idx} stderr: {stderr.strip()}", file=sys.stderr, flush=True)

    sampler.stop()
    if failed:
        raise RuntimeError(f"Stage '{name}' failed numerical verification or exited non-zero")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-GPU deterministic GEMM + VRAM stability verification."
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        help="GPU indices (PCI_BUS_ID order). Defaults to all detected GPUs.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=list(DEFAULT_MODES),
        help="GEMM precisions to test (default: fp8 fp16 bf16 tf32 fp32)",
    )
    parser.add_argument("--gemm-seconds", type=int, default=60, help="Duration per GEMM mode (s)")
    parser.add_argument(
        "--hot-restart-seconds",
        type=int,
        default=30,
        help="Hot-restart FP32 duration (s); 0 to skip",
    )
    parser.add_argument("--vram-seconds", type=int, default=60, help="VRAM verify duration (s); 0 to skip")
    parser.add_argument("--vram-gib", type=int, help="Explicit GiB for VRAM verify (default: auto 85%% free)")
    parser.add_argument("--output-csv", type=Path, help="Optional path to save summary CSV")
    args = parser.parse_args()

    bench_dir = Path(__file__).resolve().parent
    matmul_bin = bench_dir / "matmul_verify"
    vram_bin = bench_dir / "vram_verify"
    if not matmul_bin.exists() or (args.vram_seconds > 0 and not vram_bin.exists()):
        print(f"Compiled binaries not found in {bench_dir}. Run `make -C {bench_dir}` first.", file=sys.stderr)
        return 1

    gpu_indices = args.gpus if args.gpus is not None else list(range(detect_gpu_count()))
    if not gpu_indices:
        print("No GPUs detected.", file=sys.stderr)
        return 1

    start_epoch = time.time()
    all_rows: List[Dict[str, str]] = []
    try:
        for mode in args.modes:
            all_rows.extend(
                run_stage(
                    mode,
                    gpu_indices,
                    lambda _idx, m=mode: [str(matmul_bin), m, str(args.gemm_seconds)],
                    "TFLOPS",
                    TFLOPS_RE,
                )
            )
        if args.hot_restart_seconds > 0:
            all_rows.extend(
                run_stage(
                    "fp32-hot-restart",
                    gpu_indices,
                    lambda _idx: [str(matmul_bin), "fp32", str(args.hot_restart_seconds)],
                    "TFLOPS",
                    TFLOPS_RE,
                )
            )
        if args.vram_seconds > 0:
            vram_cmd = [str(vram_bin), str(args.vram_seconds)]
            if args.vram_gib is not None:
                vram_cmd.append(str(args.vram_gib))
            all_rows.extend(
                run_stage(
                    "vram",
                    gpu_indices,
                    lambda _idx: vram_cmd,
                    "cycles",
                    CYCLES_RE,
                )
            )
    except RuntimeError as exc:
        print(f"\nSTABILITY FAILED: {exc}", file=sys.stderr)
        return 2
    finally:
        if args.output_csv and all_rows:
            fieldnames = [
                "stage",
                "gpu",
                "check",
                "unit",
                "result",
                "core_mhz_median",
                "voltage_mv_median",
                "power_w_median",
                "core_c_peak",
            ]
            with args.output_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(all_rows)
            print(f"\nSaved summary CSV to {args.output_csv}")

    xids, xid_err = check_new_xids(start_epoch)
    if xid_err:
        print(f"\nWarning: could not check kernel Xid log ({xid_err}); inspect `dmesg` manually.")
    elif xids:
        print(f"\nSTABILITY FAILED: {len(xids)} NVIDIA Xid event(s) detected during run:", file=sys.stderr)
        for line in xids[:10]:
            print(f"  {line}", file=sys.stderr)
        return 3
    else:
        print("\nKernel journal check: 0 NVIDIA Xid events during run.")

    print("ALL STAGES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
