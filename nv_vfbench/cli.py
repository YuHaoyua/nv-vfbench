"""Command-line interface for headless Linux NVIDIA per-point V/F curve tuning."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .curve import (
    DEFAULT_MAX_OFFSET_KHZ,
    DEFAULT_MIN_OFFSET_KHZ,
    ShiftSpec,
    ShoulderSpec,
    apply_shoulder,
    atomic_apply_curves,
    compute_voltage_shift_offsets,
    nudge_voltage_band,
    validate_offsets,
)
from .nvapi import GpuCurveState, NvApiBackend, NvApiError


def parse_bus_selector(raw: str) -> int:
    """Parse a GPU PCI bus identifier such as ``01``, ``81``, ``0x81``, or ``0000:81:00.0``."""
    token = raw.strip().lower()
    if ":" in token:
        parts = token.split(":")
        # 00000000:81:00.0 or 0000:81:00.0 or 81:00.0
        bus_hex = parts[-2]
        return int(bus_hex, 16)
    if token.startswith("0x"):
        return int(token, 16)
    return int(token, 16)


def select_gpus(
    available: Mapping[int, int],
    selectors: Optional[Sequence[str]],
) -> List[int]:
    """Select target PCI bus IDs from available GPUs."""
    if not selectors or any(s.lower() == "all" for s in selectors):
        return sorted(available.keys())
    chosen: List[int] = []
    for raw in selectors:
        bus_id = parse_bus_selector(raw)
        if bus_id not in available:
            known = ", ".join(f"{b:02x}" for b in sorted(available))
            raise ValueError(f"GPU bus {raw!r} (0x{bus_id:02x}) not found. Available: {known}")
        if bus_id not in chosen:
            chosen.append(bus_id)
    return chosen


def query_gpu_names_best_effort() -> Dict[int, str]:
    """Best-effort query of GPU names via nvidia-smi for display in ``list``."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id,name", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {}
    names: Dict[int, str] = {}
    for line in out.splitlines():
        if "," not in line:
            continue
        bus_str, name = line.split(",", 1)
        try:
            names[parse_bus_selector(bus_str)] = name.strip()
        except ValueError:
            continue
    return names


def serialize_snapshot(
    curves: Mapping[int, Mapping[int, int]],
    metadata: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """Build a structured JSON-serializable snapshot payload."""
    payload: Dict[str, object] = {
        "format_version": 1,
        "gpus": {
            f"{bus_id:02x}": {
                "bus_id": int(bus_id),
                "offsets_khz": {str(idx): int(off) for idx, off in sorted(offsets.items())},
            }
            for bus_id, offsets in sorted(curves.items())
        },
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    return payload


def load_snapshot(path: Path) -> Dict[int, Dict[int, int]]:
    """Load a snapshot JSON file (structured v1 format or simple ``{bus_id: {idx: khz}}``)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected JSON object at top level")

    result: Dict[int, Dict[int, int]] = {}
    if "gpus" in raw and isinstance(raw["gpus"], dict):
        for slot_key, entry in raw["gpus"].items():
            if not isinstance(entry, dict) or "offsets_khz" not in entry:
                raise ValueError(f"{path}: malformed GPU entry for {slot_key!r}")
            bus_id = int(entry["bus_id"]) if "bus_id" in entry else parse_bus_selector(slot_key)
            result[bus_id] = {int(k): int(v) for k, v in entry["offsets_khz"].items()}
        return result

    # Legacy plain mapping: {"1": {"0": 0, ...}, "129": {...}}
    for key, table in raw.items():
        if not isinstance(table, dict):
            raise ValueError(f"{path}: expected dict for GPU {key!r}")
        bus_id = int(key, 10) if key.isdigit() else parse_bus_selector(key)
        result[bus_id] = {int(k): int(v) for k, v in table.items()}
    return result


def cmd_list(args: argparse.Namespace, backend: NvApiBackend) -> int:
    devices = backend.enum_gpus()
    names = query_gpu_names_best_effort()
    print(f"{'BUS':<6} {'VOLTAGE':>9} {'POINTS':>6} {'ACTIVE':>6} {'MIN/MAX MHz':>14}  NAME")
    for bus_id, handle in devices.items():
        try:
            uv = backend.get_core_voltage_uv(handle)
            v_str = f"{uv / 1000.0:.1f} mV"
        except NvApiError:
            v_str = "n/a"
        state = backend.read_curve(bus_id, handle)
        offs = [p.offset_khz for p in state.points]
        active = sum(1 for v in offs if v != 0)
        lo = min(offs) / 1000.0 if offs else 0.0
        hi = max(offs) / 1000.0 if offs else 0.0
        name = names.get(bus_id, "")
        print(
            f"{bus_id:02x}     {v_str:>9} {len(offs):>6} {active:>6} "
            f"{lo:>+6.0f}/{hi:>+6.0f}  {name}"
        )
    return 0


def cmd_dump(args: argparse.Namespace, backend: NvApiBackend) -> int:
    devices = backend.enum_gpus()
    targets = select_gpus(devices, args.gpu)
    writer = csv.writer(sys.stdout) if args.csv else None
    if writer:
        writer.writerow(["bus", "index", "base_mv", "base_mhz", "current_mv", "current_mhz", "offset_mhz"])
    for bus_id in targets:
        state = backend.read_curve(bus_id, devices[bus_id])
        if not writer:
            print(f"# GPU {bus_id:02x} (editable points={len(state.points)}, base_supported={state.base_supported})")
            print(f"{'IDX':>4} {'BASE_mV':>8} {'BASE_MHz':>9} {'CURR_mV':>8} {'CURR_MHz':>9} {'OFF_MHz':>8}")
        for p in sorted(state.points, key=lambda x: (x.base_uv, x.index)):
            base_mv = p.base_uv / 1000.0
            if args.min_mv is not None and base_mv < args.min_mv:
                continue
            if args.max_mv is not None and base_mv > args.max_mv:
                continue
            if writer:
                writer.writerow([
                    f"{bus_id:02x}",
                    p.index,
                    f"{base_mv:.3f}",
                    f"{p.base_khz / 1000.0:.1f}",
                    f"{p.current_uv / 1000.0:.3f}",
                    f"{p.current_khz / 1000.0:.1f}",
                    f"{p.offset_khz / 1000.0:.1f}",
                ])
            else:
                print(
                    f"{p.index:>4} {base_mv:>8.1f} {p.base_khz / 1000.0:>9.0f} "
                    f"{p.current_uv / 1000.0:>8.1f} {p.current_khz / 1000.0:>9.0f} "
                    f"{p.offset_khz / 1000.0:>+8.0f}"
                )
    return 0


def cmd_snapshot(args: argparse.Namespace, backend: NvApiBackend) -> int:
    devices = backend.enum_gpus()
    targets = select_gpus(devices, args.gpu)
    curves = {bus_id: backend.read_curve(bus_id, devices[bus_id]).offsets_map() for bus_id in targets}
    payload = serialize_snapshot(curves, metadata={"source": "live-snapshot"})
    out_path = Path(args.output)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for bus_id, offs in curves.items():
        active = sum(1 for v in offs.values() if v != 0)
        print(f"Saved GPU {bus_id:02x}: {len(offs)} points ({active} non-zero) -> {out_path}")
    return 0


def cmd_plan(args: argparse.Namespace, backend: NvApiBackend) -> int:
    devices = backend.enum_gpus()
    targets = select_gpus(devices, args.gpu)
    shift_spec = ShiftSpec(
        shift_mv=args.shift_mv,
        taper_low_mv=args.taper_low_mv,
        taper_high_mv=args.taper_high_mv,
        max_offset_mhz=args.max_offset_mhz,
    )
    shoulder_spec: Optional[ShoulderSpec] = None
    if args.shoulder is not None:
        amp, left, flat_lo, flat_hi, right = args.shoulder
        shoulder_spec = ShoulderSpec(amp, left, flat_lo, flat_hi, right)

    planned: Dict[int, Dict[int, int]] = {}
    for bus_id in targets:
        state = backend.read_curve(bus_id, devices[bus_id])
        offsets = compute_voltage_shift_offsets(state, shift_spec)
        if shoulder_spec is not None:
            offsets = apply_shoulder(
                state,
                offsets,
                shoulder_spec,
                max_offset_khz=int(round(args.hard_max_offset_mhz * 1000)),
            )
        planned[bus_id] = offsets
        active = sum(1 for v in offsets.values() if v != 0)
        max_mhz = max(offsets.values()) / 1000.0 if offsets else 0.0
        min_mhz = min(offsets.values()) / 1000.0 if offsets else 0.0
        print(
            f"Planned GPU {bus_id:02x}: {active}/{len(offsets)} active points, "
            f"offset range [{min_mhz:+.0f}, {max_mhz:+.0f}] MHz"
        )

    if args.output:
        meta: Dict[str, object] = {
            "shift_mv": args.shift_mv,
            "taper_low_mv": args.taper_low_mv,
            "taper_high_mv": args.taper_high_mv,
            "max_offset_mhz": args.max_offset_mhz,
        }
        if shoulder_spec is not None:
            meta["shoulder"] = {
                "amplitude_mhz": shoulder_spec.amplitude_mhz,
                "left_mv": shoulder_spec.left_mv,
                "flat_low_mv": shoulder_spec.flat_low_mv,
                "flat_high_mv": shoulder_spec.flat_high_mv,
                "right_mv": shoulder_spec.right_mv,
            }
        payload = serialize_snapshot(planned, metadata=meta)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote plan to {args.output}")
    return 0


def cmd_nudge(args: argparse.Namespace, backend: NvApiBackend) -> int:
    devices = backend.enum_gpus()
    in_tables = load_snapshot(Path(args.input))
    targets = select_gpus(devices, args.gpu)
    updated: Dict[int, Dict[int, int]] = dict(in_tables)

    for bus_id in targets:
        if bus_id not in in_tables:
            raise ValueError(f"GPU {bus_id:02x} not present in {args.input}")
        state = backend.read_curve(bus_id, devices[bus_id])
        new_offsets, modified = nudge_voltage_band(
            state,
            in_tables[bus_id],
            low_mv=args.low_mv,
            high_mv=args.high_mv,
            delta_mhz=args.delta_mhz,
            min_offset_khz=int(round(args.min_offset_mhz * 1000)),
            max_offset_khz=int(round(args.max_offset_mhz * 1000)),
            enforce_monotonic=not args.no_monotonic,
        )
        updated[bus_id] = new_offsets
        print(
            f"GPU {bus_id:02x}: nudged {len(modified)} points in "
            f"[{args.low_mv:.1f}, {args.high_mv:.1f}] mV by {args.delta_mhz:+d} MHz"
        )

    payload = serialize_snapshot(
        updated,
        metadata={
            "source": str(args.input),
            "nudge": {
                "gpus": [f"{b:02x}" for b in targets],
                "low_mv": args.low_mv,
                "high_mv": args.high_mv,
                "delta_mhz": args.delta_mhz,
            },
        },
    )
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote nudged snapshot to {args.output}")
    return 0


def cmd_apply_or_verify(args: argparse.Namespace, backend: NvApiBackend, verify_only: bool) -> int:
    devices = backend.enum_gpus()
    tables = load_snapshot(Path(args.snapshot))
    if args.gpu:
        targets = select_gpus(devices, args.gpu)
    else:
        targets = sorted(tables.keys())
        missing = [b for b in targets if b not in devices]
        if missing:
            raise ValueError(
                "Snapshot contains GPUs not found on this host: "
                + ", ".join(f"{b:02x}" for b in missing)
            )

    min_khz = int(round(args.min_offset_mhz * 1000))
    max_khz = int(round(args.max_offset_mhz * 1000))
    plans: List[Tuple[int, Dict[int, int], Dict[int, int]]] = []

    for bus_id in targets:
        if bus_id not in tables:
            raise ValueError(f"GPU {bus_id:02x} not present in {args.snapshot}")
        state = backend.read_curve(bus_id, devices[bus_id])
        before = state.offsets_map()
        target = tables[bus_id]
        validate_offsets(
            state.points,
            target,
            min_offset_khz=min_khz,
            max_offset_khz=max_khz,
            check_monotonic=not args.no_monotonic,
        )
        if verify_only:
            if before != target:
                diffs = [
                    (idx, before[idx], target[idx])
                    for idx in sorted(target)
                    if before[idx] != target[idx]
                ]
                raise RuntimeError(
                    f"GPU {bus_id:02x}: active offsets differ at {len(diffs)} points "
                    f"(first: idx={diffs[0][0]}, live={diffs[0][1]}, expected={diffs[0][2]})"
                )
            print(
                f"GPU {bus_id:02x}: VERIFIED {len(target)} points "
                f"(active={sum(1 for v in target.values() if v != 0)}, "
                f"max={max(target.values()) / 1000.0:+.0f} MHz)"
            )
        else:
            if args.require_clean and before != target and any(before.values()):
                raise RuntimeError(
                    f"GPU {bus_id:02x}: refuses to overwrite non-zero active offsets "
                    f"(--require-clean is set; reset first or drop --require-clean)"
                )
            plans.append((bus_id, before, target))

    if verify_only:
        return 0

    def _writer(bus_id: int, offsets: Dict[int, int]) -> None:
        backend.write_offsets(bus_id, devices[bus_id], offsets, verify=True)

    changed = atomic_apply_curves(plans, _writer)
    for bus_id, _, target in plans:
        status = "APPLIED" if bus_id in changed else "UNCHANGED"
        print(
            f"GPU {bus_id:02x}: {status} {len(target)} points "
            f"(active={sum(1 for v in target.values() if v != 0)}, "
            f"max={max(target.values()) / 1000.0:+.0f} MHz)"
        )
    return 0


def cmd_reset(args: argparse.Namespace, backend: NvApiBackend) -> int:
    devices = backend.enum_gpus()
    targets = select_gpus(devices, args.gpu)
    plans: List[Tuple[int, Dict[int, int], Dict[int, int]]] = []
    for bus_id in targets:
        state = backend.read_curve(bus_id, devices[bus_id])
        before = state.offsets_map()
        zeros = {idx: 0 for idx in before}
        plans.append((bus_id, before, zeros))

    def _writer(bus_id: int, offsets: Dict[int, int]) -> None:
        backend.write_offsets(bus_id, devices[bus_id], offsets, verify=True)

    changed = atomic_apply_curves(plans, _writer)
    for bus_id, _, zeros in plans:
        status = "RESET" if bus_id in changed else "ALREADY_ZERO"
        print(f"GPU {bus_id:02x}: {status} ({len(zeros)} points verified at 0 MHz)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vfbench",
        description=(
            "Headless Linux NVIDIA per-point V/F curve tuner via libnvidia-api.so.1. "
            "Requires root privileges for write operations."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List detected GPUs, live core voltage, and active V/F offset summary")

    p_dump = sub.add_parser("dump", help="Dump editable per-point V/F curve table")
    p_dump.add_argument("--gpu", nargs="+", help="PCI bus IDs (e.g. 01 81) or 'all'")
    p_dump.add_argument("--min-mv", type=float, help="Filter points with base voltage >= mV")
    p_dump.add_argument("--max-mv", type=float, help="Filter points with base voltage <= mV")
    p_dump.add_argument("--csv", action="store_true", help="Emit CSV output")

    p_snap = sub.add_parser("snapshot", help="Save current per-point offsets to JSON")
    p_snap.add_argument("-o", "--output", required=True, help="Output JSON path")
    p_snap.add_argument("--gpu", nargs="+", help="PCI bus IDs (e.g. 01 81) or 'all'")

    p_plan = sub.add_parser(
        "plan",
        help="Generate parametric smooth V/F offsets (dry-run; does not modify hardware)",
    )
    p_plan.add_argument("--shift-mv", type=float, required=True, help="Voltage left-shift parameter (mV)")
    p_plan.add_argument("--taper-low-mv", type=float, default=760.0, help="Lower taper boundary (mV)")
    p_plan.add_argument("--taper-high-mv", type=float, default=1040.0, help="Upper taper boundary (mV)")
    p_plan.add_argument("--max-offset-mhz", type=float, default=180.0, help="Cap for base shift (MHz)")
    p_plan.add_argument(
        "--shoulder",
        nargs=5,
        type=float,
        metavar=("AMP_MHZ", "LEFT_MV", "FLAT_LO_MV", "FLAT_HI_MV", "RIGHT_MV"),
        help="Optional trapezoidal local shoulder overlay (e.g. 60 850 880 920 975)",
    )
    p_plan.add_argument(
        "--hard-max-offset-mhz",
        type=float,
        default=DEFAULT_MAX_OFFSET_KHZ / 1000.0,
        help="Absolute upper safety limit after shoulder overlay (MHz)",
    )
    p_plan.add_argument("--gpu", nargs="+", help="PCI bus IDs (e.g. 01 81) or 'all'")
    p_plan.add_argument("-o", "--output", help="Write planned offsets to JSON file")

    p_nudge = sub.add_parser(
        "nudge",
        help="Adjust offsets in a snapshot within a voltage window (e.g. -15 MHz Xid pullback)",
    )
    p_nudge.add_argument("-i", "--input", required=True, help="Input snapshot JSON")
    p_nudge.add_argument("-o", "--output", required=True, help="Output snapshot JSON")
    p_nudge.add_argument("--gpu", nargs="+", required=True, help="Target PCI bus ID(s) to nudge")
    p_nudge.add_argument("--low-mv", type=float, required=True, help="Lower base voltage bound (mV)")
    p_nudge.add_argument("--high-mv", type=float, required=True, help="Upper base voltage bound (mV)")
    p_nudge.add_argument("--delta-mhz", type=int, required=True, help="Offset delta in MHz (multiple of 15)")
    p_nudge.add_argument("--min-offset-mhz", type=float, default=0.0, help="Floor for nudged offsets (MHz)")
    p_nudge.add_argument(
        "--max-offset-mhz",
        type=float,
        default=DEFAULT_MAX_OFFSET_KHZ / 1000.0,
        help="Ceiling for nudged offsets (MHz)",
    )
    p_nudge.add_argument("--no-monotonic", action="store_true", help="Skip monotonicity enforcement")

    for name, help_text in (
        ("apply", "Atomically apply offsets from JSON with readback verification and rollback"),
        ("verify", "Verify live GPU curves exactly match a JSON snapshot"),
    ):
        p_av = sub.add_parser(name, help=help_text)
        p_av.add_argument("snapshot", help="Path to snapshot JSON file")
        p_av.add_argument("--gpu", nargs="+", help="Subset of PCI bus IDs to target")
        p_av.add_argument(
            "--min-offset-mhz",
            type=float,
            default=DEFAULT_MIN_OFFSET_KHZ / 1000.0,
            help="Lower safety bound (MHz)",
        )
        p_av.add_argument(
            "--max-offset-mhz",
            type=float,
            default=DEFAULT_MAX_OFFSET_KHZ / 1000.0,
            help="Upper safety bound (MHz)",
        )
        p_av.add_argument("--no-monotonic", action="store_true", help="Allow non-monotonic curves")
        if name == "apply":
            p_av.add_argument(
                "--require-clean",
                action="store_true",
                help="Abort if target GPU already has different non-zero offsets",
            )

    p_reset = sub.add_parser("reset", help="Reset all editable V/F point offsets to 0 MHz")
    p_reset.add_argument("--gpu", nargs="+", help="PCI bus IDs (e.g. 01 81) or 'all'")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        backend = NvApiBackend()
        if args.command == "list":
            return cmd_list(args, backend)
        if args.command == "dump":
            return cmd_dump(args, backend)
        if args.command == "snapshot":
            return cmd_snapshot(args, backend)
        if args.command == "plan":
            return cmd_plan(args, backend)
        if args.command == "nudge":
            return cmd_nudge(args, backend)
        if args.command == "apply":
            return cmd_apply_or_verify(args, backend, verify_only=False)
        if args.command == "verify":
            return cmd_apply_or_verify(args, backend, verify_only=True)
        if args.command == "reset":
            return cmd_reset(args, backend)
        parser.error(f"Unknown command: {args.command}")
    except (NvApiError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
