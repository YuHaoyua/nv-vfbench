"""Command-line interface for headless Linux NVIDIA per-point V/F curve tuning."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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
from .devices import GpuInfo, discover_gpus, parse_pci_bus_id, resolve_gpu_selectors
from .nvapi import NvApiBackend, NvApiError


@dataclass(frozen=True)
class SnapshotEntry:
    """Single GPU's curve offsets and hardware identity stored in a snapshot."""

    key: str
    offsets_khz: Dict[int, int]
    uuid: Optional[str] = None
    bus_id: Optional[int] = None
    gpu_index: Optional[int] = None
    pci_bus: Optional[str] = None
    name: Optional[str] = None


def serialize_snapshot(
    entries: Sequence[Tuple[GpuInfo, Mapping[int, int]]],
    metadata: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """Build a UUID-bound v2 JSON snapshot payload."""
    gpus_dict: Dict[str, object] = {}
    for gpu, offsets in sorted(entries, key=lambda item: (item[0].index, item[0].bus_id)):
        entry_key = gpu.uuid if gpu.uuid else f"pci-{gpu.bus_id:02x}"
        entry_obj: Dict[str, object] = {
            "gpu_index": int(gpu.index),
            "uuid": gpu.uuid,
            "pci_bus": gpu.pci_bus,
            "bus_id": int(gpu.bus_id),
            "name": gpu.name,
            "offsets_khz": {str(idx): int(off) for idx, off in sorted(offsets.items())},
        }
        gpus_dict[entry_key] = entry_obj

    payload: Dict[str, object] = {
        "format_version": 2,
        "gpus": gpus_dict,
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    return payload


def load_snapshot(path: Path) -> List[SnapshotEntry]:
    """Load a snapshot JSON file (v2 UUID-bound, v1 bus_id-bound, or legacy raw dict)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected JSON object at top level")

    entries: List[SnapshotEntry] = []
    if "gpus" in raw and isinstance(raw["gpus"], dict):
        for entry_key, entry in raw["gpus"].items():
            if not isinstance(entry, dict) or "offsets_khz" not in entry:
                raise ValueError(f"{path}: malformed GPU entry for {entry_key!r}")
            uuid_val = entry.get("uuid")
            if uuid_val is None and str(entry_key).lower().startswith("gpu-"):
                uuid_val = str(entry_key)
            bus_id_val: Optional[int] = None
            if entry.get("bus_id") is not None:
                bus_id_val = int(entry["bus_id"])
            elif entry.get("pci_bus"):
                bus_id_val = parse_pci_bus_id(str(entry["pci_bus"]))
            elif not str(entry_key).lower().startswith("gpu-"):
                try:
                    bus_id_val = parse_pci_bus_id(str(entry_key))
                except ValueError:
                    bus_id_val = None

            gpu_index_val = int(entry["gpu_index"]) if entry.get("gpu_index") is not None else None
            entries.append(
                SnapshotEntry(
                    key=str(entry_key),
                    offsets_khz={int(k): int(v) for k, v in entry["offsets_khz"].items()},
                    uuid=str(uuid_val) if uuid_val else None,
                    bus_id=bus_id_val,
                    gpu_index=gpu_index_val,
                    pci_bus=str(entry["pci_bus"]) if entry.get("pci_bus") else None,
                    name=str(entry["name"]) if entry.get("name") else None,
                )
            )
        return entries

    # Legacy plain mapping: {"1": {"0": 0, ...}, "129": {...}}
    for key, table in raw.items():
        if not isinstance(table, dict):
            raise ValueError(f"{path}: expected dict for GPU {key!r}")
        bus_id = int(key, 10) if key.isdigit() else parse_pci_bus_id(key)
        entries.append(
            SnapshotEntry(
                key=str(key),
                offsets_khz={int(k): int(v) for k, v in table.items()},
                bus_id=bus_id,
            )
        )
    return entries


def match_snapshot_entries(
    entries: Sequence[SnapshotEntry],
    live_gpus: Sequence[GpuInfo],
    *,
    match_by: str = "auto",
) -> Dict[int, SnapshotEntry]:
    """Match snapshot entries to live GPUs, returning ``{live_gpu.bus_id: entry}``.

    Matching modes:
      - ``auto`` (default): entries containing ``uuid`` MUST match a live GPU by exact UUID;
        legacy entries without ``uuid`` fall back to ``bus_id`` (or ``gpu_index``).
      - ``uuid``: require exact ``uuid`` match for every entry.
      - ``pci``: match by PCI ``bus_id``.
      - ``index``: match by ``nvidia-smi`` ``gpu_index``.
    """
    if match_by not in ("auto", "uuid", "pci", "index"):
        raise ValueError(f"Unsupported match_by mode: {match_by!r}")

    by_uuid = {g.uuid.lower(): g for g in live_gpus if g.uuid}
    by_bus = {g.bus_id: g for g in live_gpus}
    by_index = {g.index: g for g in live_gpus}

    matched: Dict[int, SnapshotEntry] = {}
    for entry in entries:
        gpu: Optional[GpuInfo] = None
        mode = match_by
        if mode == "auto":
            if entry.uuid:
                mode = "uuid"
            elif entry.bus_id is not None:
                mode = "pci"
            elif entry.gpu_index is not None:
                mode = "index"
            else:
                raise ValueError(f"Snapshot entry {entry.key!r} has no uuid, bus_id, or gpu_index")

        if mode == "uuid":
            if not entry.uuid:
                raise ValueError(
                    f"Snapshot entry {entry.key!r} has no UUID (--match-by uuid requires UUIDs)"
                )
            gpu = by_uuid.get(entry.uuid.lower())
            if gpu is None:
                live_uuids = ", ".join(g.uuid or "n/a" for g in live_gpus) or "(none)"
                raise ValueError(
                    f"Snapshot GPU UUID {entry.uuid} not found on this host "
                    f"(live UUIDs: {live_uuids}). Refusing to apply to a different physical card; "
                    f"pass --match-by pci or --match-by index only if you intentionally want to override."
                )
        elif mode == "pci":
            if entry.bus_id is None:
                raise ValueError(f"Snapshot entry {entry.key!r} has no PCI bus_id")
            gpu = by_bus.get(entry.bus_id)
            if gpu is None:
                raise ValueError(f"Snapshot PCI bus 0x{entry.bus_id:02x} not found on this host")
        elif mode == "index":
            if entry.gpu_index is None:
                raise ValueError(f"Snapshot entry {entry.key!r} has no gpu_index")
            gpu = by_index.get(entry.gpu_index)
            if gpu is None:
                raise ValueError(f"Snapshot GPU index {entry.gpu_index} not found on this host")

        assert gpu is not None
        if gpu.bus_id in matched:
            raise ValueError(f"Multiple snapshot entries matched {gpu.label}")
        matched[gpu.bus_id] = entry

    return matched


def cmd_list(args: argparse.Namespace, backend: NvApiBackend) -> int:
    gpus = discover_gpus(backend)
    print(
        f"{'GPU':>3}  {'PCI_BUS':<7}  {'VOLTAGE':>9}  {'PTS':>3}  {'ACT':>3}  "
        f"{'MIN/MAX MHz':>13}  {'UUID':<40}  NAME"
    )
    for gpu in gpus:
        try:
            uv = backend.get_core_voltage_uv(gpu.handle)
            v_str = f"{uv / 1000.0:.1f} mV"
        except NvApiError:
            v_str = "n/a"
        state = backend.read_curve(gpu.bus_id, gpu.handle)
        offs = [p.offset_khz for p in state.points]
        active = sum(1 for v in offs if v != 0)
        lo = min(offs) / 1000.0 if offs else 0.0
        hi = max(offs) / 1000.0 if offs else 0.0
        uuid_str = gpu.uuid or "n/a"
        print(
            f"{gpu.index:>3}  {gpu.short_pci:<7}  {v_str:>9}  {len(offs):>3}  {active:>3}  "
            f"{lo:>+6.0f}/{hi:>+6.0f}  {uuid_str:<40}  {gpu.name}"
        )
    return 0


def cmd_dump(args: argparse.Namespace, backend: NvApiBackend) -> int:
    gpus = discover_gpus(backend)
    targets = resolve_gpu_selectors(gpus, args.gpu)
    writer = csv.writer(sys.stdout) if args.csv else None
    if writer:
        writer.writerow(
            ["gpu", "pci_bus", "uuid", "index", "base_mv", "base_mhz", "current_mv", "current_mhz", "offset_mhz"]
        )
    for gpu in targets:
        state = backend.read_curve(gpu.bus_id, gpu.handle)
        if not writer:
            print(
                f"# {gpu.label} (editable points={len(state.points)}, "
                f"base_supported={state.base_supported})"
            )
            print(f"{'IDX':>4} {'BASE_mV':>8} {'BASE_MHz':>9} {'CURR_mV':>8} {'CURR_MHz':>9} {'OFF_MHz':>8}")
        for p in sorted(state.points, key=lambda x: (x.base_uv, x.index)):
            base_mv = p.base_uv / 1000.0
            if args.min_mv is not None and base_mv < args.min_mv:
                continue
            if args.max_mv is not None and base_mv > args.max_mv:
                continue
            if writer:
                writer.writerow([
                    gpu.index,
                    gpu.short_pci,
                    gpu.uuid or "",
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
    gpus = discover_gpus(backend)
    targets = resolve_gpu_selectors(gpus, args.gpu)
    entries = [(gpu, backend.read_curve(gpu.bus_id, gpu.handle).offsets_map()) for gpu in targets]
    payload = serialize_snapshot(entries, metadata={"source": "live-snapshot"})
    out_path = Path(args.output)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for gpu, offs in entries:
        active = sum(1 for v in offs.values() if v != 0)
        print(f"Saved {gpu.label}: {len(offs)} points ({active} non-zero) -> {out_path}")
    return 0


def cmd_plan(args: argparse.Namespace, backend: NvApiBackend) -> int:
    gpus = discover_gpus(backend)
    targets = resolve_gpu_selectors(gpus, args.gpu)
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

    planned: List[Tuple[GpuInfo, Dict[int, int]]] = []
    for gpu in targets:
        state = backend.read_curve(gpu.bus_id, gpu.handle)
        offsets = compute_voltage_shift_offsets(state, shift_spec)
        if shoulder_spec is not None:
            offsets = apply_shoulder(
                state,
                offsets,
                shoulder_spec,
                max_offset_khz=int(round(args.hard_max_offset_mhz * 1000)),
            )
        planned.append((gpu, offsets))
        active = sum(1 for v in offsets.values() if v != 0)
        max_mhz = max(offsets.values()) / 1000.0 if offsets else 0.0
        min_mhz = min(offsets.values()) / 1000.0 if offsets else 0.0
        print(
            f"Planned {gpu.label}: {active}/{len(offsets)} active points, "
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
    gpus = discover_gpus(backend)
    in_entries = load_snapshot(Path(args.input))
    matched = match_snapshot_entries(in_entries, gpus, match_by=args.match_by)
    targets = resolve_gpu_selectors(gpus, args.gpu)
    gpu_by_bus = {g.bus_id: g for g in gpus}

    updated_by_bus: Dict[int, Dict[int, int]] = {
        bus_id: dict(entry.offsets_khz) for bus_id, entry in matched.items()
    }

    for gpu in targets:
        if gpu.bus_id not in updated_by_bus:
            raise ValueError(f"{gpu.label} not present in {args.input}")
        state = backend.read_curve(gpu.bus_id, gpu.handle)
        new_offsets, modified = nudge_voltage_band(
            state,
            updated_by_bus[gpu.bus_id],
            low_mv=args.low_mv,
            high_mv=args.high_mv,
            delta_mhz=args.delta_mhz,
            min_offset_khz=int(round(args.min_offset_mhz * 1000)),
            max_offset_khz=int(round(args.max_offset_mhz * 1000)),
            enforce_monotonic=not args.no_monotonic,
        )
        updated_by_bus[gpu.bus_id] = new_offsets
        print(
            f"{gpu.label}: nudged {len(modified)} points in "
            f"[{args.low_mv:.1f}, {args.high_mv:.1f}] mV by {args.delta_mhz:+d} MHz"
        )

    out_entries = [(gpu_by_bus[bus_id], offs) for bus_id, offs in updated_by_bus.items()]
    payload = serialize_snapshot(
        out_entries,
        metadata={
            "source": str(args.input),
            "nudge": {
                "gpus": [g.uuid or g.short_pci for g in targets],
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
    gpus = discover_gpus(backend)
    gpu_by_bus = {g.bus_id: g for g in gpus}
    entries = load_snapshot(Path(args.snapshot))
    matched = match_snapshot_entries(entries, gpus, match_by=args.match_by)

    if args.gpu:
        targets = resolve_gpu_selectors(gpus, args.gpu)
        for gpu in targets:
            if gpu.bus_id not in matched:
                raise ValueError(f"{gpu.label} not present in {args.snapshot}")
    else:
        targets = sorted((gpu_by_bus[bus_id] for bus_id in matched), key=lambda g: (g.index, g.bus_id))

    min_khz = int(round(args.min_offset_mhz * 1000))
    max_khz = int(round(args.max_offset_mhz * 1000))
    plans: List[Tuple[int, Dict[int, int], Dict[int, int]]] = []

    for gpu in targets:
        state = backend.read_curve(gpu.bus_id, gpu.handle)
        before = state.offsets_map()
        target = matched[gpu.bus_id].offsets_khz
        validate_offsets(
            state.points,
            target,
            min_offset_khz=min_khz,
            max_offset_khz=max_khz,
            check_monotonic=bool(getattr(args, "check_monotonic", False)),
        )
        if verify_only:
            if before != target:
                diffs = [
                    (idx, before[idx], target[idx])
                    for idx in sorted(target)
                    if before[idx] != target[idx]
                ]
                raise RuntimeError(
                    f"{gpu.label}: active offsets differ at {len(diffs)} points "
                    f"(first: idx={diffs[0][0]}, live={diffs[0][1]}, expected={diffs[0][2]})"
                )
            print(
                f"{gpu.label}: VERIFIED {len(target)} points "
                f"(active={sum(1 for v in target.values() if v != 0)}, "
                f"max={max(target.values()) / 1000.0:+.0f} MHz)"
            )
        else:
            if args.require_clean and before != target and any(before.values()):
                raise RuntimeError(
                    f"{gpu.label}: refuses to overwrite non-zero active offsets "
                    f"(--require-clean is set; reset first or drop --require-clean)"
                )
            plans.append((gpu.bus_id, before, target))

    if verify_only:
        return 0

    def _writer(bus_id: int, offsets: Dict[int, int]) -> None:
        backend.write_offsets(bus_id, gpu_by_bus[bus_id].handle, offsets, verify=True)

    changed = atomic_apply_curves(plans, _writer)
    for bus_id, _, target in plans:
        gpu = gpu_by_bus[bus_id]
        status = "APPLIED" if bus_id in changed else "UNCHANGED"
        print(
            f"{gpu.label}: {status} {len(target)} points "
            f"(active={sum(1 for v in target.values() if v != 0)}, "
            f"max={max(target.values()) / 1000.0:+.0f} MHz)"
        )
    return 0


def cmd_reset(args: argparse.Namespace, backend: NvApiBackend) -> int:
    gpus = discover_gpus(backend)
    targets = resolve_gpu_selectors(gpus, args.gpu)
    gpu_by_bus = {g.bus_id: g for g in targets}
    plans: List[Tuple[int, Dict[int, int], Dict[int, int]]] = []
    for gpu in targets:
        state = backend.read_curve(gpu.bus_id, gpu.handle)
        before = state.offsets_map()
        zeros = {idx: 0 for idx in before}
        plans.append((gpu.bus_id, before, zeros))

    def _writer(bus_id: int, offsets: Dict[int, int]) -> None:
        backend.write_offsets(bus_id, gpu_by_bus[bus_id].handle, offsets, verify=True)

    changed = atomic_apply_curves(plans, _writer)
    for bus_id, _, zeros in plans:
        gpu = gpu_by_bus[bus_id]
        status = "RESET" if bus_id in changed else "ALREADY_ZERO"
        print(f"{gpu.label}: {status} ({len(zeros)} points verified at 0 MHz)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    gpu_help = (
        "Target GPU(s) by nvidia-smi index (0, 1, gpu0), GPU UUID/prefix (GPU-...), "
        "explicit PCI bus (81:00.0, 0x81), or 'all'"
    )
    match_help = (
        "How snapshot entries match live GPUs: 'auto' (strict UUID when present, else PCI), "
        "'uuid', 'pci', or 'index' (default: auto)"
    )

    parser = argparse.ArgumentParser(
        prog="vfbench",
        description=(
            "Headless Linux NVIDIA per-point V/F curve tuner via libnvidia-api.so.1. "
            "Requires root privileges for write operations."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "list",
        help="List detected GPUs (index, PCI bus, UUID), live voltage, and active V/F offset summary",
    )

    p_dump = sub.add_parser("dump", help="Dump editable per-point V/F curve table")
    p_dump.add_argument("--gpu", nargs="+", help=gpu_help)
    p_dump.add_argument("--min-mv", type=float, help="Filter points with base voltage >= mV")
    p_dump.add_argument("--max-mv", type=float, help="Filter points with base voltage <= mV")
    p_dump.add_argument("--csv", action="store_true", help="Emit CSV output")

    p_snap = sub.add_parser("snapshot", help="Save current per-point offsets (UUID-bound JSON)")
    p_snap.add_argument("-o", "--output", required=True, help="Output JSON path")
    p_snap.add_argument("--gpu", nargs="+", help=gpu_help)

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
    p_plan.add_argument("--gpu", nargs="+", help=gpu_help)
    p_plan.add_argument("-o", "--output", help="Write planned offsets to UUID-bound JSON file")

    p_nudge = sub.add_parser(
        "nudge",
        help="Adjust offsets in a snapshot within a voltage window (e.g. -15 MHz Xid pullback)",
    )
    p_nudge.add_argument("-i", "--input", required=True, help="Input snapshot JSON")
    p_nudge.add_argument("-o", "--output", required=True, help="Output snapshot JSON")
    p_nudge.add_argument("--gpu", nargs="+", required=True, help=gpu_help)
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
    p_nudge.add_argument(
        "--match-by",
        choices=("auto", "uuid", "pci", "index"),
        default="auto",
        help=match_help,
    )
    p_nudge.add_argument("--no-monotonic", action="store_true", help="Skip monotonicity enforcement")

    for name, help_text in (
        ("apply", "Atomically apply offsets from JSON with UUID binding, readback verify, and rollback"),
        ("verify", "Verify live GPU curves exactly match a JSON snapshot"),
    ):
        p_av = sub.add_parser(name, help=help_text)
        p_av.add_argument("snapshot", help="Path to snapshot JSON file")
        p_av.add_argument("--gpu", nargs="+", help=gpu_help)
        p_av.add_argument(
            "--match-by",
            choices=("auto", "uuid", "pci", "index"),
            default="auto",
            help=match_help,
        )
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
        if name == "apply":
            p_av.add_argument(
                "--check-monotonic",
                action="store_true",
                help=(
                    "Require base_khz + offset_khz to be strictly monotonic at current "
                    "temperature (off by default because NVIDIA Boost thermal bins can shift base_khz)"
                ),
            )
            p_av.add_argument(
                "--require-clean",
                action="store_true",
                help="Abort if target GPU already has different non-zero offsets",
            )

    p_reset = sub.add_parser("reset", help="Reset all editable V/F point offsets to 0 MHz")
    p_reset.add_argument("--gpu", nargs="+", help=gpu_help)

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
