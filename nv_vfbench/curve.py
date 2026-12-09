"""Parametric V/F curve modeling, local pullback, validation, and atomic apply."""

from __future__ import annotations

import bisect
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .nvapi import GpuCurveState, VfPoint

CLOCK_STEP_KHZ = 15_000
DEFAULT_MIN_OFFSET_KHZ = -300_000
DEFAULT_MAX_OFFSET_KHZ = 315_000


@dataclass(frozen=True)
class ShiftSpec:
    """Tapered voltage-shift parameters for smooth curve lifting.

    For each point with base voltage ``uv``, computes an effective voltage
    left-shift ``shift_uv = max(0, min(shift_mv*1000, (uv - min_uv)/2, (max_uv - uv)/2))``,
    interpolates the base curve at ``uv + shift_uv``, and converts the delta
    into a 15 MHz-quantized frequency offset.
    """

    shift_mv: float
    taper_low_mv: float = 760.0
    taper_high_mv: float = 1040.0
    max_offset_mhz: float = 180.0


@dataclass(frozen=True)
class ShoulderSpec:
    """Local trapezoidal frequency boost/cut over a target voltage window."""

    amplitude_mhz: float
    left_mv: float
    flat_low_mv: float
    flat_high_mv: float
    right_mv: float


def round_to_step(khz: float, step_khz: int = CLOCK_STEP_KHZ) -> int:
    """Round frequency delta in kHz to the GPU's clock bin step (15 MHz)."""
    return int(round(khz / step_khz) * step_khz)


def validate_offsets(
    points: Sequence[VfPoint],
    offsets: Mapping[int, int],
    *,
    min_offset_khz: int = DEFAULT_MIN_OFFSET_KHZ,
    max_offset_khz: int = DEFAULT_MAX_OFFSET_KHZ,
    step_khz: int = CLOCK_STEP_KHZ,
    check_monotonic: bool = True,
) -> None:
    """Validate offset keys, bounds, step alignment, and resulting curve monotonicity."""
    expected_keys = {p.index for p in points}
    if set(offsets.keys()) != expected_keys:
        missing = sorted(expected_keys - set(offsets.keys()))[:5]
        extra = sorted(set(offsets.keys()) - expected_keys)[:5]
        raise ValueError(
            f"Offset point indices do not match GPU curve (missing={missing}, extra={extra})"
        )

    for idx, val in offsets.items():
        if type(val) is not int:
            raise ValueError(f"Point {idx}: offset must be an int (kHz), got {type(val).__name__}")
        if val < min_offset_khz or val > max_offset_khz:
            raise ValueError(
                f"Point {idx}: offset {val} kHz outside safety bounds "
                f"[{min_offset_khz}, {max_offset_khz}] kHz"
            )
        if val % step_khz != 0:
            raise ValueError(f"Point {idx}: offset {val} kHz is not a multiple of {step_khz} kHz")

    if check_monotonic:
        ordered = sorted(points, key=lambda p: (p.base_uv, p.index))
        clocks = [p.base_khz + offsets[p.index] for p in ordered]
        for prev, curr in zip(clocks, clocks[1:]):
            if curr < prev:
                raise ValueError(
                    f"Resulting V/F curve is non-monotonic: {prev / 1000:.0f} MHz -> "
                    f"{curr / 1000:.0f} MHz"
                )


def compute_voltage_shift_offsets(
    state: GpuCurveState,
    spec: ShiftSpec,
    step_khz: int = CLOCK_STEP_KHZ,
) -> Dict[int, int]:
    """Generate smooth per-point frequency offsets from a tapered voltage shift."""
    if not state.base_supported:
        raise ValueError(f"GPU {state.slot_hex}: driver did not expose base V/F curve")
    if spec.shift_mv < 0:
        raise ValueError("shift_mv must be >= 0")
    if spec.taper_low_mv >= spec.taper_high_mv:
        raise ValueError("taper_low_mv must be < taper_high_mv")

    base_pts = sorted((p.base_uv, p.base_khz) for p in state.points)
    volts = [v for v, _ in base_pts]
    taper_low_uv = spec.taper_low_mv * 1000.0
    taper_high_uv = spec.taper_high_mv * 1000.0
    max_offset_khz = int(round(spec.max_offset_mhz * 1000.0))

    desired: Dict[int, int] = {}
    for p in state.points:
        shift_uv = max(
            0.0,
            min(
                spec.shift_mv * 1000.0,
                (p.base_uv - taper_low_uv) / 2.0,
                (taper_high_uv - p.base_uv) / 2.0,
            ),
        )
        if shift_uv <= 0.0:
            desired[p.index] = 0
            continue

        target_uv = p.base_uv + shift_uv
        j = bisect.bisect_right(volts, target_uv)
        if j <= 0:
            interp_khz = float(base_pts[0][1])
        elif j >= len(base_pts):
            interp_khz = float(base_pts[-1][1])
        else:
            lo_uv, lo_khz = base_pts[j - 1]
            hi_uv, hi_khz = base_pts[j]
            if hi_uv == lo_uv:
                interp_khz = float(hi_khz)
            else:
                interp_khz = lo_khz + (hi_khz - lo_khz) * (target_uv - lo_uv) / (hi_uv - lo_uv)

        delta_khz = round_to_step(interp_khz - p.base_khz, step_khz)
        desired[p.index] = max(0, min(max_offset_khz, delta_khz))

    # Enforce monotonicity across increasing voltage points
    floor_khz = 0
    for p in sorted(state.points, key=lambda pt: (pt.base_uv, pt.index)):
        target_clk = max(floor_khz, p.base_khz + desired[p.index])
        desired[p.index] = round_to_step(target_clk - p.base_khz, step_khz)
        floor_khz = p.base_khz + desired[p.index]

    validate_offsets(
        state.points,
        desired,
        max_offset_khz=max(DEFAULT_MAX_OFFSET_KHZ, max_offset_khz),
        step_khz=step_khz,
    )
    return desired


def apply_shoulder(
    state: GpuCurveState,
    base_offsets: Mapping[int, int],
    shoulder: ShoulderSpec,
    *,
    min_offset_khz: int = DEFAULT_MIN_OFFSET_KHZ,
    max_offset_khz: int = DEFAULT_MAX_OFFSET_KHZ,
    step_khz: int = CLOCK_STEP_KHZ,
) -> Dict[int, int]:
    """Overlay a trapezoidal local frequency boost/cut while keeping the curve monotonic."""
    if not (shoulder.left_mv < shoulder.flat_low_mv <= shoulder.flat_high_mv < shoulder.right_mv):
        raise ValueError(
            "Shoulder bounds must satisfy left_mv < flat_low_mv <= flat_high_mv < right_mv"
        )

    result: Dict[int, int] = dict(base_offsets)
    floor_khz = 0
    for p in sorted(state.points, key=lambda pt: (pt.base_uv, pt.index)):
        mv = p.base_uv / 1000.0
        left_ramp = (mv - shoulder.left_mv) / (shoulder.flat_low_mv - shoulder.left_mv)
        right_ramp = (shoulder.right_mv - mv) / (shoulder.right_mv - shoulder.flat_high_mv)
        shape = max(0.0, min(1.0, left_ramp, right_ramp))
        extra_khz = round_to_step(shoulder.amplitude_mhz * 1000.0 * shape, step_khz)
        target_clk = max(floor_khz, p.base_khz + result[p.index] + extra_khz)
        new_off = target_clk - p.base_khz
        if new_off % step_khz != 0:
            new_off = round_to_step(new_off, step_khz)
            target_clk = p.base_khz + new_off
        floor_khz = target_clk
        result[p.index] = new_off

    validate_offsets(
        state.points,
        result,
        min_offset_khz=min_offset_khz,
        max_offset_khz=max_offset_khz,
        step_khz=step_khz,
    )
    return result


def nudge_voltage_band(
    state: GpuCurveState,
    base_offsets: Mapping[int, int],
    *,
    low_mv: float,
    high_mv: float,
    delta_mhz: int,
    min_offset_khz: int = 0,
    max_offset_khz: int = DEFAULT_MAX_OFFSET_KHZ,
    step_khz: int = CLOCK_STEP_KHZ,
    enforce_monotonic: bool = True,
) -> Tuple[Dict[int, int], List[int]]:
    """Adjust offsets within ``[low_mv, high_mv]`` by ``delta_mhz`` (useful for Xid pullback).

    Returns ``(new_offsets, modified_point_indices)``.
    """
    if low_mv > high_mv:
        raise ValueError("low_mv must be <= high_mv")
    delta_khz = int(delta_mhz * 1000)
    if delta_khz % step_khz != 0:
        raise ValueError(f"delta_mhz ({delta_mhz}) must be a multiple of {step_khz // 1000} MHz")

    low_uv = int(round(low_mv * 1000))
    high_uv = int(round(high_mv * 1000))
    result: Dict[int, int] = dict(base_offsets)
    modified: List[int] = []

    for p in sorted(state.points, key=lambda pt: (pt.base_uv, pt.index)):
        if low_uv <= p.base_uv <= high_uv:
            updated = max(min_offset_khz, min(max_offset_khz, result[p.index] + delta_khz))
            if updated != result[p.index]:
                result[p.index] = updated
                modified.append(p.index)

    if enforce_monotonic:
        ordered = sorted(state.points, key=lambda pt: (pt.base_uv, pt.index))
        if delta_khz < 0:
            # When pulling back clocks, walk top-down so lower voltages never exceed higher ones
            ceil_khz = 10**9
            for p in reversed(ordered):
                clk = p.base_khz + result[p.index]
                if clk > ceil_khz:
                    new_off = max(min_offset_khz, round_to_step(ceil_khz - p.base_khz, step_khz))
                    if new_off != result[p.index]:
                        result[p.index] = new_off
                        if p.index not in modified:
                            modified.append(p.index)
                ceil_khz = p.base_khz + result[p.index]
        else:
            floor_khz = 0
            for p in ordered:
                clk = p.base_khz + result[p.index]
                if clk < floor_khz:
                    new_off = min(max_offset_khz, round_to_step(floor_khz - p.base_khz, step_khz))
                    if new_off != result[p.index]:
                        result[p.index] = new_off
                        if p.index not in modified:
                            modified.append(p.index)
                floor_khz = p.base_khz + result[p.index]

    validate_offsets(
        state.points,
        result,
        min_offset_khz=min(min_offset_khz, DEFAULT_MIN_OFFSET_KHZ),
        max_offset_khz=max_offset_khz,
        step_khz=step_khz,
        check_monotonic=enforce_monotonic,
    )
    modified.sort()
    return result, modified


def atomic_apply_curves(
    plans: Sequence[Tuple[int, Dict[int, int], Dict[int, int]]],
    writer: Callable[[int, Dict[int, int]], None],
) -> List[int]:
    """Apply curves across multiple GPUs with automatic rollback if any GPU fails.

    Args:
        plans: Sequence of ``(bus_id, previous_offsets, desired_offsets)``.
        writer: Callable ``writer(bus_id, offsets)`` that writes and verifies offsets.

    Returns:
        List of ``bus_id`` values that were actually modified.
    """
    applied: List[Tuple[int, Dict[int, int]]] = []
    try:
        for bus_id, before, desired in plans:
            if before == desired:
                continue
            applied.append((bus_id, before))
            writer(bus_id, desired)
    except Exception:
        for bus_id, before in reversed(applied):
            try:
                writer(bus_id, before)
            except Exception as rollback_exc:
                print(
                    f"CRITICAL: rollback failed on GPU {bus_id:02x}: {rollback_exc}",
                    file=sys.stderr,
                )
        raise
    return [bus_id for bus_id, _ in applied]
