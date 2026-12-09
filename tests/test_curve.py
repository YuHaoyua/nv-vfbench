"""Offline unit tests for nv_vfbench (no GPU or root required)."""

from __future__ import annotations

import ctypes as c
import json
import tempfile
import unittest
from pathlib import Path

from nv_vfbench.cli import load_snapshot, parse_bus_selector, serialize_snapshot
from nv_vfbench.curve import (
    ShiftSpec,
    ShoulderSpec,
    apply_shoulder,
    atomic_apply_curves,
    compute_voltage_shift_offsets,
    nudge_voltage_band,
    validate_offsets,
)
from nv_vfbench.nvapi import (
    ControlPoint,
    GpuCurveState,
    InfoPoint,
    Rail,
    StatusPoint,
    VfPoint,
    VfPointsControl,
    VfPointsInfo,
    VfPointsStatus,
    VfTuple,
    VoltageStatus,
)


def make_synthetic_curve(bus_id: int = 1, count: int = 127) -> GpuCurveState:
    """Create a realistic 127-point synthetic V/F curve from 685 mV to 1105 mV."""
    points = []
    for i in range(count):
        # ~3.33 mV per step, monotonic clock rising in 15 MHz bins
        uv = 685_000 + i * 3_333
        base_khz = 1_500_000 + (i * 10 // 10) * 15_000
        points.append(
            VfPoint(
                index=i,
                point_type=0,
                voltage_based=True,
                current_uv=uv,
                current_khz=base_khz,
                base_uv=uv,
                base_khz=base_khz,
                offset_khz=0,
            )
        )
    return GpuCurveState(bus_id=bus_id, base_supported=True, points=points)


class TestStructABI(unittest.TestCase):
    """Verify ctypes struct sizes match the verified NVAPI Linux ABI layout."""

    def test_struct_sizes_match_verified_abi(self) -> None:
        self.assertEqual(c.sizeof(Rail), 40)
        self.assertEqual(c.sizeof(VoltageStatus), 76)
        self.assertEqual(c.sizeof(InfoPoint), 24)
        self.assertEqual(c.sizeof(VfPointsInfo), 4 + 32 + 32 + 255 * 24)
        self.assertEqual(c.sizeof(VfTuple), 40)
        self.assertEqual(c.sizeof(StatusPoint), 4 + 4 + 4 + 40 + 40 + 256)
        self.assertEqual(c.sizeof(ControlPoint), 4 + 16 + 4 + 12)
        self.assertEqual(c.sizeof(VfPointsControl), 4 + 32 + 32 + 255 * 36)
        # Ensure Status struct packs cleanly with 4-byte alignment after u8[65]
        self.assertGreater(c.sizeof(VfPointsStatus), 255 * c.sizeof(StatusPoint))


class TestCurveAlgorithms(unittest.TestCase):
    def setUp(self) -> None:
        self.state = make_synthetic_curve(bus_id=0x01)

    def test_voltage_shift_tapers_to_zero_and_is_monotonic(self) -> None:
        offsets = compute_voltage_shift_offsets(self.state, ShiftSpec(shift_mv=25.0))
        self.assertEqual(len(offsets), len(self.state.points))
        # Points below 760 mV and above 1040 mV must remain 0
        for p in self.state.points:
            if p.base_uv <= 760_000 or p.base_uv >= 1_040_000:
                self.assertEqual(offsets[p.index], 0)
        self.assertGreater(max(offsets.values()), 0)
        validate_offsets(self.state.points, offsets)

    def test_shoulder_overlay_respects_monotonicity_and_step(self) -> None:
        base = compute_voltage_shift_offsets(self.state, ShiftSpec(shift_mv=25.0))
        shoulder = ShoulderSpec(
            amplitude_mhz=60.0,
            left_mv=850.0,
            flat_low_mv=880.0,
            flat_high_mv=920.0,
            right_mv=975.0,
        )
        lifted = apply_shoulder(self.state, base, shoulder)
        validate_offsets(self.state.points, lifted)
        self.assertGreater(max(lifted.values()), max(base.values()))
        # Points inside flat region should be lifted by roughly +60 MHz
        mid_points = [p for p in self.state.points if 880_000 <= p.base_uv <= 920_000]
        self.assertTrue(all(lifted[p.index] >= base[p.index] + 60_000 for p in mid_points))

    def test_nudge_pullback_lowers_only_target_band_and_stays_monotonic(self) -> None:
        base = compute_voltage_shift_offsets(self.state, ShiftSpec(shift_mv=40.0))
        nudged, modified = nudge_voltage_band(
            self.state,
            base,
            low_mv=860.0,
            high_mv=1025.0,
            delta_mhz=-15,
            min_offset_khz=0,
        )
        self.assertGreater(len(modified), 0)
        validate_offsets(self.state.points, nudged)
        for idx in modified:
            self.assertLessEqual(nudged[idx], base[idx])

    def test_validate_rejects_non_multiple_of_15mhz(self) -> None:
        offsets = self.state.offsets_map()
        offsets[50] = 10_000
        with self.assertRaises(ValueError):
            validate_offsets(self.state.points, offsets)

    def test_validate_rejects_non_monotonic(self) -> None:
        offsets = self.state.offsets_map()
        offsets[50] = 180_000
        offsets[51] = 0
        with self.assertRaises(ValueError):
            validate_offsets(self.state.points, offsets)


class TestAtomicApplyAndSnapshots(unittest.TestCase):
    def test_atomic_apply_rolls_back_on_second_gpu_failure(self) -> None:
        live = {1: {0: 0, 1: 0}, 0x81: {0: 0, 1: 0}}
        target_1 = {0: 0, 1: 15_000}
        target_81 = {0: 0, 1: 30_000}

        def flaky_writer(bus_id: int, offsets: dict) -> None:
            if bus_id == 0x81 and offsets == target_81:
                raise RuntimeError("simulated readback mismatch on GPU 81")
            live[bus_id] = dict(offsets)

        with self.assertRaises(RuntimeError):
            atomic_apply_curves(
                [(1, {0: 0, 1: 0}, target_1), (0x81, {0: 0, 1: 0}, target_81)],
                flaky_writer,
            )

        # GPU 1 must have been rolled back to its original offsets
        self.assertEqual(live[1], {0: 0, 1: 0})
        self.assertEqual(live[0x81], {0: 0, 1: 0})

    def test_snapshot_round_trip_and_legacy_format(self) -> None:
        curves = {1: {0: 0, 50: 15_000}, 0x81: {0: 0, 50: 30_000}}
        payload = serialize_snapshot(curves, metadata={"note": "test"})
        with tempfile.TemporaryDirectory() as tmp:
            p_v1 = Path(tmp) / "v1.json"
            p_v1.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_snapshot(p_v1), curves)

            p_legacy = Path(tmp) / "legacy.json"
            legacy = {"1": {"0": 0, "50": 15000}, "129": {"0": 0, "50": 30000}}
            p_legacy.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(load_snapshot(p_legacy), curves)

    def test_parse_bus_selector(self) -> None:
        self.assertEqual(parse_bus_selector("01"), 1)
        self.assertEqual(parse_bus_selector("81"), 0x81)
        self.assertEqual(parse_bus_selector("0x81"), 0x81)
        self.assertEqual(parse_bus_selector("00000000:81:00.0"), 0x81)
        self.assertEqual(parse_bus_selector("0000:01:00.0"), 1)


if __name__ == "__main__":
    unittest.main()
