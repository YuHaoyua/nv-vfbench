"""Offline unit tests for nv_vfbench (no GPU or root required)."""

from __future__ import annotations

import ctypes as c
import json
import tempfile
import unittest
from pathlib import Path

from nv_vfbench.cli import load_snapshot, match_snapshot_entries, serialize_snapshot
from nv_vfbench.curve import (
    ShiftSpec,
    ShoulderSpec,
    apply_shoulder,
    atomic_apply_curves,
    compute_voltage_shift_offsets,
    nudge_voltage_band,
    validate_offsets,
)
from nv_vfbench.devices import GpuInfo, parse_pci_bus_id, resolve_gpu_selectors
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
        uv = 685_000 + i * 3_333
        base_khz = 1_500_000 + i * 15_000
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


def make_mock_gpus() -> list[GpuInfo]:
    return [
        GpuInfo(
            index=0,
            bus_id=0x01,
            pci_bus="00000000:01:00.0",
            uuid="GPU-11111111-2222-3333-4444-555555555555",
            name="Mock RTX 4080 SUPER",
            handle=1001,
        ),
        GpuInfo(
            index=1,
            bus_id=0x81,
            pci_bus="00000000:81:00.0",
            uuid="GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            name="Mock RTX 4080 SUPER",
            handle=1002,
        ),
    ]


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
        self.assertGreater(c.sizeof(VfPointsStatus), 255 * c.sizeof(StatusPoint))


class TestCurveAlgorithms(unittest.TestCase):
    def setUp(self) -> None:
        self.state = make_synthetic_curve(bus_id=0x01)

    def test_voltage_shift_tapers_to_zero_and_is_monotonic(self) -> None:
        offsets = compute_voltage_shift_offsets(self.state, ShiftSpec(shift_mv=25.0))
        self.assertEqual(len(offsets), len(self.state.points))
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


class TestSelectorsAndUuidSnapshots(unittest.TestCase):
    def setUp(self) -> None:
        self.gpus = make_mock_gpus()

    def test_selector_index_vs_pci_has_no_ambiguity(self) -> None:
        # "1" MUST resolve to GPU 1 (bus 0x81), NOT GPU 0 (bus 0x01)
        g1 = resolve_gpu_selectors(self.gpus, ["1"])
        self.assertEqual([g.index for g in g1], [1])
        self.assertEqual(g1[0].bus_id, 0x81)

        g0 = resolve_gpu_selectors(self.gpus, ["gpu0"])
        self.assertEqual([g.index for g in g0], [0])

        by_uuid = resolve_gpu_selectors(self.gpus, ["GPU-aaaaaaaa"])
        self.assertEqual([g.index for g in by_uuid], [1])

        by_pci = resolve_gpu_selectors(self.gpus, ["01:00.0", "0x81"])
        self.assertEqual([g.index for g in by_pci], [0, 1])

    def test_uuid_binding_survives_pci_slot_swap(self) -> None:
        offsets_0 = {0: 0, 50: 15_000}
        offsets_1 = {0: 0, 50: 45_000}
        payload = serialize_snapshot([(self.gpus[0], offsets_0), (self.gpus[1], offsets_1)])

        # Simulate physically swapping the two cards between PCIe slots 01 and 81
        swapped_gpus = [
            GpuInfo(
                index=0,
                bus_id=0x01,
                pci_bus="00000000:01:00.0",
                uuid=self.gpus[1].uuid,  # Former GPU 1 is now in slot 01!
                name=self.gpus[1].name,
                handle=2001,
            ),
            GpuInfo(
                index=1,
                bus_id=0x81,
                pci_bus="00000000:81:00.0",
                uuid=self.gpus[0].uuid,  # Former GPU 0 is now in slot 81!
                name=self.gpus[0].name,
                handle=2002,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v2.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            entries = load_snapshot(p)

        matched = match_snapshot_entries(entries, swapped_gpus, match_by="auto")
        # Slot 01 now holds former GPU 1 -> MUST receive offsets_1 (+45 MHz)
        self.assertEqual(matched[0x01].offsets_khz, offsets_1)
        # Slot 81 now holds former GPU 0 -> MUST receive offsets_0 (+15 MHz)
        self.assertEqual(matched[0x81].offsets_khz, offsets_0)

    def test_uuid_mismatch_refuses_to_apply_by_default(self) -> None:
        payload = serialize_snapshot([(self.gpus[0], {0: 0, 50: 15_000})])
        different_gpu = [
            GpuInfo(
                index=0,
                bus_id=0x01,
                pci_bus="00000000:01:00.0",
                uuid="GPU-99999999-9999-9999-9999-999999999999",
                name="Replacement Card",
                handle=3001,
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v2.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            entries = load_snapshot(p)

        with self.assertRaises(ValueError):
            match_snapshot_entries(entries, different_gpu, match_by="auto")

        # Explicit opt-in --match-by pci succeeds when user intentionally migrates profile
        override = match_snapshot_entries(entries, different_gpu, match_by="pci")
        self.assertEqual(override[0x01].offsets_khz, {0: 0, 50: 15_000})

    def test_legacy_v1_and_raw_snapshot_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_v1 = Path(tmp) / "v1.json"
            p_v1.write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "gpus": {
                            "01": {"bus_id": 1, "offsets_khz": {"0": 0, "50": 15000}},
                            "81": {"bus_id": 129, "offsets_khz": {"0": 0, "50": 30000}},
                        },
                    }
                ),
                encoding="utf-8",
            )
            matched_v1 = match_snapshot_entries(load_snapshot(p_v1), self.gpus)
            self.assertEqual(matched_v1[0x01].offsets_khz, {0: 0, 50: 15000})
            self.assertEqual(matched_v1[0x81].offsets_khz, {0: 0, 50: 30000})

            p_raw = Path(tmp) / "raw.json"
            p_raw.write_text(
                json.dumps({"1": {"0": 0, "50": 15000}, "129": {"0": 0, "50": 30000}}),
                encoding="utf-8",
            )
            matched_raw = match_snapshot_entries(load_snapshot(p_raw), self.gpus)
            self.assertEqual(matched_raw[0x01].offsets_khz, {0: 0, 50: 15000})
            self.assertEqual(matched_raw[0x81].offsets_khz, {0: 0, 50: 30000})

    def test_atomic_apply_rolls_back_on_second_gpu_failure(self) -> None:
        live = {1: {0: 0, 1: 0}, 0x81: {0: 0, 1: 0}}
        target_1 = {0: 0, 1: 15_000}
        target_81 = {0: 0, 1: 30_000}

        def flaky_writer(bus_id: int, offsets: dict) -> None:
            if bus_id == 0x81 and offsets == target_81:
                raise RuntimeError("simulated readback mismatch on GPU 1")
            live[bus_id] = dict(offsets)

        with self.assertRaises(RuntimeError):
            atomic_apply_curves(
                [(1, {0: 0, 1: 0}, target_1), (0x81, {0: 0, 1: 0}, target_81)],
                flaky_writer,
            )

        self.assertEqual(live[1], {0: 0, 1: 0})
        self.assertEqual(live[0x81], {0: 0, 1: 0})

    def test_parse_pci_bus_id(self) -> None:
        self.assertEqual(parse_pci_bus_id("01:00.0"), 1)
        self.assertEqual(parse_pci_bus_id("81:00.0"), 0x81)
        self.assertEqual(parse_pci_bus_id("0x81"), 0x81)
        self.assertEqual(parse_pci_bus_id("00000000:81:00.0"), 0x81)


if __name__ == "__main__":
    unittest.main()
