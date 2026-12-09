"""Low-level ctypes interface to Linux libnvidia-api.so.1 for per-point V/F curves.

WARNING:
    This module calls undocumented NVIDIA NVAPI entry points resolved via
    ``nvapi_QueryInterface``. Struct layouts and function IDs can change across
    NVIDIA driver branches. Always verify readback and avoid mixing with NVML
    global V/F offset calls (e.g. ``nvmlDeviceSetGpcClkVfOffset``).
"""

from __future__ import annotations

import ctypes as c
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

U32 = c.c_uint32
I32 = c.c_int32
U8 = c.c_uint8
HANDLE = c.c_void_p
Mask = U32 * 8

# Verified NVAPI interface IDs on Linux R580+ drivers
NVAPI_INITIALIZE = 0x0150E828
NVAPI_ENUM_PHYSICAL_GPUS = 0xE5AC921F
NVAPI_GPU_GET_BUS_ID = 0x1BE0B8E5
NVAPI_GET_ERROR_MESSAGE = 0x6C2D048C
NVAPI_GPU_GET_CORE_VOLTAGE = 0x465F9BCF
NVAPI_CLK_VF_POINTS_GET_INFO = 0x507B4B59
NVAPI_CLK_VF_POINTS_GET_STATUS = 0x21537AD4
NVAPI_CLK_VF_POINTS_GET_CONTROL = 0x23F1B133
NVAPI_CLK_VF_POINTS_SET_CONTROL = 0x0733E009


class Rail(c.Structure):
    _fields_ = [("id", U32), ("uv", U32), ("reserved", U8 * 32)]


class VoltageStatus(c.Structure):
    _fields_ = [("version", U32), ("reserved", U8 * 32), ("rails", Rail * 1)]


class InfoPoint(c.Structure):
    _fields_ = [("type", U32), ("vbased", U8), ("reserved", U8 * 16)]


class VfPointsInfo(c.Structure):
    _fields_ = [
        ("version", U32),
        ("mask", Mask),
        ("reserved", U8 * 32),
        ("points", InfoPoint * 255),
    ]


class VfTuple(c.Structure):
    _fields_ = [("khz", U32), ("uv", U32), ("reserved", U8 * 32)]


class StatusPoint(c.Structure):
    _fields_ = [
        ("type", U32),
        ("khz", U32),
        ("uv", U32),
        ("base", VfTuple),
        ("offset", VfTuple),
        ("reserved", U8 * 256),
    ]


class VfPointsStatus(c.Structure):
    _fields_ = [
        ("version", U32),
        ("mask", Mask),
        ("base_supported", U8),
        ("reserved", U8 * 64),
        ("points", StatusPoint * 255),
    ]


class ControlPoint(c.Structure):
    _fields_ = [
        ("type", U32),
        ("reserved", U8 * 16),
        ("offset_khz", I32),
        ("reserved2", U8 * 12),
    ]


class VfPointsControl(c.Structure):
    _fields_ = [
        ("version", U32),
        ("mask", Mask),
        ("reserved", U8 * 32),
        ("points", ControlPoint * 255),
    ]


@dataclass(frozen=True)
class VfPoint:
    """Immutable view of a single voltage-based V/F curve point."""

    index: int
    point_type: int
    voltage_based: bool
    current_uv: int
    current_khz: int
    base_uv: int
    base_khz: int
    offset_khz: int


@dataclass(frozen=True)
class GpuCurveState:
    """Complete readback of a GPU's editable V/F curve."""

    bus_id: int
    base_supported: bool
    points: List[VfPoint]

    @property
    def slot_hex(self) -> str:
        return f"{self.bus_id:02x}"

    def offsets_map(self) -> Dict[int, int]:
        return {p.index: p.offset_khz for p in self.points}


class NvApiError(RuntimeError):
    """Raised when an NVAPI call returns a non-zero status code."""


class NvApiBackend:
    """Thin wrapper around ``libnvidia-api.so.1``."""

    def __init__(self, library_name: str = "libnvidia-api.so.1") -> None:
        try:
            self._lib = c.CDLL(library_name)
        except OSError as exc:
            raise NvApiError(
                f"Unable to load {library_name}. Ensure the NVIDIA proprietary "
                f"driver is installed and accessible: {exc}"
            ) from exc
        self._query_iface = self._lib.nvapi_QueryInterface
        self._query_iface.argtypes = [U32]
        self._query_iface.restype = HANDLE
        self._initialized = False

    def _fn(self, code: int, *argtypes):
        ptr = self._query_iface(code)
        if not ptr:
            raise NvApiError(f"NVAPI 0x{code:08x}: function not available")
        return c.CFUNCTYPE(c.c_int, *argtypes)(ptr)

    def _check(self, code: int, status: int) -> None:
        if status == 0:
            return
        msg = ""
        try:
            buf = c.create_string_buffer(128)
            self._fn(NVAPI_GET_ERROR_MESSAGE, c.c_int, c.c_void_p)(status, buf)
            msg = buf.value.decode("utf-8", errors="replace")
        except Exception:
            pass
        raise NvApiError(f"NVAPI 0x{code:08x} failed with status {status}: {msg}".strip())

    def _call(self, code: int, argtypes: Tuple, *values) -> None:
        status = self._fn(code, *argtypes)(*values)
        self._check(code, status)

    def _query_struct(self, code: int, handle: int, struct_obj: c.Structure, version: int):
        struct_obj.version = c.sizeof(struct_obj) | (version << 16)
        self._call(code, (HANDLE, HANDLE), handle, c.byref(struct_obj))
        return struct_obj

    def initialize(self) -> None:
        if not self._initialized:
            self._call(NVAPI_INITIALIZE, ())
            self._initialized = True

    def enum_gpus(self) -> Dict[int, int]:
        """Return mapping of ``bus_id (int) -> opaque GPU handle``."""
        self.initialize()
        handles_arr = (HANDLE * 64)()
        count = U32()
        self._call(
            NVAPI_ENUM_PHYSICAL_GPUS,
            (HANDLE, HANDLE),
            handles_arr,
            c.byref(count),
        )
        result: Dict[int, int] = {}
        for handle in handles_arr[: count.value]:
            bus_id = U32()
            self._call(NVAPI_GPU_GET_BUS_ID, (HANDLE, HANDLE), handle, c.byref(bus_id))
            result[int(bus_id.value)] = int(handle)
        return dict(sorted(result.items()))

    def get_core_voltage_uv(self, handle: int) -> int:
        """Query live core voltage rail in microvolts."""
        self.initialize()
        v = self._query_struct(NVAPI_GPU_GET_CORE_VOLTAGE, handle, VoltageStatus(), 1)
        return int(v.rails[0].uv)

    def _read_raw_curve(self, handle: int) -> Tuple[VfPointsInfo, VfPointsStatus, VfPointsControl]:
        self.initialize()
        info = self._query_struct(NVAPI_CLK_VF_POINTS_GET_INFO, handle, VfPointsInfo(), 1)
        status = VfPointsStatus()
        status.mask = info.mask
        status = self._query_struct(NVAPI_CLK_VF_POINTS_GET_STATUS, handle, status, 3)
        ctrl = VfPointsControl()
        ctrl.mask = info.mask
        ctrl = self._query_struct(NVAPI_CLK_VF_POINTS_GET_CONTROL, handle, ctrl, 1)
        return info, status, ctrl

    def read_curve(
        self,
        bus_id: int,
        handle: int,
        editable_only: bool = True,
    ) -> GpuCurveState:
        """Read V/F points from a GPU.

        When ``editable_only=True``, only voltage-based clock points
        (``type == 0`` and ``vbased == 1``) are returned.
        """
        info, status, ctrl = self._read_raw_curve(handle)
        points: List[VfPoint] = []
        for idx in range(255):
            if not (info.mask[idx // 32] & (1 << (idx % 32))):
                continue
            p_info = info.points[idx]
            is_vbased = bool(p_info.vbased == 1)
            if editable_only and not (p_info.type == 0 and is_vbased):
                continue
            p_status = status.points[idx]
            p_ctrl = ctrl.points[idx]
            points.append(
                VfPoint(
                    index=idx,
                    point_type=int(p_info.type),
                    voltage_based=is_vbased,
                    current_uv=int(p_status.uv),
                    current_khz=int(p_status.khz),
                    base_uv=int(p_status.base.uv),
                    base_khz=int(p_status.base.khz),
                    offset_khz=int(p_ctrl.offset_khz),
                )
            )
        return GpuCurveState(
            bus_id=bus_id,
            base_supported=bool(status.base_supported),
            points=points,
        )

    def write_offsets(
        self,
        bus_id: int,
        handle: int,
        offsets: Dict[int, int],
        verify: bool = True,
    ) -> None:
        """Write per-point frequency offsets (in kHz) and verify readback."""
        info, _, ctrl = self._read_raw_curve(handle)
        valid_indices = {
            idx
            for idx in range(255)
            if (info.mask[idx // 32] & (1 << (idx % 32)))
            and info.points[idx].type == 0
            and info.points[idx].vbased == 1
        }
        unknown = set(offsets) - valid_indices
        if unknown:
            raise ValueError(
                f"GPU {bus_id:02x}: invalid or non-editable point indices: {sorted(unknown)[:10]}"
            )
        for idx, offset_khz in offsets.items():
            ctrl.points[idx].offset_khz = int(offset_khz)
        self._query_struct(NVAPI_CLK_VF_POINTS_SET_CONTROL, handle, ctrl, 1)
        if verify:
            _, _, after = self._read_raw_curve(handle)
            mismatches = [
                (idx, offsets[idx], int(after.points[idx].offset_khz))
                for idx in sorted(offsets)
                if int(after.points[idx].offset_khz) != int(offsets[idx])
            ]
            if mismatches:
                sample = mismatches[:5]
                raise NvApiError(
                    f"GPU {bus_id:02x}: V/F readback mismatch ({len(mismatches)} points), "
                    f"first mismatches (idx, wanted, got): {sample}"
                )
