"""GPU inventory discovery combining NVAPI handles with nvidia-smi index & UUID."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

from .nvapi import NvApiBackend

INDEX_RE = re.compile(r"^(?:gpu)?(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class GpuInfo:
    """Identity and NVAPI handle for a single physical NVIDIA GPU."""

    index: int
    bus_id: int
    pci_bus: str
    uuid: Optional[str]
    name: str
    handle: int

    @property
    def short_pci(self) -> str:
        parts = self.pci_bus.split(":")
        if len(parts) >= 2:
            return f"{parts[-2].lower()}:{parts[-1].lower()}"
        return f"{self.bus_id:02x}:00.0"

    @property
    def short_uuid(self) -> str:
        if not self.uuid:
            return "n/a"
        # GPU-12345678-b634-... -> GPU-12345678
        parts = self.uuid.split("-")
        return "-".join(parts[:2]) if len(parts) >= 2 else self.uuid

    @property
    def label(self) -> str:
        if self.uuid:
            return f"GPU {self.index} ({self.short_pci}, {self.short_uuid})"
        return f"GPU {self.index} ({self.short_pci})"


def parse_pci_bus_id(raw: str) -> int:
    """Parse PCI bus number from strings like ``00000000:81:00.0``, ``81:00.0``, ``0x81``, ``pci:81``."""
    token = raw.strip().lower()
    if token.startswith("pci:"):
        token = token[4:]
    if ":" in token:
        parts = token.split(":")
        bus_hex = parts[-2]
        return int(bus_hex, 16)
    if token.startswith("0x"):
        return int(token, 16)
    return int(token, 16)


def query_nvidia_smi_inventory() -> List[Dict[str, object]]:
    """Query GPU index, PCI bus ID, UUID, and name from ``nvidia-smi``."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,pci.bus_id,uuid,name",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    rows: List[Dict[str, object]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",", 3)]
        if len(parts) != 4:
            continue
        try:
            idx = int(parts[0])
            bus_id = parse_pci_bus_id(parts[1])
        except ValueError:
            continue
        uuid = parts[2] if parts[2] and not parts[2].startswith("[") else None
        rows.append(
            {
                "index": idx,
                "pci_bus": parts[1],
                "bus_id": bus_id,
                "uuid": uuid,
                "name": parts[3],
            }
        )
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def discover_gpus(
    backend: NvApiBackend,
    smi_rows: Optional[Sequence[Mapping[str, object]]] = None,
) -> List[GpuInfo]:
    """Enumerate GPUs via NVAPI and enrich with nvidia-smi index, UUID, and name."""
    handles = backend.enum_gpus()
    if smi_rows is None:
        smi_rows = query_nvidia_smi_inventory()

    smi_by_bus: Dict[int, Mapping[str, object]] = {}
    for row in smi_rows:
        bus_id = int(row["bus_id"])
        if bus_id not in smi_by_bus:
            smi_by_bus[bus_id] = row

    gpus: List[GpuInfo] = []
    used_indices = {int(r["index"]) for r in smi_by_bus.values()}
    next_fallback_index = 0

    for bus_id, handle in sorted(handles.items()):
        row = smi_by_bus.get(bus_id)
        if row is not None:
            gpus.append(
                GpuInfo(
                    index=int(row["index"]),
                    bus_id=bus_id,
                    pci_bus=str(row["pci_bus"]),
                    uuid=str(row["uuid"]) if row.get("uuid") else None,
                    name=str(row.get("name", "")),
                    handle=handle,
                )
            )
        else:
            while next_fallback_index in used_indices:
                next_fallback_index += 1
            gpus.append(
                GpuInfo(
                    index=next_fallback_index,
                    bus_id=bus_id,
                    pci_bus=f"00000000:{bus_id:02x}:00.0",
                    uuid=None,
                    name="",
                    handle=handle,
                )
            )
            used_indices.add(next_fallback_index)
            next_fallback_index += 1

    gpus.sort(key=lambda g: (g.index, g.bus_id))
    return gpus


def resolve_gpu_selectors(
    gpus: Sequence[GpuInfo],
    selectors: Optional[Sequence[str]],
) -> List[GpuInfo]:
    """Resolve CLI ``--gpu`` selectors into ordered, deduplicated ``GpuInfo`` objects.

    Supported selector formats:
      - ``all``
      - nvidia-smi index: ``0``, ``1``, ``gpu0``, ``gpu1``
      - GPU UUID or unique prefix: ``GPU-12345678-...``, ``GPU-12345678``
      - Explicit PCI bus ID: ``00000000:81:00.0``, ``81:00.0``, ``0x81``, ``pci:81``
    """
    if not selectors or any(s.strip().lower() == "all" for s in selectors):
        return list(gpus)

    available_desc = ", ".join(g.label for g in gpus) or "(none)"
    chosen: List[GpuInfo] = []
    seen_handles = set()

    for raw in selectors:
        token = raw.strip()
        lower = token.lower()
        matches: List[GpuInfo] = []

        idx_match = INDEX_RE.match(token)
        if idx_match:
            target_idx = int(idx_match.group(1))
            matches = [g for g in gpus if g.index == target_idx]
        elif lower.startswith("gpu-"):
            matches = [g for g in gpus if g.uuid and g.uuid.lower().startswith(lower)]
        elif ":" in lower or lower.startswith("0x"):
            try:
                target_bus = parse_pci_bus_id(token)
            except ValueError as exc:
                raise ValueError(f"Invalid PCI GPU selector {raw!r}") from exc
            matches = [g for g in gpus if g.bus_id == target_bus]
        else:
            raise ValueError(
                f"Unrecognized GPU selector {raw!r}. Use nvidia-smi index (0, gpu0), "
                f"UUID (GPU-...), explicit PCI bus (81:00.0, 0x81), or 'all'."
            )

        if not matches:
            raise ValueError(f"GPU selector {raw!r} matched no device. Available: {available_desc}")
        if len(matches) > 1:
            matched_desc = ", ".join(g.label for g in matches)
            raise ValueError(
                f"GPU selector {raw!r} is ambiguous and matched multiple devices: {matched_desc}"
            )

        gpu = matches[0]
        if gpu.handle not in seen_handles:
            chosen.append(gpu)
            seen_handles.add(gpu.handle)

    return chosen
