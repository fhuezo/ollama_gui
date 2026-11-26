"""Hardware telemetry helpers (optional NVIDIA GPU VRAM probing)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

_NVIDIA_SMI_PATH: str | None = None
_NVIDIA_SMI_CHECKED = False


@dataclass
class GPUInfo:
    """Snapshot of a single GPU's VRAM usage."""

    name: str
    vram_used_mb: int
    vram_total_mb: int

    @property
    def usage_percent(self) -> float:
        if self.vram_total_mb <= 0:
            return 0.0
        return min(100.0, max(0.0, (self.vram_used_mb / self.vram_total_mb) * 100.0))


def get_gpu_info() -> list[GPUInfo]:
    """Query local NVIDIA GPU VRAM usage via nvidia-smi if available.

    Returns an empty list immediately when ``nvidia-smi`` is not installed
    or if the query fails.
    """
    global _NVIDIA_SMI_PATH, _NVIDIA_SMI_CHECKED
    if not _NVIDIA_SMI_CHECKED:
        _NVIDIA_SMI_PATH = shutil.which("nvidia-smi")
        _NVIDIA_SMI_CHECKED = True

    if not _NVIDIA_SMI_PATH:
        return []

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [
                _NVIDIA_SMI_PATH,
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            creationflags=creationflags,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []

        gpus: list[GPUInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                used = int(float(parts[1]))
                total = int(float(parts[2]))
                gpus.append(GPUInfo(name=parts[0], vram_used_mb=used, vram_total_mb=total))
            except ValueError:
                continue
        return gpus
    except Exception:
        return []
