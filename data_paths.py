"""Where the evaluation data lives. sim2real is being reorganised (REFACTOR_PLAN.md: renders -> work/,
intrinsics -> assets/camera/calibration/), so look in the old and new places; env vars override."""
from __future__ import annotations

import os
from pathlib import Path

SIM2REAL = Path(__file__).resolve().parent.parent

_RENDERS = ("scene/renders", "work/renders", "work/scene/renders", "work")
_INTRINSICS = ("assets/camera/calibration/combined/intrinsics.json", "calibration/results/combined/intrinsics.json")


def _first(env: str, candidates: tuple[str, ...], probe: str = "") -> Path | None:
    if os.environ.get(env):
        return Path(os.environ[env])
    for c in candidates:
        p = SIM2REAL / c
        if (p / probe).exists() if probe else p.exists():
            return p
    return None


def renders_dir() -> Path | None:
    """Folder holding payload_id_A5/, payload_grass/, ... (env PAYLOAD_RENDERS)."""
    return _first("PAYLOAD_RENDERS", _RENDERS, probe="payload_id_A5")


def intrinsics_file() -> Path | None:
    """Calibrated camera intrinsics JSON (env PAYLOAD_INTRINSICS)."""
    return _first("PAYLOAD_INTRINSICS", _INTRINSICS)
