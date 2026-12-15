"""Where the test data lives: renders and camera intrinsics produced by the sim2real digital twin.
sim2real is found at $SIM2REAL_ROOT, else as the sibling folder ../sim2real; the env vars below
override single paths. Tests that need data skip when it is absent."""
from __future__ import annotations

import os
from pathlib import Path

SIM2REAL = Path(os.environ.get("SIM2REAL_ROOT") or Path(__file__).resolve().parent.parent / "sim2real")

_RENDERS = ("work/renders", "scene/renders")
_INTRINSICS = ("assets/camera/calibration/combined/intrinsics.json",)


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

def tilted_renders_dir() -> Path | None:
    """tracking_tests' flight-noise renders (tilted camera; pose.json with camera_to_m), env TILT_RENDERS,
    else the sibling ../tracking_tests/frame_following/renders/descent_noisy_moderate_s1."""
    if os.environ.get("TILT_RENDERS"):
        return Path(os.environ["TILT_RENDERS"])
    p = SIM2REAL.parent / "tracking_tests" / "frame_following" / "renders" / "descent_noisy_moderate_s1"
    return p if p.is_dir() else None

