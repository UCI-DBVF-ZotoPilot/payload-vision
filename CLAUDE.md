# CLAUDE.md: payload_vision (DBVF flight-side detector)

The detector for the DBVF payload's concentric white-ring marker:
- **finding the marker:** `detect`;
- **reading which payload it is:** `decode_id`, k = 5/7/9 sectors on the rim;
- **ring labelling:** `rings.py`, optionally using the camera attitude;
- **following the marker across frames:** `Tracker`, an ROI tracker.

It's pure Python with OpenCV and NumPy only. It's meant to fly, so keep it lean: no MATLAB, no sim2real
imports.

## The three repos (siblings under one folder)

- `../sim2real`: the digital-twin engine. Renders frames of this marker; the shared venv is `../sim2real/.venv`.
  **Its `CLAUDE.md` holds the full rules (GPU safety, pushing, editing).** Read it before touching renders.
- `payload_vision` (this): the detector package. No study results here.
- `../tracking_tests`: studies that run this package on rendered sequences, plus all results and reports.

All three are private repos in the UCI-DBVF-ZotoPilot GitHub org (remote `dbvf`). Push only when the user
asks, and only there.

## Rules

- **Tests before and after every change:** run `..\sim2real\.venv\Scripts\python -m pytest -q` from this
  folder. A behaviour change gets a test that fails before it and passes after. Some tests read renders and
  intrinsics from sim2real (`data_paths.py`), and skip when those are absent.
- **Pin OpenCV:** use `opencv-python==5.1.0.95`, the reference version. OpenCV 5 changed a function's
  output shape that this code depends on.
- **Defaults are flight behaviour.** Changing a default in `config.py` changes every study, so make new
  behaviour opt-in, and ask the user before flipping a default.
- **Measure effects in tracking_tests:** re-run the affected study there (e.g.
  `frame_following/run_tracking.py`) and report the numbers before and after.
- **Commits:** one logical change each, with explicit file lists. Use the Edit tool or byte-safe scripts.
  Never `sed -i`.

## Map

- `detect.py`: adaptive-threshold concentric-ellipse detector, with a sub-pixel gradient refit.
- `decode.py`: angular-FFT ID decoder.
- `rings.py`: which detected edge is which ring; `centre_labelled`, tilt-aware with an attitude.
- `tracker.py`: full-frame search until acquired, then ROI; exact map-back from the downscaled ROI.
- `camera.py`, `marker.py`, `config.py`, `types.py`: the camera model, the marker geometry, settings and
  result types.
