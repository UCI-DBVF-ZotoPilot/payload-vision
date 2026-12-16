# payload_vision: DBVF payload identification (OpenCV, Python)

Finds the DBVF payload's concentric white-ring marker in a downward camera frame (Arducam B0332, OV9281
mono, 1280x800) and decodes which payload it is: k = 5, 7 or 9 white sectors on the rim (layout A).
It is a clean port of the research scripts `scene/evaluate_payload.py` (detector) and
`scene/decode_id2.py` (ID decoder), plus an ROI tracker. It does **not** estimate range or pose: it
returns the image geometry those need.

This repo is the flight-side package only. Its evaluation on the digital-twin renders is a study, and
lives in the sibling repo `../tracking_tests`:
- `detector_eval/run_eval.py` writes `detector_eval/out/eval_report.md`, with overlays and a contact
  sheet.
- The frame-following tests are there too.

The digital twin itself is `../sim2real`.

## Quick start

```python
import cv2
from payload_vision import detect, decode_id, Tracker, CameraModel

frame = cv2.imread("3_mjpeg.png", cv2.IMREAD_GRAYSCALE)      # 8-bit mono (BGR is converted)
det = detect(frame)                                          # Detection | None
if det and det.confident:
    idr = decode_id(frame, det)                              # IdResult
    print(det.centre, idr.k if idr.accepted else "no code")

trk = Tracker()                                              # per video frame:
det = trk.update(frame)                                      # full frame until acquired, then ROI
```

```powershell
<venv>\Scripts\python.exe -m pip install -e .      # e.g. the shared venv ..\sim2real\.venv
<venv>\Scripts\python.exe -m pytest tests -q        # unit tests
```

Dependencies: `opencv-python` and `numpy` only (`pytest` for the tests).

The unit tests read a few frames and the camera intrinsics produced by sim2real:
- sim2real is found at `$SIM2REAL_ROOT`, else as the sibling folder `../sim2real`;
- `PAYLOAD_RENDERS` and `PAYLOAD_INTRINSICS` override single paths (see `data_paths.py`);
- tests whose data is missing are skipped.

## I/O contract

### Inputs
| input | type | notes |
|---|---|---|
| `frame` | `np.ndarray` uint8, HxW (or HxWx3 BGR) | the camera frame as delivered (MJPEG-decoded); no absolute DN thresholds are used, so AE, gain and gamma may vary |
| `camera` (optional) | `CameraModel(K, dist)` | OpenCV pinhole + distortion for this resolution. `CameraModel.from_json(intrinsics.json)`. Adds undistorted outputs; detection itself runs on raw pixels |
| `roi` (optional) | `(x, y, w, h)` px | restrict the search (a hint from the tracker, the EKF or the previous frame) |
| `downscale` (optional) | int | integer downscale of the searched image (for big rings at low altitude) |
| `gravity_cam` (optional) | 3-vector | with `label_rings`: gravity direction in camera coordinates (x right, y down, z along the optical axis; nadir = `(0, 0, 1)`), from the IMU attitude and the camera mount. Makes `centre_labelled` correct for a tilted camera; `None` (default): nadir, outputs as before |

### Outputs: `detect(...) -> Detection | None`
| field | meaning |
|---|---|
| `centre` | marker centre, raw (distorted) px: median of the group's ellipse centres (`centre_method="mean"` reproduces the research script) |
| `ellipses` | the concentric group, largest first: `Ellipse(cx, cy, a, b, angle_deg, polarity, strength)`. `a`/`b` are semi-axes in px; `angle_deg` is the major axis (OpenCV convention); `polarity` +1 = bright blob boundary, -1 = dark. Refit on sub-pixel gradient-maximum edge points (`DetectorConfig.subpixel_edges`, default on) |
| `ellipses_contour` | the same group's threshold-contour fits before that refit (`None` with `subpixel_edges=False`). `decode_id` unwraps on these, because its no-code ceilings were measured on them |
| `confident` | passed the confidence gate. **Use only confident detections**: `detect` always returns its best group when it finds one, including in payload-free grass, where that group is noise |
| `strength`, `n_sizes` | total edge strength (contour gradient / frame median gradient) and the number of distinct ring sizes |
| `centre_undistorted`, `ellipses_undistorted` | with `camera`: the group's contours refit in undistorted pixel coordinates (same K) |
| `marker` | `"dbvf_concentric_rings_v1"`: which marker design produced it |
| `roi` | the window searched, or `None` for the full frame |
| `labels` | with `DetectorConfig(label_rings=True)` and `camera`: the physical edge of each ellipse (`payload_vision.marker.DBVF_RINGS_V1` names: `b1_in`, `b1_out`, `b2_in`, `b2_out`, `code_in`, `code_out`, `hole`, `floor_in`, `floor_out`; `None` = unlabelled), same order as `ellipses`. Otherwise `None` |
| `centre_labelled`, `centre_plane_z`, `centre_labelled_method` | with labelling: the payload axis point in the plane `centre_plane_z` (0.405 m above the payload's bottom face), raw px. `"pair"`: band midlines (inner + outer edge of a white band, each moved to that plane by its own height); `"inner"`: inner band edges moved to the plane; `"none"`: equal to `centre` (no usable labels, camera-to-plane depth > `label_max_depth_m` (no limit by default), or > `label_max_shift_px` = 0.75 px from `centre`, when the labels are dropped too). `centre` itself is unchanged |

`None` means no concentric group at all.

### Outputs: `decode_id(frame, det) -> IdResult`
| field | meaning |
|---|---|
| `accepted`, `k` | `k` in {5, 7, 9} when accepted, else `None` ("no code": a plain-ring payload, or unreadable) |
| `best_k`, `score`, `scores` | best candidate and the per-k scores (coherent angular-FFT power x peak sharpness) |
| `margin` | `score / ceiling[best_k]`, where the ceilings are the highest no-code scores on the 66 plain-ring renders (k5 0.80, k7 1.07, k9 0.63). Accepted when `margin >= 2` |
| `band_rho`, `centre` | where the code band was found (fraction of the reference ellipse) and the refined unwrap centre |

### `Tracker`
`Tracker.update(frame)` runs a full-frame `detect` until it gets a **confident** detection. After that
it searches a square ROI of half-size 1.6 x a_max + the threshold window around the last centre. The
ROI is downscaled by `floor(a_max / 40 px)` (full resolution until the largest ring is 80 px, ~1.7 m),
the crop trimmed to a multiple of the factor so the map back to frame pixels is exact. A ROI hit is accepted
if it lies within 0.5 x a_max + 2 px of the last centre; on a miss the next call is full-frame.
`last_mode` reports `"full"`, `"roi"` or `"none"`. With `label_rings` (and a `camera`), the tracker passes
the previous frame's ring-plane depth (from its labels: `depth_prior`) to `detect`, which rejects label
hypotheses more than 15 % off it. `Tracker.update(frame, gravity_cam=...)` passes the attitude on; with one,
a frame that labels nothing also drops the prior (without one the prior is kept, as before).

ID decoding costs ~11 ms. It is not per-frame work: decode on acquisition and then every N frames, or
vote across frames (see below).

### What range / pose needs (left to you)
- **Bearing:** `centre_undistorted` (or undistort `centre` yourself) plus K.
- **Range from ring size:** needs a known physical radius per ellipse, and **the package does not
  label which physical ring each ellipse is**. The group mixes the inner and outer edges of the two
  white bands (5.5-7.5 and 9.5-12.5 cm), the rim code band (13-14.8 cm), and at low altitude the hole
  and floor ring. The rings sit at different heights on the cone. The "largest consistent" ellipse
  (`reference_ellipse(det)`) is **not** a fixed ring either: measured at nadir it is ≈ 14.1 cm
  (plan-radius equivalent) at 5-10 m, but 12.5 cm at 2 m and 9.7-13.3 cm at 3 m. With `label_rings`,
  `labels` names each ellipse's edge, and `payload_vision.rings.plane_depth` turns them into the
  camera-to-ring-plane depth.
- **Yaw:** the ID sectors carry a phase (the FFT angle at k, from the same unwrap). It is not exposed
  yet. It would come from `decode_id` with no extra image work.

## Configuration
Every threshold is a named field of a frozen dataclass in `payload_vision/config.py` (`DetectorConfig`,
`DecoderConfig`, `TrackerConfig`), with its provenance in comments. The defaults reproduce the
research scripts, except for three additions: the confidence gate, the median centre, and the ID
accept rule `margin >= 2` (the research script gave the ceilings but no accept rule). The decoder
starts its unwrap from the group mean, as the research one does: starting from the median lowered the
worst correct-ID margin from 4.6 to 2.9.

## Results (digital twin, from `../tracking_tests/detector_eval/out/eval_report.md`)
- **IDs:** 55/55 correct on payload_id_A5/A7/A9 (2-10 m, up to ~17° off nadir). The worst
  correct-ID margin is 4.6x the no-code ceiling.
- **Null set (plain rings, payload_grass):** 66/66 detected, and all 66 rejected as "no code" (0 false
  IDs). The highest null margin is 1.00 (by construction: these renders set the ceilings).
- **Centre error vs truth:** median 0.4-0.7 px, max 2.04 px over all found poses (median centre). The
  research mean centre gives max 3.18 px.
- **Camera extremes:** 77/78 detected and 76/78 IDs correct, excluding the 6 expected AE-240 failures.
  The misses are A5 at 10 m with gain x10 + AE 050 (not detected) and A7 at 10 m with AE 220 (detected,
  ID rejected at margin 1.86).
- **Drone shadow:** 8/8 detected with the correct ID. The two known misses (shadow on the payload at
  7/10 m) give non-confident wrong-spot groups, so they are not reported as targets.
- **False positives:** 0/222 confident detections on payload-free grass crops; 0 confident wrong-spot
  detections; 0 wrong IDs in total.
- **Port fidelity:** with `centre_method="mean"` the detector reproduces `payload_eval.json` exactly
  (0 px difference on 214 poses), and the decoder reproduces `decode_id2` scores to ~1e-6.
- **Timing** (Python, one core of this laptop, `cv2.setNumThreads(1)`):
  - Full frame: ~125-160 ms.
  - ROI tracker: 1.0-2.3 ms/frame from 2 to 10 m, i.e. 430-1000 FPS. On a drifting 300-frame sequence
    it stayed in ROI mode on every frame, with p95 centre error ≤ 1.0 px.
  - ID decode: ~11 ms.

## Porting to the Jetson (C++ / CUDA)
Where the time goes (Python, one laptop core, full frame ~125-160 ms):
- Box filters, Sobel, threshold: ~15 ms. They map directly onto `cv::cuda::boxFilter` / `cv::cuda::Sobel`
  (or NPP) or NEON C++. Cheap either way.
- `findContours`: ~2 x 23 ms over ~13 k contours per polarity. It has no CUDA version, so it stays on
  the CPU. In C++ it is the same OpenCV call, so it costs the same.
- Per-contour gating + `fitEllipse` over ~4 k contours: ~90 ms, mostly Python call overhead and
  fitEllipse itself. In C++ the loop is ~5-10x cheaper. The exact area pre-gate is already applied
  before fitting.
- Grouping is O(n²) over a few hundred ellipses, vectorised: ~3 ms.
- ID decoder: one `remap` (25 centre offsets x 66 x 256) + FFT: ~11 ms. Port with `cv::remap` +
  `cv::dft`. Run it at a low rate.

The ROI tracker is what makes the frame rate: 1.0-2.3 ms/frame in Python on this laptop. The earlier
LED study estimated the Orin Nano at 4-6x slower per core. That would be ~5-15 ms in Python and likely
2-4 ms in C++, so C++ on the CPU should hold 100 FPS without CUDA. The full-frame acquisition (~140 ms
here, maybe 0.6-1 s on the Orin in Python) is the part worth porting first. Options: C++ (findContours
plus fitting dominate), running it in a background thread while the ROI tracker runs, or acquiring at
a downscale when the expected ring size allows.

## Next steps worth trying (with the evidence so far)
1. **Ring labelling: done 2026-12-14, off by default** (`DetectorConfig(label_rings=True)` + a `camera`;
   `payload_vision.rings`, `payload_vision.marker`). Each ellipse gets its physical edge from its size
   (with a 1 px slack for blur), its edge polarity (sampled across the ellipse) and size order; the
   tracker's previous-frame depth gates the hypotheses. `centre_labelled` averages each white band's
   inner and outer edge (their biases cancel) after moving every edge to the 0.405 m plane along its own
   parallax; with no band pair, the inner edges. Tracker on the four frame-following sequences
   (median / p95 / max px, truth corrected for the renders' 0.3 % magnification, tracking_tests 0275a8d):

   | sequence | `centre` | `centre_labelled` (default: every height) | with the old 4 m limit |
   |---|---|---|---|
   | descent100_full | 0.127 / 0.514 / 0.601 | 0.054 / 0.253 / 0.553 | 0.075 / 0.511 / 0.601 |
   | ... 3-4 / 2.5-3 / 1.9-2.5 m p95 | 0.122 / 0.333 / 0.559 | 0.057 / 0.053 / 0.102 | 0.061 / 0.053 / 0.102 |
   | descent_A7 | 0.134 / 0.471 / 0.589 | 0.056 / 0.227 / 0.266 | 0.074 / 0.471 / 0.589 |
   | hover_A7 (5 m) | 0.054 / 0.093 / 0.106 | 0.040 / 0.067 / 0.084 | unchanged |
   | descent100_A7_0p5s (>= 4 m) | 0.467 / 0.590 / 0.608 | 0.146 / 0.354 / 0.536 | unchanged |

   IDs unchanged (all correct); ROI cost +0.6 ms median (descent100_full 2.1 -> 2.7 ms). The 4 m limit
   (`label_max_depth_m`) was lifted on 2026-12-14 (user): every sequence and band is better without it.
   Still open: above ~4 m only the inner edges are usually labelled (their +0.1 px bias stays).

   **Tilted camera (2026-12-15):** the nadir correction above moves each edge toward the principal point,
   which is the image of the payload axis only for a nadir camera; on the flight-noise descent (9-21 deg
   roll/pitch) it made `centre_labelled` worse than `centre`. With `gravity_cam` every labelled ellipse is
   back-projected onto its own (level) plane, which gives the circle's 3D centre exactly (parallax and the
   shifted centre of a tilted circle's ellipse), and moved up the vertical to the 0.405 m plane. The
   0.75 px guard then compares with `centre` minus the model's own offset (median ellipse centre - axis
   point), since under tilt the edges legitimately sit ~1 px from the axis. Tracker, median / p95 / max px
   (tracking_tests `accuracy_pass_2/tilt_result.md`):

   | sequence | `centre` | `centre_labelled`, no attitude | with `gravity_cam` |
   |---|---|---|---|
   | flight-noise moderate descent (494 found) | 0.279 / 0.662 / 0.987 | 0.387 / 0.850 / 0.987 | **0.049 / 0.229 / 0.987** |
   | ... 4-10 / 3-4 / 2.5-3 / 1.9-2.5 m median | 0.256 / 0.210 / 0.400 / 0.676 | 0.423 / 0.210 / 0.400 / 0.676 | 0.067 / 0.032 / 0.033 / 0.024 |
   | four nadir sequences | see above | see above | same to 1e-4 px |

   IDs unchanged (490 accepted, 0 wrong). Cost +0.3-0.4 ms median. Without `gravity_cam` every output is
   unchanged. Below 4 m the no-attitude run labelled nothing: a two-size mislabel while the ring re-entered
   the image set a wrong depth prior that was never dropped; with an attitude the tracker drops it.
2. **Sub-pixel edges: done 2026-12-14** (`subpixel_edges`). The threshold contour sits where the blurred
   edge crosses local mean + 0.5 sd, which moves with the paint's brightness. Sun shading on the funnel
   cone shifted inner and outer band edges' centres in opposite directions by 0.2-0.4 px. The refit on
   gradient maxima along the ellipse normals removes most of it. On the 601-frame descent the centre
   error went from median / p95 / max 0.245 / 0.429 / 0.561 to 0.151 / 0.255 / 0.342 px, for +0.4 ms
   per ROI frame. Still open: outer band edges keep -0.2 to -0.5 px (band-profile coupling: a narrow
   black strip next to bright grass), and the rings' heights on the cone cause parallax. Both need ring
   labelling. See `../tracking_tests/frame_following/results/accuracy_pass_2/report.md`.
3. **Temporal voting for the ID.** Per-frame IDs are already 100% on nominal frames. Summing margins
   over a few frames (or k-of-n acceptance) would recover the one rejected extreme (A7 10 m AE 220,
   margin 1.91) and adds protection against a single bad frame.
4. **Confidence gate on real footage.** The gate was set on 222 payload-free grass crops and the
   expected-failure frames. No confident false positive and no confident wrong spot was seen, but the
   margin to the noise is thin under high gain: real targets at gain x30 at 10 m have strength 5.9-7.1,
   against 5.8 for the strongest noise group with 3 sizes. Re-tune on empty-field flights. An ID
   accepted with a high margin (≥ 5) could also confirm a weak detection: the two non-confident real
   detections decode at margins 6.2 and 8.2, while the wrong-spot ones reach at most 3.8.
5. **Undistort-before-fit: not worth it for the centre.** Refitting the group in undistorted px gives
   the same error as the raw fit (median 0.38 px both; max 2.13 vs 2.04 px). The
   lens distortion is mild (k1 0.04) and the marker is small. It matters only for the ellipse *axes*
   used for range near the image edge, so do it when labelling the rings.
6. **Learned model: not now.** The classical pipeline detects every pose and decodes every ID in the
   twin, and it is explainable and cheap. The risk is the sim-to-real gap (real MJPEG artefacts, motion
   blur, specular paint, grass under real sun). Collect and label real frames first. If the classical
   pipeline fails there, a small CNN used only as a **ROI proposer** in front of the same ellipse fit +
   decoder keeps the geometry exact.
7. **Shadow on the payload at 7-10 m** (known misses): the drone's shadow drops the ring contrast to a
   CNR of ~1.3. Local-contrast normalisation (CLAHE) before the threshold is a cheap test.
