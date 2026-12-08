"""Evaluate payload_vision on the digital-twin render folders and write a markdown report.

    ../.venv/Scripts/python.exe run_eval.py [--renders DIR] [--out out] [--threads 1]

DIR defaults to data_paths.renders_dir() (scene/renders or work/..., or env PAYLOAD_RENDERS).

Per pose folder (3_mjpeg.png + payload_eval.json with truth_px): full-frame detection, ID decode,
ROI tracker re-detection on the same frame, undistorted centre (if intrinsics exist), timings.
Writes out/eval_report.md, out/eval_results.json and overlay images in out/overlays/.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from data_paths import intrinsics_file, renders_dir
from payload_vision import CameraModel, DecoderConfig, Tracker, decode_id, detect, reference_ellipse

HERE = Path(__file__).resolve().parent
OUTER_RIM_M = 0.148                       # plan radius of the outer rim edge; payload_eval's ring_radius_px
SETS = {                                  # folder -> truth k (None = no code); "name" = from the pose name
    "payload_id_A5": 5, "payload_id_A7": 7, "payload_id_A9": 9,
    "payload_grass": None, "payload_idx_extremes": "name", "payload_shadow_A9": 9,
}


def expected_failure(folder: str, pose: str) -> bool:
    if folder == "payload_idx_extremes" and pose.endswith("ae_240"):
        return True
    return folder == "payload_shadow_A9" and pose in ("h07.00_shadow_on_payload", "h10.00_shadow_on_payload")


def timed(fn, reps: int):
    out, ts = None, []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return out, statistics.median(ts)


def overlay(img, det, idr, truth, path: Path, half: int):
    ov = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if det is not None:
        for e in det.ellipses:
            cv2.ellipse(ov, e.as_cv(), (0, 255, 0) if e.polarity > 0 else (255, 128, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(ov, tuple(int(round(v)) for v in det.centre), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    cv2.drawMarker(ov, tuple(int(round(v)) for v in truth), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
    c = det.centre if det is not None else truth
    x0, y0 = max(int(c[0]) - half, 0), max(int(c[1]) - half, 0)
    crop = cv2.resize(ov[y0:y0 + 2 * half, x0:x0 + 2 * half], (360, 360), interpolation=cv2.INTER_NEAREST)
    label = "no detection" if det is None else (f"ID k={idr.k}" if idr.accepted else f"no code (best k={idr.best_k})")
    label += "" if idr is None else f"  margin {idr.margin:.1f}"
    if det is not None and not det.confident:
        label = "NOT CONFIDENT  " + label
    cv2.rectangle(crop, (0, 0), (360, 22), (0, 0, 0), -1)
    cv2.putText(crop, f"{path.stem}: {label}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), crop)
    return crop


def evaluate(renders: Path, out: Path, reps: int, camera: CameraModel | None):
    rows = []
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    dcfg = DecoderConfig()
    for folder, tk in SETS.items():
        for p in sorted(q for q in (renders / folder).iterdir() if (q / "3_mjpeg.png").is_file()):
            img = cv2.imread(str(p / "3_mjpeg.png"), cv2.IMREAD_GRAYSCALE)
            ev = json.loads((p / "payload_eval.json").read_text())
            truth = np.array(ev["truth_px"], float)
            px_per_m = ev["ring_radius_px"] / OUTER_RIM_M
            truth_k = int(p.name.split("_")[0][1:]) if tk == "name" else tk
            det, t_full = timed(lambda: detect(img), reps)
            r = dict(set=folder, pose=p.name, truth_k=truth_k, height_m=ev["pose"]["height_m"],
                     off_nadir_deg=ev["pose"].get("off_nadir_deg", 0.0), px_per_m=px_per_m, t_full_ms=t_full,
                     expected_fail=expected_failure(folder, p.name), found=False, detected=det is not None)
            idr = None
            if det is not None:
                err = float(np.hypot(*(np.array(det.centre) - truth)))
                group_mean = np.mean([[e.cx, e.cy] for e in det.ellipses], 0)     # research-script centre
                ref_c = ev.get("centre_px")
                r.update(confident=det.confident, strength=det.strength, n_sizes=det.n_sizes, centre=det.centre, err_px=err, err_cm=err / px_per_m * 100, n_ellipses=len(det.ellipses),
                         a_max=det.largest.a, found=bool(err < 3 or err / px_per_m < 0.03),
                         ref_diff_px=float(np.hypot(*(group_mean - ref_c))) if ref_c else None,
                         err_mean_px=float(np.hypot(*(group_mean - truth))))
                idr, t_dec = timed(lambda: decode_id(img, det, dcfg), max(1, reps // 2))
                r.update(id_k=idr.k, best_k=idr.best_k, id_score=idr.score, id_margin=idr.margin,
                         id_accepted=idr.accepted, id_scores=idr.scores, t_decode_ms=t_dec,
                         ref_ellipse_a=reference_ellipse(det).a)
                # ROI tracker: seed with the full-frame detection, then re-detect on the same frame
                trk = Tracker(camera=camera)
                trk.last = det
                roi, scale = trk.roi_for(det)
                d2, t_roi = timed(lambda: (setattr(trk, "last", det), trk.update(img))[1], reps)
                r.update(t_roi_ms=t_roi, roi_px=roi[2], roi_scale=scale, roi_mode=trk.last_mode,
                         roi_err_px=float(np.hypot(*(np.array(d2.centre) - truth))) if d2 else None)
                if camera is not None:
                    du = detect(img, camera=camera)
                    tu = camera.undistort_points(truth[None])[0]
                    r["undist_err_px"] = float(np.hypot(*(np.array(du.centre_undistorted) - tu)))
            half = int(max(48, 0.3 * px_per_m))
            overlay(img, det, idr, truth, out / "overlays" / f"{folder}__{p.name}.png", half)
            rows.append(r)
            print(f"{folder}/{p.name}: found={r['found']} err={r.get('err_px', float('nan')):.2f}px "
                  f"id={r.get('id_k')} margin={r.get('id_margin', 0):.2f} full={t_full:.0f}ms roi={r.get('t_roi_ms', 0):.1f}ms")
    return rows


def sequence_benchmark(renders: Path, n: int = 300) -> list[dict]:
    """Tracker on a synthetic moving sequence: each frame is a pose render shifted by a slow circular
    drift (sub-pixel warp), so the ROI must follow. Reports per-frame ms for full-frame vs tracker."""
    out = []
    for pose in ("h02.00_u+0.00_v+0.00", "h05.00_u+0.00_v+0.00", "h10.00_u+0.00_v+0.00"):
        img = cv2.imread(str(renders / "payload_id_A7" / pose / "3_mjpeg.png"), cv2.IMREAD_GRAYSCALE)
        frames, shifts = [], []
        for i in range(n):
            dx, dy = 60 * np.cos(i / 40), 40 * np.sin(i / 40)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            frames.append(cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT))
            shifts.append((dx, dy))
        trk = Tracker()
        trk.update(frames[0])
        c0 = np.array(trk.last.centre) - shifts[0]
        ts, errs, modes = [], [], Counter()
        for f, s in zip(frames[1:], shifts[1:]):
            t = time.perf_counter()
            d = trk.update(f)
            ts.append((time.perf_counter() - t) * 1e3)
            modes[trk.last_mode] += 1
            if d is not None:
                errs.append(float(np.hypot(*(np.array(d.centre) - s - c0))))
        tf = []
        for f in frames[:20]:
            t = time.perf_counter()
            detect(f)
            tf.append((time.perf_counter() - t) * 1e3)
        out.append(dict(pose=pose, full_ms=statistics.median(tf), track_ms_median=statistics.median(ts),
                        track_ms_p95=float(np.percentile(ts, 95)), fps=1e3 / statistics.mean(ts),
                        modes=dict(modes), drift_err_px_p95=float(np.percentile(errs, 95)) if errs else None))
        print(out[-1])
    return out


def negative_crops(renders: Path) -> dict:
    """False-detection check: run detect() on the frame quadrants that do not contain the payload
    (footprint padded by 1.6 x the outer rim + 25 px) in the ID and null sets: grass only, no marker."""
    n = hits = any_ = 0
    worst = 0.0
    for folder in ("payload_id_A5", "payload_id_A7", "payload_id_A9", "payload_grass"):
        for p in sorted(q for q in (renders / folder).iterdir() if (q / "3_mjpeg.png").is_file()):
            img = cv2.imread(str(p / "3_mjpeg.png"), cv2.IMREAD_GRAYSCALE)
            ev = json.loads((p / "payload_eval.json").read_text())
            tx, ty = ev["truth_px"]
            pad = 1.6 * ev["ring_radius_px"] + 25
            H, W = img.shape
            for x0, y0 in ((0, 0), (W // 2, 0), (0, H // 2), (W // 2, H // 2)):
                if x0 - pad < tx < x0 + W // 2 + pad and y0 - pad < ty < y0 + H // 2 + pad:
                    continue
                d = detect(img[y0:y0 + H // 2, x0:x0 + W // 2])
                n += 1
                any_ += d is not None
                hits += d is not None and d.confident
                if d is not None:
                    worst = max(worst, d.strength)
    return dict(crops=n, false_detections=hits, any_group=any_, worst_strength=worst)


SHEET = ["payload_id_A5__h02.00_u+0.00_v+0.00", "payload_id_A7__h03.00_u+0.50_v+0.00", "payload_id_A9__h05.00_u+0.00_v-0.50",
         "payload_id_A5__h07.00_u+0.00_v+0.00", "payload_id_A7__h10.00_u+0.00_v+0.00", "payload_id_A9__h10.00_u+0.00_v+0.00",
         "payload_grass__h02.00_u+0.00_v+0.00", "payload_grass__h09.14_u+0.00_v+0.00", "payload_shadow_A9__h03.00_shadow_on_payload",
         "payload_idx_extremes__A7_h10.00_u+0.00_v+0_gain_x30", "payload_idx_extremes__A9_h02.00_u+0.00_v+0_ae_240",
         "payload_shadow_A9__h07.00_shadow_on_payload"]


def contact_sheet(out: Path) -> None:
    tiles = [cv2.imread(str(out / "overlays" / f"{n}.png")) for n in SHEET]
    tiles = [t if t is not None else np.zeros((360, 360, 3), np.uint8) for t in tiles]
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(out / "sheet.png"), np.vstack(rows))


def fmt(v, f=".2f", none="-"):
    return none if v is None else format(v, f)


def report(rows, seq, neg, out: Path, threads: int, camera_used: bool):
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    L = ["# payload_vision evaluation", "",
         f"Generated by `vision/run_eval.py`. OpenCV threads: {threads} (`cv2.setNumThreads`). Timings are medians "
         "of repeated runs on this laptop CPU, Python 3 + OpenCV " + cv2.__version__ + ".", "",
         "Found = centre within 3 px or 3 cm of `truth_px` (same rule as `scene/evaluate_payload.py`). "
         "ID correct = accepted and k equal to truth. Expected failures (AE 240 extremes; drone shadow on the "
         "payload at 7 m and 10 m) are listed but kept out of the headline rates. `confident` = passed the confidence "
         "gate (strength >= 12, or >= 3 ring sizes and strength >= 6); the tracker only acquires on confident detections.", "",
         "## Headline", "", "| set | poses | found (confident) | centre err px median / max | ID correct | wrong ID | rejected (no code) | full-frame ms | ROI ms |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s, rs in by.items():
        core = [r for r in rs if not r["expected_fail"]]
        f = [r for r in core if r["found"]]
        fc = sum(1 for r in f if r["confident"])
        errs = [r["err_px"] for r in f]
        coded = [r for r in core if r["truth_k"] is not None]
        ok = sum(1 for r in coded if r.get("id_accepted") and r["id_k"] == r["truth_k"])
        wrong = sum(1 for r in core if r.get("id_accepted") and r["id_k"] != r["truth_k"])
        rej = sum(1 for r in core if r["detected"] and not r.get("id_accepted"))
        idc = f"{ok}/{len(coded)}" if coded else "n/a (null set)"
        L.append(f"| {s} | {len(core)}{f' (+{len(rs) - len(core)} expected fails)' if len(rs) > len(core) else ''} | "
                 f"{len(f)}/{len(core)} ({fc}) | {fmt(statistics.median(errs)) if errs else '-'} / {fmt(max(errs)) if errs else '-'} | "
                 f"{idc} | {wrong} | {rej} | {statistics.median(r['t_full_ms'] for r in rs):.0f} | "
                 f"{statistics.median(r['t_roi_ms'] for r in rs if 't_roi_ms' in r):.1f} |")
    ids = [r for r in rows if r["set"] in ("payload_id_A5", "payload_id_A7", "payload_id_A9")]
    nid = sum(1 for r in ids if r.get("id_accepted") and r["id_k"] == r["truth_k"])
    grass = by["payload_grass"]
    L += ["", f"**Reference targets:** IDs on A5/A7/A9 **{nid}/{len(ids)}** (target 55/55); detections on payload_grass "
          f"**{sum(r['found'] for r in grass)}/{len(grass)}** (target 66/66); false IDs on the null set "
          f"**{sum(1 for r in grass if r.get('id_accepted'))}/{len(grass)}**; "
          f"max centre error on found poses **{max(r['err_px'] for r in rows if r['found']):.2f} px**.", ""]
    L += [f"**False detections on payload-free grass crops** (640 x 400 frame quadrants away from the payload): "
          f"**{neg['false_detections']}/{neg['crops']} confident** ({neg['any_group']} crops return some non-confident best group; "
          f"strongest {neg['worst_strength']:.1f}). Wrong-spot detections among all poses: "
          f"{sum(1 for r in rows if r['detected'] and not r['found'])}, of which confident: "
          f"{sum(1 for r in rows if r['detected'] and not r['found'] and r['confident'])}.", ""]
    diffs = [r["ref_diff_px"] for r in rows if r.get("ref_diff_px") is not None]
    L += [f"Agreement with the research script (`payload_eval.json` `centre_px` vs this package's group-mean centre): "
          f"max difference {max(diffs):.2e} px over {len(diffs)} poses: the detector port is behaviour-identical. "
          "The package reports the group **median** centre by default (`DetectorConfig.centre_method`); "
          "the table below compares the two.", ""]
    L += ["| set | mean centre err px median / max (research) | median centre err px median / max (default) |", "|---|---|---|"]
    for s, rs in by.items():
        f = [r for r in rs if r["found"] and not r["expected_fail"]]
        L.append(f"| {s} | {statistics.median(r['err_mean_px'] for r in f):.2f} / {max(r['err_mean_px'] for r in f):.2f} | "
                 f"{statistics.median(r['err_px'] for r in f):.2f} / {max(r['err_px'] for r in f):.2f} |")
    L.append("")

    # confusion
    cols = ["5", "7", "9", "rejected", "not detected"]
    conf = defaultdict(Counter)
    for r in rows:
        if r["expected_fail"]:
            continue
        t = "no code" if r["truth_k"] is None else str(r["truth_k"])
        p = "not detected" if not r["detected"] else (str(r["id_k"]) if r.get("id_accepted") else "rejected")
        conf[t][p] += 1
    L += ["## ID confusion matrix (all sets, expected failures excluded)", "", "| truth \\ decoded | " + " | ".join(cols) + " |",
          "|---|" + "---|" * len(cols)]
    for t in ("5", "7", "9", "no code"):
        L.append(f"| {t} | " + " | ".join(str(conf[t][c]) for c in cols) + " |")

    # null set scores vs ceilings
    dcfg = DecoderConfig()
    L += ["", "## ID scores vs the no-code ceilings", "",
          f"Accept rule: score / ceiling(k) >= {dcfg.accept_margin} with ceilings {dcfg.null_ceiling} "
          "(measured on payload_grass in the research study).", "",
          "| set | max no-code score k5 / k7 / k9 | min margin of correct IDs | max margin on null set |", "|---|---|---|---|"]
    for s, rs in by.items():
        det = [r for r in rs if r["detected"] and not r["expected_fail"]]
        if not det:
            continue
        mx = {k: max(r["id_scores"][k] for r in det) for k in (5, 7, 9)}
        corr = [r["id_margin"] for r in det if r["truth_k"] is not None and r.get("id_k") == r["truth_k"]]
        nulls = [r["id_margin"] for r in det if r["truth_k"] is None]
        L.append(f"| {s} | {mx[5]:.2f} / {mx[7]:.2f} / {mx[9]:.2f} | {fmt(min(corr)) if corr else '-'} | {fmt(max(nulls)) if nulls else '-'} |")

    # height table
    L += ["", "## By height (ID sets + null set, expected failures excluded)", "",
          "| height m | poses | found | centre err px median / max | centre err cm max | ROI err px max | ID correct (coded) | full ms | ROI px (scale) | ROI ms | decode ms |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    hs = defaultdict(list)
    for r in rows:
        if r["set"] in SETS and r["set"] not in ("payload_idx_extremes",) and not r["expected_fail"]:
            hs[r["height_m"]].append(r)
    for h in sorted(hs):
        rs = hs[h]
        f = [r for r in rs if r["found"]]
        coded = [r for r in rs if r["truth_k"] is not None]
        ok = sum(1 for r in coded if r.get("id_k") == r["truth_k"])
        roi = [r for r in rs if "t_roi_ms" in r]
        L.append(f"| {h:.2f} | {len(rs)} | {len(f)} | {statistics.median(r['err_px'] for r in f):.2f} / {max(r['err_px'] for r in f):.2f} | "
                 f"{max(r['err_cm'] for r in f):.2f} | {fmt(max((r['roi_err_px'] or 0) for r in roi))} | {ok}/{len(coded)} | "
                 f"{statistics.median(r['t_full_ms'] for r in rs):.0f} | {roi[0]['roi_px']} ({roi[0]['roi_scale']}x) | "
                 f"{statistics.median(r['t_roi_ms'] for r in roi):.1f} | {statistics.median(r['t_decode_ms'] for r in roi):.1f} |")
    if camera_used:
        ue = [r["undist_err_px"] for r in rows if r.get("undist_err_px") is not None and r["found"]]
        re_ = [r["err_px"] for r in rows if r.get("undist_err_px") is not None and r["found"]]
        L += ["", f"Undistort-after-fit (group contours refit in undistorted px, compared with the undistorted truth): "
              f"median {statistics.median(ue):.2f} px, max {max(ue):.2f} px; raw-pixel fit median {statistics.median(re_):.2f}, max {max(re_):.2f}."]

    L += ["", "## Tracker benchmark (synthetic drifting sequence, 300 frames)", "",
          "Frames are one render warped along a 60 x 40 px circular drift; the tracker re-detects in a ROI around the "
          "last centre, downscaled so the largest ring is about 20 px.", "",
          "| pose | full-frame ms | tracker ms median / p95 | tracker FPS | modes | drift-corrected centre err p95 px |", "|---|---|---|---|---|---|"]
    for q in seq:
        L.append(f"| {q['pose']} | {q['full_ms']:.0f} | {q['track_ms_median']:.2f} / {q['track_ms_p95']:.2f} | {q['fps']:.0f} | "
                 f"{q['modes']} | {fmt(q['drift_err_px_p95'])} |")

    L += ["", "## Failures and expected failures", "", "| set | pose | expected | detected | confident (sizes, strength) | err px | decoded | margin |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bad = (not r["found"]) or (r["found"] and not r["confident"]) or (r["truth_k"] is not None and r.get("id_k") != r["truth_k"]) or (r["truth_k"] is None and r.get("id_accepted"))
        if bad:
            L.append(f"| {r['set']} | {r['pose']} | {'yes' if r['expected_fail'] else '**no**'} | {r['detected']} | "
                     f"{'-' if not r['detected'] else ('yes' if r['confident'] else 'no')} ({r.get('n_sizes', '-')}, {fmt(r.get('strength'), '.1f')}) | "
                     f"{fmt(r.get('err_px'))} | {r.get('id_k') if r.get('id_accepted') else 'rejected' if r['detected'] else '-'} | {fmt(r.get('id_margin'))} |")
    (out / "eval_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", type=Path, default=renders_dir())
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--intrinsics", type=Path, default=intrinsics_file())
    a = ap.parse_args()
    cv2.setNumThreads(a.threads)
    if a.renders is None:
        ap.error("render folders not found; pass --renders or set PAYLOAD_RENDERS")
    camera = CameraModel.from_json(a.intrinsics) if a.intrinsics and a.intrinsics.is_file() else None
    rows = evaluate(a.renders, a.out, a.reps, camera)
    seq = sequence_benchmark(a.renders)
    neg = negative_crops(a.renders)
    (a.out / "eval_results.json").write_text(json.dumps(dict(rows=rows, sequence=seq, negatives=neg), indent=1, default=str))
    contact_sheet(a.out)
    print(report(rows, seq, neg, a.out, a.threads, camera is not None))


if __name__ == "__main__":
    main()
