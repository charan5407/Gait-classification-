"""Automated GAVD (Gait Abnormality in Video Dataset) Downloader & Sequence Slicer.

Reads GAVD annotation CSVs from `GAVD data/`, downloads each unique YouTube video
once into a temporary cache (on E: if available to protect C: space), slices each
clinically valid gait sequence using frame-accurate linear reading + steady padded
subject bounding-box cropping, splits long sequences into 4-5s sub-clips, and writes
compact H.264 MP4 clips directly into `gait dataset/`.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import yt_dlp

from pipeline.config import DATA_DIR, RAW_DATA_DIR, ROOT_DIR, TEMP_DIR

GAVD_DATA_DIR = ROOT_DIR / "GAVD data"
GAVD_STATUS_JSON = DATA_DIR / "gavd_video_status.json"
GAVD_MANIFEST_CSV = DATA_DIR / "gavd_ingestion_manifest.csv"

# Prefer E:\ for temporary full-length YouTube downloads if available (saves C:\ space)
DEFAULT_YT_CACHE_DIR = Path("E:/gavd_yt_cache") if Path("E:/").exists() else (TEMP_DIR / "gavd_yt_cache")

# Non-clinical GAVD gait_pat categories excluded by default so pathology labels stay medically accurate
NON_CLINICAL_PATTERNS = {"exercise", "style", "pregnant"}


def parse_dict_field(val: Any) -> dict[str, Any]:
    """Safely parse a stringified Python dict from GAVD CSV."""
    if isinstance(val, dict):
        return val
    if not isinstance(val, str) or not val.strip():
        return {}
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def map_gavd_target_dir(gait_pat: str, cam_view: str) -> tuple[Path, str, str]:
    """Map GAVD (gait_pat, cam_view) into the `gait dataset/` hierarchy.

    Returns (target_dir, root_class, expected_gait_state).
    """
    pat = (gait_pat or "").strip().lower()
    view = (cam_view or "").strip().lower()
    is_side = "side" in view

    if pat == "normal":
        if is_side:
            return RAW_DATA_DIR / "normal_walking_data" / "side_view_n" / "gavd", "normal", "normal_side_view"
        return RAW_DATA_DIR / "normal_walking_data" / "front_view_n" / "gavd", "normal", "normal_front_view"

    if pat == "parkinsons":
        return (
            RAW_DATA_DIR / "abnormal_walking_data" / "youtube_screen_recoded" / "Parkinsonian Gait" / "gavd",
            "abnormal",
            "parkinsonian_shuffling",
        )
    if pat == "stroke":
        return (
            RAW_DATA_DIR / "abnormal_walking_data" / "youtube_screen_recoded" / "Hemiplegic Gait" / "gavd",
            "abnormal",
            "hemiplegic_gait",
        )
    if pat == "cerebral palsy":
        return (
            RAW_DATA_DIR / "abnormal_walking_data" / "youtube_screen_recoded" / "Diplegic Gait" / "gavd",
            "abnormal",
            "diplegic_gait",
        )
    if pat == "myopathic":
        return (
            RAW_DATA_DIR / "abnormal_walking_data" / "youtube_screen_recoded" / "Myopathic Gait" / "gavd",
            "abnormal",
            "myopathic_waddling",
        )

    # abnormal, antalgic, prosthetic, inebriated -> jaust_abnormal (preserving view info in path)
    view_sub = "gavd_side" if is_side else "gavd_front"
    return (
        RAW_DATA_DIR / "abnormal_walking_data" / "camera_recording" / "just_abnormal" / view_sub,
        "abnormal",
        "jaust_abnormal",
    )


def compute_even_resize(w: int, h: int, max_dim: int = 640) -> tuple[int, int]:
    """Scale (w, h) preserving aspect ratio with even dimensions <= max_dim."""
    if w <= 0 or h <= 0:
        return 640, 360
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        w = round(w * scale)
        h = round(h * scale)
    w = max(w - (w % 2), 64)
    h = max(h - (h % 2), 64)
    return w, h


def write_frames_h264(frames: list[np.ndarray], out_path: Path, fps: float = 30.0, crf: int = 22) -> bool:
    """Write BGR frames to compact browser-ready H.264 MP4 using imageio-ffmpeg."""
    if not frames:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "bgr24",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    tmp_out = out_path.with_suffix(".tmp.mp4")
    cmd[-1] = str(tmp_out)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert proc.stdin is not None
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        rc = proc.wait(timeout=120)
        if rc == 0 and tmp_out.exists() and tmp_out.stat().st_size > 1024:
            if out_path.exists():
                out_path.unlink()
            tmp_out.rename(out_path)
            return True
    except (OSError, subprocess.SubprocessError):
        if proc.poll() is None:
            proc.kill()
    if tmp_out.exists():
        tmp_out.unlink(missing_ok=True)
    return False


def build_gavd_sequence_plan(
    min_frames: int = 45,
    include_nonclinical: bool = False,
    subclip_len: int = 120,
    min_subclip_len: int = 60,
) -> dict[str, list[dict[str, Any]]]:
    """Parse all GAVD CSV files and group valid sequences by YouTube video ID."""
    csv_files = sorted(GAVD_DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No GAVD CSV files found in {GAVD_DATA_DIR}")

    print(f"Loading {len(csv_files)} GAVD annotation CSV files from {GAVD_DATA_DIR}...")
    dfs = [pd.read_csv(f, low_memory=False) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    # Sort by seq and frame_num for clean linear bounding-box extraction
    df = df.sort_values(["id", "seq", "frame_num"]).reset_index(drop=True)

    by_yt_id: dict[str, list[dict[str, Any]]] = {}
    skipped_nonclinical = 0
    skipped_short = 0

    for seq_id, grp in df.groupby("seq", sort=False):
        first = grp.iloc[0]
        gait_pat = str(first.get("gait_pat", "")).strip().lower()
        if not include_nonclinical and gait_pat in NON_CLINICAL_PATTERNS:
            skipped_nonclinical += 1
            continue

        n_frames = len(grp)
        if n_frames < min_frames:
            skipped_short += 1
            continue

        yt_id = str(first.get("id", "")).strip()
        url = str(first.get("url", "")).strip()
        if not yt_id or not url or yt_id == "nan":
            continue

        cam_view = str(first.get("cam_view", "")).strip()
        vid_info = parse_dict_field(first.get("vid_info"))
        ref_w = float(vid_info.get("width") or 1280)
        ref_h = float(vid_info.get("height") or 720)

        fmin = int(grp["frame_num"].min())
        fmax = int(grp["frame_num"].max())

        # Compute per-frame bboxes
        bboxes = []
        for raw_b in grp["bbox"].tolist():
            b = parse_dict_field(raw_b)
            if b and all(k in b for k in ("left", "top", "width", "height")):
                bboxes.append((float(b["left"]), float(b["top"]), float(b["width"]), float(b["height"])))
            else:
                bboxes.append(None)

        # Split long sequences into sub-clips (~4s each) to maximize distinct gait samples
        total_len = fmax - fmin + 1
        slices: list[tuple[int, int, int, int]] = []  # (start_idx, end_idx, start_frame, end_frame)
        if total_len >= subclip_len + min_subclip_len:
            pos = 0
            while pos < total_len:
                rem = total_len - pos
                if rem < min_subclip_len and slices:
                    # Merge short tail into previous slice
                    prev_s, _, prev_fs, _ = slices[-1]
                    slices[-1] = (prev_s, total_len, prev_fs, fmax)
                    break
                take = subclip_len if rem >= subclip_len + min_subclip_len else rem
                slices.append((pos, pos + take, fmin + pos, fmin + pos + take - 1))
                pos += take
        else:
            slices.append((0, total_len, fmin, fmax))

        target_dir, root_cls, state = map_gavd_target_dir(gait_pat, cam_view)

        for part_idx, (idx0, idx1, sf, ef) in enumerate(slices):
            sub_boxes = [b for b in bboxes[idx0:idx1] if b is not None]
            union_box = None
            if sub_boxes:
                # Robust union using 5th-95th percentile bounds to ignore single-frame outliers
                x1s = [b[0] for b in sub_boxes]
                y1s = [b[1] for b in sub_boxes]
                x2s = [b[0] + b[2] for b in sub_boxes]
                y2s = [b[1] + b[3] for b in sub_boxes]
                ux1 = float(np.percentile(x1s, 5))
                uy1 = float(np.percentile(y1s, 5))
                ux2 = float(np.percentile(x2s, 95))
                uy2 = float(np.percentile(y2s, 95))
                if (ux2 - ux1) >= 24 and (uy2 - uy1) >= 48:
                    union_box = (ux1, uy1, ux2, uy2)

            clip_name = f"gavd_{yt_id}__{seq_id}_p{part_idx:02d}.mp4"
            out_path = target_dir / clip_name

            by_yt_id.setdefault(yt_id, []).append({
                "yt_id": yt_id,
                "url": url,
                "seq_id": str(seq_id),
                "part_idx": part_idx,
                "clip_name": clip_name,
                "out_path": str(out_path),
                "root_class": root_cls,
                "gait_state": state,
                "gait_pat": gait_pat,
                "cam_view": cam_view,
                "start_frame": sf,
                "end_frame": ef,
                "expected_frames": ef - sf + 1,
                "ref_w": ref_w,
                "ref_h": ref_h,
                "union_box": union_box,
            })

    total_clips = sum(len(v) for v in by_yt_id.values())
    norm_clips = sum(1 for v in by_yt_id.values() for c in v if c["root_class"] == "normal")
    abn_clips = total_clips - norm_clips
    print(
        f"Planned {total_clips} raw clips across {len(by_yt_id)} unique YouTube videos "
        f"(Normal: {norm_clips}, Abnormal: {abn_clips}; skipped non-clinical={skipped_nonclinical}, short={skipped_short})."
    )
    return by_yt_id


def compute_steady_crop_rect(
    union_box: tuple[float, float, float, float] | None,
    ref_w: float,
    ref_h: float,
    actual_w: int,
    actual_h: int,
) -> tuple[int, int, int, int]:
    """Compute steady padded crop rectangle (x1, y1, x2, y2) in actual video coordinates."""
    if union_box is None or ref_w <= 0 or ref_h <= 0:
        return 0, 0, actual_w, actual_h

    sx = actual_w / ref_w
    sy = actual_h / ref_h
    ux1, uy1, ux2, uy2 = union_box[0] * sx, union_box[1] * sy, union_box[2] * sx, union_box[3] * sy
    bw = ux2 - ux1
    bh = uy2 - uy1

    # Generous padding so full body, swinging arms, and ground-clearance feet stay inside frame
    pad_x = max(bw * 0.45, 50.0)
    pad_y_top = max(bh * 0.22, 24.0)
    pad_y_bot = max(bh * 0.22, 24.0)

    x1 = max(0, int(np.floor(ux1 - pad_x)))
    y1 = max(0, int(np.floor(uy1 - pad_y_top)))
    x2 = min(actual_w, int(np.ceil(ux2 + pad_x)))
    y2 = min(actual_h, int(np.ceil(uy2 + pad_y_bot)))

    # Ensure sensible minimum crop size
    if (x2 - x1) < 96 or (y2 - y1) < 128:
        return 0, 0, actual_w, actual_h
    return x1, y1, x2, y2


def download_and_slice_youtube_video(
    yt_id: str,
    clips: list[dict[str, Any]],
    cache_dir: Path,
    max_dim: int = 640,
) -> dict[str, Any]:
    """Download one YouTube video, slice all its planned clips in a single linear pass, and delete cache."""
    # Check if all target clips already exist on disk
    pending = [c for c in clips if not Path(c["out_path"]).exists()]
    if not pending:
        return {"yt_id": yt_id, "status": "cached", "clips_ok": len(clips), "clips_err": 0, "records": []}

    url = pending[0]["url"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_tpl = str(cache_dir / f"{yt_id}.%(ext)s")

    # Clean partial files first
    for stale in cache_dir.glob(f"{yt_id}.*"):
        stale.unlink(missing_ok=True)

    ydl_opts = {
        "format": "bestvideo[ext=mp4][height<=720]/bestvideo[height<=720]/best[height<=720]/best",
        "outtmpl": out_tpl,
        "quiet": True,
        "no_warnings": True,
        "retries": 2,
        "socket_timeout": 20,
        "noprogress": True,
    }

    downloaded_path: Path | None = None
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        matches = [p for p in cache_dir.glob(f"{yt_id}.*") if p.is_file() and not p.name.endswith(".part")]
        if matches:
            downloaded_path = matches[0]
    except Exception as exc:
        for stale in cache_dir.glob(f"{yt_id}.*"):
            stale.unlink(missing_ok=True)
        return {
            "yt_id": yt_id,
            "status": f"download_error: {str(exc)[:180]}",
            "clips_ok": 0,
            "clips_err": len(pending),
            "records": [],
        }

    if not downloaded_path or not downloaded_path.exists():
        return {
            "yt_id": yt_id,
            "status": "download_missing_file",
            "clips_ok": 0,
            "clips_err": len(pending),
            "records": [],
        }

    records: list[dict[str, Any]] = []
    clips_ok = 0
    clips_err = 0

    try:
        cap = cv2.VideoCapture(str(downloaded_path))
        if not cap.isOpened():
            return {
                "yt_id": yt_id,
                "status": "cv2_open_error",
                "clips_ok": 0,
                "clips_err": len(pending),
                "records": [],
            }

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 30.0
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        # Prepare active frame windows (GAVD frame_num is 0- or 1-based; check bounds)
        max_needed_frame = max(c["end_frame"] for c in pending)
        if total_frames > 0 and max_needed_frame > total_frames * 1.15:
            # Handle FPS mismatch (e.g., GAVD annotated at 30fps while stream downloaded at 25fps or truncated)
            cap.release()
            return {
                "yt_id": yt_id,
                "status": f"frame_mismatch: max_req={max_needed_frame} total={total_frames}",
                "clips_ok": 0,
                "clips_err": len(pending),
                "records": [],
            }

        # Precompute crop rects & buffers
        buffers: dict[int, list[np.ndarray]] = {i: [] for i in range(len(pending))}
        crop_rects = [
            compute_steady_crop_rect(c["union_box"], c["ref_w"], c["ref_h"], actual_w, actual_h) for c in pending
        ]
        target_sizes = [compute_even_resize(x2 - x1, y2 - y1, max_dim=max_dim) for (x1, y1, x2, y2) in crop_rects]

        # Build fast lookup: frame_idx -> list of pending clip indices, plus end_frame -> flush
        frame_to_clips: dict[int, list[int]] = {}
        end_frame_to_clips: dict[int, list[int]] = {}
        for i, c in enumerate(pending):
            for fidx in range(max(0, c["start_frame"]), c["end_frame"] + 1):
                frame_to_clips.setdefault(fidx, []).append(i)
            end_frame_to_clips.setdefault(c["end_frame"], []).append(i)

        def _flush_clip(i: int) -> None:
            nonlocal clips_ok, clips_err
            frames = buffers.pop(i, [])
            if not frames:
                return
            if len(frames) < 40:
                clips_err += 1
                return
            c = pending[i]
            out_path = Path(c["out_path"])
            ok = write_frames_h264(frames, out_path, fps=min(fps, 30.0) if fps > 35 else fps, crf=22)
            if ok:
                clips_ok += 1
                records.append({
                    "clip_name": c["clip_name"],
                    "yt_id": yt_id,
                    "seq_id": c["seq_id"],
                    "part_idx": c["part_idx"],
                    "root_class": c["root_class"],
                    "gait_state": c["gait_state"],
                    "gait_pat": c["gait_pat"],
                    "cam_view": c["cam_view"],
                    "n_frames": len(frames),
                    "fps": round(fps, 2),
                    "out_path": str(out_path.relative_to(ROOT_DIR)),
                })
            else:
                clips_err += 1

        frame_idx = 0
        stop_at = max_needed_frame + 1
        while frame_idx <= stop_at:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            targets = frame_to_clips.get(frame_idx)
            if targets:
                for i in targets:
                    x1, y1, x2, y2 = crop_rects[i]
                    tw, th = target_sizes[i]
                    crop = frame[y1:y2, x1:x2]
                    if crop.shape[1] != tw or crop.shape[0] != th:
                        crop = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
                    buffers[i].append(crop)
            done_clips = end_frame_to_clips.get(frame_idx)
            if done_clips:
                for i in done_clips:
                    _flush_clip(i)
            frame_idx += 1
        cap.release()

        # Flush any clips whose end_frame exceeded video length
        for i in list(buffers.keys()):
            _flush_clip(i)

        return {
            "yt_id": yt_id,
            "status": "ok" if clips_ok > 0 else "no_valid_clips",
            "clips_ok": clips_ok,
            "clips_err": clips_err,
            "records": records,
        }
    except Exception as exc:
        return {
            "yt_id": yt_id,
            "status": f"slice_error: {str(exc)[:180]}",
            "clips_ok": clips_ok,
            "clips_err": len(pending) - clips_ok,
            "records": records,
        }
    finally:
        # Always delete the raw downloaded YouTube file immediately to protect disk space
        for stale in cache_dir.glob(f"{yt_id}.*"):
            stale.unlink(missing_ok=True)


def run_gavd_ingestion(
    workers: int = 4,
    max_videos: int | None = None,
    min_frames: int = 45,
    include_nonclinical: bool = False,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Download and slice all clinically valid GAVD clips into `gait dataset/`."""
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    by_yt_id = build_gavd_sequence_plan(min_frames=min_frames, include_nonclinical=include_nonclinical)

    status_map: dict[str, dict[str, Any]] = {}
    if GAVD_STATUS_JSON.exists():
        try:
            status_map = json.loads(GAVD_STATUS_JSON.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status_map = {}

    existing_records: list[dict[str, Any]] = []
    if GAVD_MANIFEST_CSV.exists():
        with open(GAVD_MANIFEST_CSV, encoding="utf-8") as f:
            existing_records = list(csv.DictReader(f))

    # Determine which YouTube IDs still need processing
    todo_items: list[tuple[str, list[dict[str, Any]]]] = []
    for yt_id, clips in by_yt_id.items():
        all_exist = all(Path(c["out_path"]).exists() for c in clips)
        if all_exist:
            continue
        prev = status_map.get(yt_id, {})
        prev_status = prev.get("status", "")
        if not retry_failed and prev_status.startswith(("download_error", "frame_mismatch")):
            continue
        todo_items.append((yt_id, clips))

    if max_videos is not None:
        todo_items = todo_items[:max_videos]

    print(
        f"\nGAVD Ingestion Queue: {len(todo_items)} YouTube videos to process "
        f"(cache dir: {DEFAULT_YT_CACHE_DIR}, workers: {workers})..."
    )

    new_records: list[dict[str, Any]] = []
    ok_videos = 0
    err_videos = 0
    total_clips_ok = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(download_and_slice_youtube_video, yt_id, clips, DEFAULT_YT_CACHE_DIR): yt_id
            for yt_id, clips in todo_items
        }
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            yt_id = res["yt_id"]
            status_map[yt_id] = {
                "status": res["status"],
                "clips_ok": res["clips_ok"],
                "clips_err": res["clips_err"],
            }
            if res["clips_ok"] > 0:
                ok_videos += 1
                total_clips_ok += res["clips_ok"]
                new_records.extend(res["records"])
            elif res["status"] != "cached":
                err_videos += 1

            # Checkpoint progress every 10 videos
            if idx % 10 == 0 or idx == len(todo_items):
                GAVD_STATUS_JSON.write_text(json.dumps(status_map, indent=2), encoding="utf-8")
                all_recs = _merge_records(existing_records, new_records)
                _save_manifest(all_recs)
                elapsed = time.time() - t0
                print(
                    f"  [{idx}/{len(todo_items)}] videos ok={ok_videos}, skipped/err={err_videos}, "
                    f"new clips={total_clips_ok} ({elapsed:.1f}s)",
                    flush=True,
                )

    all_recs = _merge_records(existing_records, new_records)
    _save_manifest(all_recs)
    GAVD_STATUS_JSON.write_text(json.dumps(status_map, indent=2), encoding="utf-8")

    # Clean up empty cache dir
    if DEFAULT_YT_CACHE_DIR.exists():
        try:
            if not any(DEFAULT_YT_CACHE_DIR.iterdir()):
                DEFAULT_YT_CACHE_DIR.rmdir()
        except OSError:
            pass

    print(
        f"\nGAVD Ingestion Complete in {(time.time() - t0)/60:.2f} min: "
        f"{total_clips_ok} new clips saved ({len(all_recs)} total GAVD clips in manifest)."
    )
    return {
        "new_clips": total_clips_ok,
        "total_gavd_clips": len(all_recs),
        "videos_ok": ok_videos,
        "videos_err": err_videos,
    }


def _merge_records(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {r["clip_name"]: r for r in existing if r.get("clip_name")}
    for r in new:
        by_name[r["clip_name"]] = r
    return list(by_name.values())


def _save_manifest(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    fieldnames = [
        "clip_name",
        "yt_id",
        "seq_id",
        "part_idx",
        "root_class",
        "gait_state",
        "gait_pat",
        "cam_view",
        "n_frames",
        "fps",
        "out_path",
    ]
    with open(GAVD_MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and slice GAVD clinical gait videos from YouTube")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download/slice workers")
    parser.add_argument("--max-videos", type=int, default=None, help="Limit number of YouTube videos (for testing)")
    parser.add_argument("--min-frames", type=int, default=45, help="Minimum frames per sequence")
    parser.add_argument("--include-nonclinical", action="store_true", help="Include exercise/style/pregnant categories")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously failed YouTube IDs")
    args = parser.parse_args()
    run_gavd_ingestion(
        workers=args.workers,
        max_videos=args.max_videos,
        min_frames=args.min_frames,
        include_nonclinical=args.include_nonclinical,
        retry_failed=args.retry_failed,
    )

