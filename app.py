from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from detector import CameraHealthMonitor, TrafficLightAnalyzer, VideoTrafficMonitor

BASE_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BASE_DIR / "videos"
PROCESSED_DIR = BASE_DIR / "processed"
PHOTOS_OUTPUT_DIR = PROCESSED_DIR / "photos"
DEBUG_OUTPUT_DIR = BASE_DIR / "debug_output"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PHOTOS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Traffic Light & Camera Health Monitor", version="1.1.0")

executor = ThreadPoolExecutor(max_workers=2)
jobs_lock = threading.Lock()
analysis_jobs: Dict[str, Dict[str, Any]] = {}
yolo_cache: Dict[str, Any] = {}
yolo_lock = threading.Lock()
yolo_infer_lock = threading.Lock()


def _safe_filename(name: str) -> str:
    return Path(name).name


def _get_yolo_model(model_path: str) -> Any:
    from ultralytics import YOLO

    with yolo_lock:
        if model_path not in yolo_cache:
            yolo_cache[model_path] = YOLO(model_path)
        return yolo_cache[model_path]


def _available_models() -> List[str]:
    models: List[str] = []
    if (BASE_DIR / "best_segment.pt").exists():
        models.append("best_segment.pt")
    if (BASE_DIR / "yolo11n.pt").exists() or not models:
        models.append("yolo11n.pt")
    elif "yolo11n.pt" not in models:
        models.append("yolo11n.pt")
    return models


def _format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "00:00"
    total_sec = int(round(seconds))
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _read_video_metadata(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "filename": video_path.name,
            "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
            "duration_sec": 0.0,
            "duration_formatted": "00:00",
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "frame_count": 0,
        }
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        duration_sec = frame_count / fps if fps > 0 else 0.0
        return {
            "filename": video_path.name,
            "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
            "duration_sec": round(duration_sec, 2),
            "duration_formatted": _format_duration(duration_sec),
            "fps": round(fps, 1),
            "width": width,
            "height": height,
            "frame_count": frame_count,
        }
    finally:
        cap.release()


def _list_video_files() -> List[Path]:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        p
        for p in VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def _resolve_stride_and_sampling(total_frames: int, speed_mode: str) -> Tuple[int, bool]:
    if speed_mode == "exact":
        return 1, False
    if speed_mode == "balanced":
        stride = max(1, min(10, total_frames // 600)) if total_frames > 600 else 1
        return stride, stride > 1
    # "fast" mode: target ~180 analyzed keyframes for rapid turnaround on long videos
    if total_frames > 250:
        stride = max(1, total_frames // 180)
        return stride, True
    return 1, False


def _run_video_job(
    job_id: str,
    video_path: Path,
    output_path: Path,
    model_path: str,
    off_threshold: int,
    debug: bool,
    use_ground_truth: bool,
    speed_mode: str,
) -> None:
    try:
        with jobs_lock:
            analysis_jobs[job_id]["status"] = "running"

        meta = _read_video_metadata(video_path)
        total_est = meta["frame_count"]
        frame_stride, subsample_output = _resolve_stride_and_sampling(total_est, speed_mode)

        gt_bboxes: Optional[Dict[int, List[List[int]]]] = None
        if use_ground_truth:
            gt_candidate = video_path.with_suffix(".json")
            if not gt_candidate.exists():
                gt_candidate = BASE_DIR / "ground_truth.json"
            if gt_candidate.exists():
                with open(gt_candidate, "r", encoding="utf-8") as f:
                    raw_gt = json.load(f)
                frames_dict = raw_gt.get("frames", raw_gt)
                if isinstance(frames_dict, dict):
                    gt_bboxes = {int(k): v for k, v in frames_dict.items() if str(k).isdigit()}
                    frame_stride, subsample_output = 1, False

        resolved_model = str(BASE_DIR / model_path) if (BASE_DIR / model_path).exists() else model_path
        job_debug_dir = DEBUG_OUTPUT_DIR / job_id

        monitor = VideoTrafficMonitor(
            model_path=resolved_model,
            off_threshold_frames=off_threshold,
            debug=True,
            debug_dir=str(job_debug_dir),
        )

        def on_progress(done_frames: int, total_frames: int) -> None:
            pct = min(96, int((done_frames / max(1, total_frames)) * 96)) if total_frames > 0 else 50
            with jobs_lock:
                analysis_jobs[job_id]["processed_frames"] = done_frames
                analysis_jobs[job_id]["total_frames"] = total_frames
                analysis_jobs[job_id]["progress"] = pct

        report = monitor.process_video(
            video_path=str(video_path),
            output_path=str(output_path),
            ground_truth_bboxes=gt_bboxes,
            progress_callback=on_progress,
            frame_stride=frame_stride,
            subsample_output=subsample_output,
            imgsz=960,
            transcode_h264=True,
        )

        debug_images: List[str] = []
        if job_debug_dir.exists():
            debug_images = sorted(
                [p.name for p in job_debug_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
            )

        with jobs_lock:
            analysis_jobs[job_id].update(
                {
                    "status": "completed",
                    "progress": 100,
                    "processed_frames": report["total_frames"],
                    "total_frames": report["total_frames"],
                    "frame_stride": frame_stride,
                    "report": report,
                    "debug_images": debug_images,
                    "finished_at": time.time(),
                }
            )
    except Exception as exc:
        with jobs_lock:
            analysis_jobs[job_id].update(
                {
                    "status": "failed",
                    "error": str(exc),
                    "finished_at": time.time(),
                }
            )


@app.get("/api/videos")
def get_videos() -> JSONResponse:
    files = _list_video_files()
    items = [_read_video_metadata(p) for p in files]
    latest_jobs: Dict[str, Dict[str, Any]] = {}
    with jobs_lock:
        for job in analysis_jobs.values():
            fname = job.get("filename")
            if not fname:
                continue
            prev = latest_jobs.get(fname)
            if prev is None or job.get("created_at", 0.0) >= prev.get("created_at", 0.0):
                latest_jobs[fname] = dict(job)
    return JSONResponse(
        {
            "videos": items,
            "models": _available_models(),
            "videos_dir": str(VIDEOS_DIR),
            "latest_jobs": latest_jobs,
        }
    )


@app.get("/api/videos/{filename}/thumbnail")
def get_video_thumbnail(filename: str) -> Response:
    safe_name = _safe_filename(filename)
    video_path = VIDEOS_DIR / safe_name
    if not video_path.exists() or not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")

    cap = cv2.VideoCapture(str(video_path))
    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            placeholder = np.zeros((180, 320, 3), dtype=np.uint8)
            cv2.putText(placeholder, "No preview", (85, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
            ok, buf = cv2.imencode(".jpg", placeholder)
        else:
            h, w = frame.shape[:2]
            thumb_w = 400
            thumb_h = max(1, int(h * (thumb_w / max(1, w))))
            resized = cv2.resize(frame, (thumb_w, thumb_h))
            ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode thumbnail")
        return Response(content=buf.tobytes(), media_type="image/jpeg")
    finally:
        cap.release()


@app.post("/api/videos/upload")
async def upload_video(files: List[UploadFile] = File(...)) -> JSONResponse:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    uploaded: List[str] = []
    for file in files:
        if not file.filename:
            continue
        safe_name = _safe_filename(file.filename)
        if Path(safe_name).suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format for '{safe_name}'. Allowed: {', '.join(sorted(VIDEO_EXTENSIONS))}",
            )
        dest = VIDEOS_DIR / safe_name
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        uploaded.append(safe_name)
    return JSONResponse({"uploaded": uploaded})


@app.post("/api/videos/{filename}/analyze")
def start_analysis(
    filename: str,
    model_path: str = Form("best_segment.pt"),
    off_threshold: int = Form(45),
    debug: bool = Form(True),
    use_ground_truth: bool = Form(False),
    speed_mode: str = Form("fast"),
) -> JSONResponse:
    safe_name = _safe_filename(filename)
    video_path = VIDEOS_DIR / safe_name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found in ./videos")

    job_id = uuid.uuid4().hex[:12]
    # Use strictly ASCII URL-safe output video filename
    output_filename = f"analyzed_{job_id}.mp4"
    output_path = PROCESSED_DIR / output_filename

    with jobs_lock:
        analysis_jobs[job_id] = {
            "job_id": job_id,
            "filename": safe_name,
            "output_filename": output_filename,
            "status": "queued",
            "progress": 0,
            "processed_frames": 0,
            "total_frames": 0,
            "frame_stride": 1,
            "report": None,
            "debug_images": [],
            "error": None,
            "created_at": time.time(),
        }

    executor.submit(
        _run_video_job,
        job_id,
        video_path,
        output_path,
        model_path,
        off_threshold,
        debug,
        use_ground_truth,
        speed_mode,
    )
    return JSONResponse({"job_id": job_id, "status": "queued"})


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> JSONResponse:
    with jobs_lock:
        job = analysis_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse(job)


@app.get("/api/jobs/{job_id}/video")
def get_processed_video(job_id: str) -> FileResponse:
    """Serve H.264 MP4 processed video for native HTML5 <video> playback with byte-range seeking."""
    with jobs_lock:
        job = analysis_jobs.get(job_id)
        if not job or job["status"] != "completed":
            raise HTTPException(status_code=404, detail="Processed video not ready")
        out_path = PROCESSED_DIR / job["output_filename"]
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Output file missing")
    return FileResponse(str(out_path), media_type="video/mp4")


@app.get("/api/jobs/{job_id}/download")
def download_processed_video(job_id: str) -> FileResponse:
    with jobs_lock:
        job = analysis_jobs.get(job_id)
        if not job or job["status"] != "completed":
            raise HTTPException(status_code=404, detail="Processed video not ready")
        out_path = PROCESSED_DIR / job["output_filename"]
        download_name = f"{Path(job['filename']).stem}_analyzed.mp4"
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Output file missing")
    return FileResponse(str(out_path), filename=download_name, media_type="video/mp4")


@app.get("/api/debug/{job_id}/{image_name}")
def get_debug_image(job_id: str, image_name: str) -> FileResponse:
    safe_job = _safe_filename(job_id)
    safe_img = _safe_filename(image_name)
    img_path = DEBUG_OUTPUT_DIR / safe_job / safe_img
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Debug image not found")
    return FileResponse(str(img_path), media_type="image/png")


def _process_photos_batch(
    photo_items: List[Tuple[str, bytes]],
    ref_bytes: Optional[bytes],
    use_first_as_reference: bool,
    model_path: str,
) -> Dict[str, Any]:
    resolved_model = str(BASE_DIR / model_path) if (BASE_DIR / model_path).exists() else model_path
    model = _get_yolo_model(resolved_model)
    names = getattr(model, "names", {})
    infer_classes = [9] if isinstance(names, dict) and 9 in names and len(names) > 10 else None

    analyzer = TrafficLightAnalyzer()
    cam_monitor = CameraHealthMonitor(calibration_frames=1, debug=False)

    decoded_ref: Optional[np.ndarray] = None
    if ref_bytes:
        ref_arr = np.frombuffer(ref_bytes, dtype=np.uint8)
        decoded_ref = cv2.imdecode(ref_arr, cv2.IMREAD_COLOR)
        if decoded_ref is None:
            raise ValueError("Не удалось декодировать эталонное фото.")
        cam_monitor.set_reference_frame(decoded_ref)

    batch_id = uuid.uuid4().hex[:10]
    photo_debug_dir = DEBUG_OUTPUT_DIR / f"photos_{batch_id}"
    photo_debug_dir.mkdir(parents=True, exist_ok=True)
    results_payload: List[Dict[str, Any]] = []

    for idx, (safe_name, raw_bytes) in enumerate(photo_items):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Не удалось прочитать изображение '{safe_name}'.")

        if decoded_ref is None and not use_first_as_reference:
            cam_monitor.reset()

        cam_res = cam_monitor.check_frame(frame, frame_idx=idx)
        annotated = frame.copy()

        fh, fw = frame.shape[:2]
        infer_size = min(960, max(640, ((max(fw, fh) + 31) // 32) * 32))
        infer_kwargs: Dict[str, Any] = {"verbose": False, "imgsz": infer_size, "conf": 0.48}
        if infer_classes is not None:
            infer_kwargs["classes"] = infer_classes

        with yolo_infer_lock:
            yolo_res = model(frame, **infer_kwargs)[0]

        detected_lights: List[Dict[str, Any]] = []
        if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
            boxes = yolo_res.boxes.xyxy.cpu().numpy()
            confs = yolo_res.boxes.conf.cpu().numpy() if yolo_res.boxes.conf is not None else []
            masks_data = (
                yolo_res.masks.data.cpu().numpy()
                if getattr(yolo_res, "masks", None) is not None and yolo_res.masks is not None
                else None
            )

            for b_idx, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box[:4])
                conf = float(confs[b_idx]) if b_idx < len(confs) else 0.0
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(fw, x2), min(fh, y2)
                if (cx2 - cx1) < 10 or (cy2 - cy1) < 16:
                    continue
                crop = frame[cy1:cy2, cx1:cx2]

                crop_mask = None
                if masks_data is not None and b_idx < len(masks_data):
                    full_mask = (
                        cv2.resize(
                            masks_data[b_idx].astype(np.float32),
                            (fw, fh),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        >= 0.5
                    ).astype(np.uint8) * 255
                    crop_mask = full_mask[cy1:cy2, cx1:cx2]

                state, _, counts = analyzer.analyze_crop(crop, seg_mask=crop_mask)
                is_tilted = bool(counts.get("tilted", False))
                is_tilt_warn = bool(counts.get("tilt_warn", False))
                is_obscured = bool(counts.get("obscured_fault", False))
                dmg_tag = counts.get("damage_tag") or "TILTED"
                is_fault = state in ("OFF", "CONFLICT") or is_tilted or is_obscured
                is_turned = state == "TURNED_AWAY"

                if is_fault:
                    col = (0, 0, 255)
                elif is_turned or is_tilt_warn:
                    col = (0, 165, 255)
                else:
                    col = (0, 220, 80)

                if is_obscured:
                    disp_state = f"BROKEN (OBSCURED, {state})"
                elif is_tilted:
                    disp_state = f"BROKEN ({dmg_tag} {counts.get('tilt_deg', 0):.0f}deg, {state})"
                elif is_tilt_warn:
                    disp_state = f"{state} (TILTED {counts.get('tilt_deg', 0):.0f}deg)"
                else:
                    disp_state = state

                vis_scale = max(1.0, fw / 1280.0)
                box_thick = max(2, int(round(2 * vis_scale)))
                font_scale = 0.58 * vis_scale
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), col, box_thick)
                cv2.putText(
                    annotated,
                    f"TL#{len(detected_lights) + 1}: {disp_state} ({conf:.2f})",
                    (cx1, max(int(26 * vis_scale), cy1 - int(8 * vis_scale))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    col,
                    box_thick,
                )

                detected_lights.append(
                    {
                        "id": len(detected_lights) + 1,
                        "bbox": [cx1, cy1, cx2, cy2],
                        "state": state,
                        "display_state": disp_state,
                        "tilted": is_tilted or is_tilt_warn,
                        "tilt_warn": is_tilt_warn,
                        "turned_away": is_turned,
                        "confidence": round(conf, 3),
                        "is_fault": is_fault,
                        "hsv_counts": counts,
                    }
                )

        hud_col = (0, 220, 100) if cam_res.status == "OK" else (0, 60, 255)
        hud_scale = max(1.0, fw / 1280.0)
        hx2 = min(fw - 10, int(540 * hud_scale))
        hy2 = min(fh - 10, int(86 * hud_scale))
        h_thick = max(2, int(round(2 * hud_scale)))
        cv2.rectangle(annotated, (10, 10), (hx2, hy2), (18, 22, 28), -1)
        cv2.rectangle(annotated, (10, 10), (hx2, hy2), hud_col, h_thick)
        cv2.putText(
            annotated,
            f"CAMERA: {cam_res.status}",
            (int(22 * hud_scale), int(38 * hud_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7 * hud_scale,
            hud_col,
            h_thick,
        )
        cv2.putText(
            annotated,
            f"Roll: {cam_res.angle_deg:+.1f} deg | Shift: {cam_res.shift_px:.1f} px | Mean: {cam_res.mean_brightness:.0f}",
            (int(22 * hud_scale), int(68 * hud_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48 * hud_scale,
            (235, 235, 235),
            max(1, int(round(hud_scale))),
        )

        out_name = f"{batch_id}_{idx:03d}.jpg"
        out_file = PHOTOS_OUTPUT_DIR / out_name
        ok_enc, jpg_buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok_enc:
            raise RuntimeError(f"Failed to encode annotated image for '{safe_name}'")
        jpg_bytes = jpg_buf.tobytes()
        out_file.write_bytes(jpg_bytes)
        (photo_debug_dir / out_name).write_bytes(jpg_bytes)

        results_payload.append(
            {
                "filename": safe_name,
                "annotated_url": f"/api/photos/{out_name}",
                "camera_status": cam_res.status,
                "camera_ok": cam_res.status == "OK",
                "camera_details": cam_res.to_details_dict(),
                "traffic_lights": detected_lights,
            }
        )

    (photo_debug_dir / "report.json").write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"batch_id": batch_id, "results": results_payload}


@app.post("/api/analyze-photos")
async def analyze_photos(
    photos: List[UploadFile] = File(...),
    reference_photo: Optional[UploadFile] = File(None),
    use_first_as_reference: bool = Form(False),
    model_path: str = Form("best_segment.pt"),
) -> JSONResponse:
    """
    Dedicated endpoint for camera photo verification:
    reads uploaded files asynchronously and runs inference in a worker thread
    so the server event loop stays completely responsive.
    """
    if not photos:
        return JSONResponse({"detail": "Выберите хотя бы одну фотографию."}, status_code=400)

    photo_items: List[Tuple[str, bytes]] = []
    for idx, photo in enumerate(photos):
        safe_name = _safe_filename(photo.filename or f"photo_{idx}.png")
        if Path(safe_name).suffix.lower() not in IMAGE_EXTENSIONS:
            return JSONResponse(
                {"detail": f"Неподдерживаемый формат '{safe_name}'. Разрешены: {', '.join(sorted(IMAGE_EXTENSIONS))}"},
                status_code=400,
            )
        raw_bytes = await photo.read()
        if raw_bytes:
            photo_items.append((safe_name, raw_bytes))

    if not photo_items:
        return JSONResponse({"detail": "Загруженные файлы пустые."}, status_code=400)

    ref_bytes: Optional[bytes] = None
    if reference_photo is not None and reference_photo.filename:
        ref_bytes = await reference_photo.read()

    try:
        payload = await run_in_threadpool(
            _process_photos_batch,
            photo_items,
            ref_bytes,
            use_first_as_reference,
            model_path,
        )
        return JSONResponse(payload)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": f"Ошибка анализа фото: {exc}"}, status_code=500)


@app.get("/api/photos/{filename}")
def get_annotated_photo(filename: str) -> FileResponse:
    safe_name = _safe_filename(filename)
    file_path = PHOTOS_OUTPUT_DIR / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Photo not found")
    return FileResponse(str(file_path), media_type="image/jpeg")


HTML_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Мониторинг светофоров и здоровья камер</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131b31;
      --panel-2: #192340;
      --border: #27355d;
      --text: #eef2ff;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top left, #152142 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    .container { max-width: 1380px; margin: 0 auto; padding: 24px; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 22px;
    }
    .title-block h1 { margin: 0 0 4px 0; font-size: 1.55rem; font-weight: 700; }
    .title-block p { margin: 0; color: var(--muted); font-size: 0.92rem; }
    .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .btn {
      display: inline-flex; align-items: center; gap: 8px; padding: 10px 16px;
      border-radius: 10px; border: 1px solid transparent; font-weight: 600;
      font-size: 0.9rem; cursor: pointer; transition: 0.15s ease; text-decoration: none;
    }
    .btn-primary { background: var(--accent); color: #fff; }
    .btn-primary:hover { background: var(--accent-hover); }
    .btn-secondary { background: var(--panel-2); color: var(--text); border-color: var(--border); }
    .btn-secondary:hover { border-color: var(--accent); }
    .btn-photo { background: linear-gradient(135deg, #0ea5e9, #6366f1); color: #fff; }
    .btn-photo:hover { filter: brightness(1.08); }
    .btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .settings-bar {
      display: flex; flex-wrap: wrap; align-items: center; gap: 16px;
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 12px 16px; margin-bottom: 20px; font-size: 0.88rem;
    }
    .settings-bar label { display: inline-flex; align-items: center; gap: 8px; color: var(--muted); }
    .settings-bar select, .settings-bar input[type="number"] {
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 10px; font-size: 0.88rem;
    }
    .main-grid { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr); gap: 22px; align-items: start; }
    @media (max-width: 1024px) { .main-grid { grid-template-columns: minmax(0, 1fr); } }
    .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 18px; min-width: 0; overflow: hidden; }
    .panel-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
    .panel-header h2 { margin: 0; font-size: 1.08rem; }
    .badge {
      font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
      background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
    }
    .cards-scroll-container {
      max-height: calc(100vh - 290px); min-height: 260px; overflow-y: auto; padding-right: 6px;
    }
    .cards-scroll-container::-webkit-scrollbar { width: 8px; }
    .cards-scroll-container::-webkit-scrollbar-track { background: var(--bg); border-radius: 8px; }
    .cards-scroll-container::-webkit-scrollbar-thumb { background: var(--border); border-radius: 8px; }
    .cards-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; }
    .card {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px;
      overflow: hidden; display: flex; flex-direction: column; cursor: pointer;
      transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .card:hover { transform: translateY(-2px); border-color: var(--accent); }
    .card.selected { border-color: #38bdf8; box-shadow: 0 0 0 1px #38bdf8; }
    .card-thumb-wrap { position: relative; width: 100%; }
    .card-thumb { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; background: #050814; display: block; }
    .card-status-chip {
      position: absolute; top: 8px; right: 8px; padding: 3px 8px; border-radius: 999px;
      font-size: 0.72rem; font-weight: 700; background: rgba(11, 16, 32, 0.86);
      border: 1px solid var(--border); color: var(--text); backdrop-filter: blur(4px);
    }
    .card-status-chip.done { border-color: var(--ok); color: #6ee7b7; }
    .card-status-chip.run { border-color: #38bdf8; color: #7dd3fc; }
    .card-status-chip.queue { border-color: var(--warn); color: #fcd34d; }
    .card-status-chip.fail { border-color: var(--danger); color: #fca5a5; }
    .card-body { padding: 12px 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
    .card-title { font-weight: 600; font-size: 0.92rem; word-break: break-word; }
    .card-meta { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); }
    .card-actions { display: flex; gap: 6px; margin-top: auto; }
    .queue-banner {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; padding: 10px 12px; margin-bottom: 12px; border-radius: 10px;
      background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(56, 189, 248, 0.35);
      font-size: 0.84rem;
    }
    .empty-state {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      text-align: center; padding: 56px 24px; border: 2px dashed var(--border);
      border-radius: 14px; color: var(--muted);
    }
    .empty-state .icon { font-size: 2.6rem; margin-bottom: 10px; }
    .empty-state h3 { margin: 0 0 6px 0; color: var(--text); }
    .empty-state p { margin: 0 0 16px 0; max-width: 420px; line-height: 1.45; }
    .progress-wrap {
      background: var(--bg); border-radius: 999px; height: 10px; overflow: hidden;
      margin: 10px 0; border: 1px solid var(--border);
    }
    .progress-bar {
      height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), #38bdf8);
      transition: width 0.2s ease;
    }
    .video-player-box {
      width: 100%; max-width: 100%; border-radius: 12px; border: 1px solid var(--border);
      background: #050814; overflow: hidden; margin: 12px 0;
    }
    .video-player-box video {
      width: 100%; max-width: 100%; height: auto; max-height: 460px;
      object-fit: contain; display: block;
    }
    .incident-list { display: flex; flex-direction: column; gap: 8px; max-height: 280px; overflow-y: auto; margin-top: 8px; }
    .incident-item {
      padding: 10px 12px; border-radius: 10px; background: var(--panel-2);
      border-left: 4px solid var(--danger); font-size: 0.86rem;
    }
    .incident-item.camera { border-left-color: var(--warn); }
    .incident-item.ok { border-left-color: var(--ok); }
    .stats-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px; }
    .stat-card {
      background: var(--panel-2); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px; text-align: center;
    }
    .stat-val { font-size: 1.35rem; font-weight: 700; }
    .stat-lbl { font-size: 0.76rem; color: var(--muted); }
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(3, 7, 18, 0.78); backdrop-filter: blur(4px);
      display: none; align-items: center; justify-content: center; padding: 20px; z-index: 50;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      background: var(--panel); border: 1px solid var(--border); border-radius: 18px;
      width: 100%; max-width: 980px; max-height: 90vh; display: flex; flex-direction: column; overflow: hidden;
    }
    .modal-head {
      display: flex; align-items: center; justify-content: space-between;
      padding: 16px 20px; border-bottom: 1px solid var(--border);
    }
    .modal-head h3 { margin: 0; font-size: 1.15rem; }
    .modal-body { padding: 18px 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px; }
    .photo-form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 720px) { .photo-form-grid { grid-template-columns: 1fr; } }
    .drop-field {
      background: var(--panel-2); border: 1px dashed var(--border);
      border-radius: 12px; padding: 14px; font-size: 0.88rem;
    }
    .drop-field strong { display: block; margin-bottom: 6px; }
    .photo-results-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }
    .photo-result-card {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    }
    .photo-result-card img { width: 100%; display: block; background: #050814; cursor: zoom-in; transition: opacity 0.15s ease; }
    .photo-result-card img:hover { opacity: 0.92; }
    .photo-result-info { padding: 12px; font-size: 0.85rem; }
    .tag { display: inline-block; padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 0.76rem; }
    .tag-ok { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
    .tag-warn { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
    .tag-bad { background: rgba(239, 68, 68, 0.18); color: #f87171; }
    /* Fullscreen Zoomable Image Lightbox */
    .lightbox-backdrop {
      position: fixed; inset: 0; background: rgba(2, 6, 16, 0.92); backdrop-filter: blur(6px);
      display: none; flex-direction: column; z-index: 120; user-select: none;
    }
    .lightbox-backdrop.open { display: flex; }
    .lightbox-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 12px 18px; background: rgba(19, 27, 49, 0.95); border-bottom: 1px solid var(--border);
    }
    .lightbox-title { font-size: 0.92rem; font-weight: 600; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .lightbox-controls { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
    .lightbox-stage {
      flex: 1; position: relative; overflow: hidden; display: flex; align-items: center; justify-content: center;
      cursor: grab;
    }
    .lightbox-stage.dragging { cursor: grabbing; }
    .lightbox-stage img {
      max-width: 92vw; max-height: 84vh; transform-origin: center center;
      transition: transform 0.06s ease-out; pointer-events: none; border-radius: 6px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="title-block">
        <h1>🚦 Мониторинг светофоров и дефектов камер</h1>
        <p>Отслеживание папки <code>./videos</code>, авто-анализ и проверка фото с камер</p>
      </div>
      <div class="toolbar">
        <input id="videoUploadInput" type="file" accept=".mp4,.avi,.mov,.mkv" multiple hidden />
        <button class="btn btn-primary" onclick="document.getElementById('videoUploadInput').click()">
          📤 Загрузить видео
        </button>
        <button class="btn btn-photo" onclick="openPhotoModal()">
          📷 Проверить фото с камер
        </button>
        <button class="btn btn-secondary" onclick="refreshVideos()">
          🔄 Обновить
        </button>
      </div>
    </header>

    <div class="settings-bar">
      <label>
        Модель YOLO:
        <select id="modelSelect"></select>
      </label>
      <label>
        Скорость видео:
        <select id="speedModeSelect">
          <option value="fast" selected>Быстрый (~20с на длинные видео)</option>
          <option value="balanced">Сбалансированный</option>
          <option value="exact">Точный (каждый кадр)</option>
        </select>
      </label>
      <label>
        Порог OFF (кадров):
        <input id="offThresholdInput" type="number" min="5" max="600" value="45" style="width: 72px;" />
      </label>
      <label>
        <input id="autoAnalyzeCheckbox" type="checkbox" checked />
        Авто-запуск анализа
      </label>
      <label>
        <input id="gtCheckbox" type="checkbox" />
        ground_truth.json
      </label>
    </div>

    <div class="main-grid">
      <div class="panel">
        <div class="panel-header">
          <h2>Видео в папке <code>./videos</code></h2>
          <span class="badge" id="videoCountBadge">0 файлов</span>
        </div>
        <div class="cards-scroll-container" id="videoListContainer"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2>Результаты анализа</h2>
          <span class="badge" id="jobStatusBadge">Ожидание</span>
        </div>
        <div id="activeQueueBanner" class="queue-banner" style="display:none;"></div>
        <div id="resultsContainer">
          <div class="empty-state" style="padding: 40px 18px;">
            <div class="icon">📊</div>
            <h3>Анализ ещё не запущен</h3>
            <p>Добавьте видео в папку <code>./videos</code> или нажмите «Запустить анализ» на карточке.</p>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Modal for Camera Photo Testing -->
  <div class="modal-backdrop" id="photoModalBackdrop">
    <div class="modal">
      <div class="modal-head">
        <h3>📷 Проверка и тестирование фото с камер</h3>
        <button class="btn btn-secondary" onclick="closePhotoModal()">✕ Закрыть</button>
      </div>
      <div class="modal-body">
        <div class="photo-form-grid">
          <div class="drop-field">
            <strong>1. Фотографии с камер (1 или несколько)</strong>
            <input id="testPhotosInput" type="file" accept=".jpg,.jpeg,.png,.bmp,.webp" multiple />
            <p style="margin:8px 0 0 0; color:var(--muted); font-size:0.8rem;">
              Анализ стартует автоматически сразу после выбора файлов или по кнопке ниже.
            </p>
          </div>
          <div class="drop-field">
            <strong>2. Эталонный кадр (опционально)</strong>
            <input id="refPhotoInput" type="file" accept=".jpg,.jpeg,.png,.bmp,.webp" />
            <label style="display:flex; align-items:center; gap:8px; margin-top:10px; color:var(--muted);">
              <input id="useFirstAsRefCheckbox" type="checkbox" />
              Сравнивать все фото с 1-м как с эталоном (для одной камеры)
            </label>
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:12px;">
          <button class="btn btn-photo" id="runPhotoTestBtn" onclick="submitPhotoAnalysis()">
            ▶ Запустить проверку фото
          </button>
          <span id="photoTestStatus" style="color:var(--muted); font-size:0.88rem;"></span>
        </div>
        <div id="photoResultsArea" class="photo-results-grid"></div>
      </div>
    </div>
  </div>

  <!-- Zoomable Lightbox Modal for inspecting snapshots -->
  <div class="lightbox-backdrop" id="lightboxBackdrop">
    <div class="lightbox-bar">
      <div class="lightbox-title" id="lightboxTitle">Просмотр снимка</div>
      <div class="lightbox-controls">
        <button class="btn btn-secondary" onclick="zoomLightbox(-0.35)">➖</button>
        <span class="badge" id="lightboxZoomBadge">100%</span>
        <button class="btn btn-secondary" onclick="zoomLightbox(0.35)">➕</button>
        <button class="btn btn-secondary" onclick="resetLightbox()">100%</button>
        <button class="btn btn-secondary" onclick="closeLightbox()">✕ Закрыть</button>
      </div>
    </div>
    <div class="lightbox-stage" id="lightboxStage">
      <img id="lightboxImg" src="" alt="Zoom preview" />
    </div>
  </div>

  <script>
    let knownSignature = "";
    let latestVideos = [];
    let activeJobId = null;
    let activeJobFile = null;
    let selectedFile = null;
    let isJobRunning = false;
    let jobPollTimer = null;
    const autoQueue = [];
    const jobsByFile = {};

    function escapeHtml(text) {
      const div = document.createElement("div");
      div.innerText = text ?? "";
      return div.innerHTML;
    }

    async function fetchJsonSafe(url, options) {
      const res = await fetch(url, options);
      const rawText = await res.text();
      let data = {};
      try {
        data = rawText ? JSON.parse(rawText) : {};
      } catch (_) {
        data = { detail: rawText || `HTTP ${res.status}` };
      }
      return { res, data };
    }

    function enqueueFile(filename, prioritize = false) {
      const existing = jobsByFile[filename];
      if (existing && (existing.status === "running" || existing.status === "queued")) return;
      if (!autoQueue.includes(filename)) {
        if (prioritize) autoQueue.unshift(filename);
        else autoQueue.push(filename);
      }
    }

    function enqueueAvailableVideos() {
      const autoEnabled = document.getElementById("autoAnalyzeCheckbox").checked;
      if (!autoEnabled || latestVideos.length === 0) return;
      latestVideos.forEach((v) => {
        const job = jobsByFile[v.filename];
        if (!job) {
          enqueueFile(v.filename, false);
        }
      });
      updateCardStatuses();
      updateQueueBanner();
      processNextInQueue();
    }

    async function processNextInQueue() {
      if (isJobRunning || autoQueue.length === 0) {
        updateQueueBanner();
        return;
      }
      const nextName = autoQueue.shift();
      if (!nextName) return;
      await startVideoAnalysis(encodeURIComponent(nextName), true);
    }

    function updateQueueBanner() {
      const banner = document.getElementById("activeQueueBanner");
      if (!isJobRunning && autoQueue.length === 0) {
        banner.style.display = "none";
        return;
      }
      const activeJob = activeJobFile ? jobsByFile[activeJobFile] : null;
      const pct = activeJob ? (activeJob.progress || 0) : 0;
      const fname = activeJobFile || "";
      const queueHint = autoQueue.length > 0 ? ` · в очереди ещё: ${autoQueue.length}` : "";
      const showBtn = selectedFile && selectedFile !== activeJobFile
        ? `<button class="btn btn-secondary" style="padding:4px 10px; font-size:0.78rem;" onclick="viewVideoFile('${encodeURIComponent(fname).replace(/'/g, "%27")}')">Показать прогресс</button>`
        : "";
      banner.innerHTML = `
        <span>⏳ <strong>В работе:</strong> ${escapeHtml(fname)} (${pct}%)${queueHint}</span>
        ${showBtn}
      `;
      banner.style.display = "flex";
    }

    async function refreshVideos() {
      try {
        const { res, data } = await fetchJsonSafe("/api/videos");
        if (!res.ok) return;

        const modelSel = document.getElementById("modelSelect");
        if (modelSel.options.length === 0 && Array.isArray(data.models)) {
          data.models.forEach((m, idx) => {
            const opt = document.createElement("option");
            opt.value = m;
            opt.textContent = m;
            if (idx === 0) opt.selected = true;
            modelSel.appendChild(opt);
          });
        }

        const serverJobs = data.latest_jobs || {};
        Object.keys(serverJobs).forEach((fname) => {
          const sj = serverJobs[fname];
          const local = jobsByFile[fname];
          if (!local || (local.status !== "running" && local.status !== "queued") || sj.status === "completed" || sj.status === "failed") {
            jobsByFile[fname] = sj;
          }
          if ((sj.status === "running" || sj.status === "queued") && !isJobRunning) {
            activeJobId = sj.job_id;
            activeJobFile = fname;
            isJobRunning = true;
            if (jobPollTimer) clearInterval(jobPollTimer);
            jobPollTimer = setInterval(pollActiveJob, 450);
          }
        });

        const videos = data.videos || [];
        latestVideos = videos;
        document.getElementById("videoCountBadge").textContent = `${videos.length} файл(ов)`;

        const sig = JSON.stringify(videos.map((v) => `${v.filename}:${v.size_mb}:${v.frame_count}`));
        if (sig !== knownSignature) {
          knownSignature = sig;
          renderVideoCards(videos);
        } else {
          updateCardStatuses();
        }

        enqueueAvailableVideos();
      } catch (err) {
        console.error("Failed to refresh videos:", err);
      }
    }

    function cardStatusMeta(filename) {
      const job = jobsByFile[filename];
      if (job) {
        if (job.status === "completed") {
          const br = job.report?.traffic_light_breakages?.length || 0;
          const label = br > 0 ? `✅ Готово · ${br} полом.` : "✅ Готово";
          return { cls: "done", chip: label, btn: "👁 Смотреть результат" };
        }
        if (job.status === "running") {
          return { cls: "run", chip: `⚙ ${job.progress || 0}%`, btn: "📊 Смотреть прогресс" };
        }
        if (job.status === "queued") {
          return { cls: "queue", chip: "⏳ В очереди", btn: "📊 Смотреть статус" };
        }
        if (job.status === "failed") {
          return { cls: "fail", chip: "⚠ Ошибка", btn: "🔄 Повторить" };
        }
      }
      if (autoQueue.includes(filename)) {
        const pos = autoQueue.indexOf(filename) + 1;
        return { cls: "queue", chip: `⏳ Очередь #${pos}`, btn: "⚡ Запустить сейчас" };
      }
      return { cls: "", chip: "Новый", btn: "▶ Запустить анализ" };
    }

    function updateCardStatuses() {
      document.querySelectorAll(".card[data-filename]").forEach((card) => {
        const fname = card.getAttribute("data-filename");
        card.classList.toggle("selected", selectedFile === fname);
        const meta = cardStatusMeta(fname);
        const chipEl = card.querySelector(".card-status-chip");
        if (chipEl) {
          chipEl.className = `card-status-chip ${meta.cls}`.trim();
          chipEl.textContent = meta.chip;
        }
        const actionsEl = card.querySelector(".card-actions");
        if (actionsEl) {
          const enc = encodeURIComponent(fname).replace(/'/g, "%27");
          const job = jobsByFile[fname];
          if (job && job.status === "completed") {
            actionsEl.innerHTML = `
              <button class="btn btn-primary" style="flex:1; justify-content:center;"
                onclick="event.stopPropagation(); viewVideoFile('${enc}')">
                ${meta.btn}
              </button>
              <button class="btn btn-secondary" title="Перезапустить анализ" style="padding:8px 10px;"
                onclick="event.stopPropagation(); startOrQueueVideo('${enc}')">
                🔄
              </button>
            `;
          } else {
            actionsEl.innerHTML = `
              <button class="btn btn-primary" style="width:100%; justify-content:center;"
                onclick="event.stopPropagation(); handleCardPrimary('${enc}')">
                ${meta.btn}
              </button>
            `;
          }
        }
      });
    }

    function renderVideoCards(videos) {
      const container = document.getElementById("videoListContainer");
      if (videos.length === 0) {
        container.innerHTML = `
          <div class="empty-state">
            <div class="icon">🎬</div>
            <h3>В папке videos пока нет видео</h3>
            <p>Добавьте файлы (.mp4, .avi, .mov, .mkv) в папку <code>./videos</code> или загрузите их через кнопку сверху.</p>
            <button class="btn btn-primary" onclick="document.getElementById('videoUploadInput').click()">
              📤 Загрузить видео
            </button>
          </div>
        `;
        return;
      }

      const grid = document.createElement("div");
      grid.className = "cards-grid";
      videos.forEach((v) => {
        const card = document.createElement("div");
        card.className = "card" + (selectedFile === v.filename ? " selected" : "");
        card.setAttribute("data-filename", v.filename);
        const encodedName = encodeURIComponent(v.filename).replace(/'/g, "%27");
        card.onclick = () => handleCardPrimary(encodedName);
        card.innerHTML = `
          <div class="card-thumb-wrap">
            <img class="card-thumb" src="/api/videos/${encodedName}/thumbnail?t=${Date.now()}" alt="${escapeHtml(v.filename)}" />
            <span class="card-status-chip">Новый</span>
          </div>
          <div class="card-body">
            <div class="card-title">${escapeHtml(v.filename)}</div>
            <div class="card-meta">
              <span>⏱ ${escapeHtml(v.duration_formatted)}</span>
              <span>${v.width}×${v.height} · ${v.size_mb} MB</span>
            </div>
            <div class="card-actions"></div>
          </div>
        `;
        grid.appendChild(card);
      });
      container.innerHTML = "";
      container.appendChild(grid);
      updateCardStatuses();
    }

    function handleCardPrimary(encodedFilename) {
      const fname = decodeURIComponent(encodedFilename);
      const job = jobsByFile[fname];
      if (job && (job.status === "completed" || job.status === "running" || job.status === "queued")) {
        viewVideoFile(encodedFilename);
        return;
      }
      startOrQueueVideo(encodedFilename);
    }

    function viewVideoFile(encodedFilename) {
      const fname = decodeURIComponent(encodedFilename);
      selectedFile = fname;
      const job = jobsByFile[fname];
      updateCardStatuses();
      updateQueueBanner();
      if (!job) return;
      if (job.status === "completed") {
        renderCompletedJob(job);
      } else if (job.status === "running" || job.status === "queued") {
        renderRunningJob(job);
      } else if (job.status === "failed") {
        document.getElementById("jobStatusBadge").textContent = "Ошибка";
        document.getElementById("resultsContainer").innerHTML = `
          <div class="incident-item"><strong>Ошибка обработки (${escapeHtml(fname)}):</strong> ${escapeHtml(job.error || "Неизвестная ошибка")}</div>
        `;
      }
    }

    function startOrQueueVideo(encodedFilename) {
      const fname = decodeURIComponent(encodedFilename);
      selectedFile = fname;
      if (isJobRunning && activeJobFile !== fname) {
        const idx = autoQueue.indexOf(fname);
        if (idx !== -1) autoQueue.splice(idx, 1);
        delete jobsByFile[fname];
        autoQueue.unshift(fname);
        updateCardStatuses();
        updateQueueBanner();
        const curJob = jobsByFile[selectedFile];
        if (!curJob || curJob.status !== "completed") {
          document.getElementById("jobStatusBadge").textContent = "В очереди";
          document.getElementById("resultsContainer").innerHTML = `
            <div class="incident-item ok">
              <strong>${escapeHtml(fname)}</strong> поставлен следующим в очередь (запустится сразу после завершения <code>${escapeHtml(activeJobFile || "")}</code>).
            </div>
          `;
        }
        return;
      }
      startVideoAnalysis(encodedFilename, false);
    }

    document.getElementById("autoAnalyzeCheckbox").addEventListener("change", (e) => {
      if (e.target.checked) {
        enqueueAvailableVideos();
      } else {
        autoQueue.length = 0;
        updateCardStatuses();
        updateQueueBanner();
      }
    });

    document.getElementById("videoUploadInput").addEventListener("change", async (e) => {
      const files = e.target.files;
      if (!files || files.length === 0) return;
      const fd = new FormData();
      for (const f of files) fd.append("files", f);
      try {
        const { res, data } = await fetchJsonSafe("/api/videos/upload", { method: "POST", body: fd });
        if (!res.ok) {
          alert(data.detail || "Ошибка загрузки видео");
          return;
        }
        await refreshVideos();
        if (Array.isArray(data.uploaded) && data.uploaded.length > 0) {
          // Queue all uploaded files sequentially (put new uploads at front/in order)
          data.uploaded.forEach((fname) => enqueueFile(fname, false));
          if (!selectedFile) selectedFile = data.uploaded[0];
          updateCardStatuses();
          processNextInQueue();
        }
      } catch (err) {
        alert("Ошибка соединения при загрузке видео: " + err.message);
      } finally {
        e.target.value = "";
      }
    });

    async function startVideoAnalysis(encodedFilename, isFromQueue = false) {
      const decodedName = decodeURIComponent(encodedFilename);
      const idxInQ = autoQueue.indexOf(decodedName);
      if (idxInQ !== -1) autoQueue.splice(idxInQ, 1);

      const fd = new FormData();
      fd.append("model_path", document.getElementById("modelSelect").value || "best_segment.pt");
      fd.append("speed_mode", document.getElementById("speedModeSelect").value || "fast");
      fd.append("off_threshold", document.getElementById("offThresholdInput").value || "45");
      fd.append("debug", "true");
      fd.append("use_ground_truth", document.getElementById("gtCheckbox").checked ? "true" : "false");

      try {
        const { res, data } = await fetchJsonSafe(`/api/videos/${encodedFilename}/analyze`, {
          method: "POST",
          body: fd,
        });
        if (!res.ok) {
          jobsByFile[decodedName] = { status: "failed", filename: decodedName, error: data.detail || res.status };
          updateCardStatuses();
          if (!isFromQueue || selectedFile === decodedName || !selectedFile) {
            document.getElementById("jobStatusBadge").textContent = "Ошибка";
            document.getElementById("resultsContainer").innerHTML = `
              <div class="incident-item"><strong>Не удалось запустить анализ:</strong> ${escapeHtml(data.detail || res.status)}</div>
            `;
          }
          processNextInQueue();
          return;
        }

        activeJobId = data.job_id;
        activeJobFile = decodedName;
        isJobRunning = true;
        const initJob = { job_id: data.job_id, status: "queued", progress: 0, processed_frames: 0, total_frames: 0, filename: decodedName };
        jobsByFile[decodedName] = initJob;

        const viewerBusyWithOtherCompleted =
          selectedFile && selectedFile !== decodedName && jobsByFile[selectedFile]?.status === "completed";
        if (!viewerBusyWithOtherCompleted) {
          selectedFile = decodedName;
          renderRunningJob(initJob);
        }

        updateCardStatuses();
        updateQueueBanner();
        if (jobPollTimer) clearInterval(jobPollTimer);
        jobPollTimer = setInterval(pollActiveJob, 450);
      } catch (err) {
        jobsByFile[decodedName] = { status: "failed", filename: decodedName, error: err.message };
        updateCardStatuses();
        if (!isFromQueue || selectedFile === decodedName || !selectedFile) {
          document.getElementById("jobStatusBadge").textContent = "Ошибка";
          document.getElementById("resultsContainer").innerHTML = `
            <div class="incident-item"><strong>Ошибка запуска анализа:</strong> ${escapeHtml(err.message)}</div>
          `;
        }
        processNextInQueue();
      }
    }

    function renderRunningJob(job) {
      document.getElementById("jobStatusBadge").textContent =
        job.status === "running" ? `Обработка ${job.progress}%` : "В очереди";
      document.getElementById("resultsContainer").innerHTML = `
        <div>
          <div style="font-weight:600; margin-bottom:6px;">Анализ: ${escapeHtml(job.filename)}</div>
          <div class="progress-wrap"><div class="progress-bar" style="width:${job.progress || 0}%"></div></div>
          <div style="font-size:0.85rem; color:var(--muted);">
            Кадров пройдено: ${job.processed_frames || 0} / ${job.total_frames || "?"} (${job.progress || 0}%)
          </div>
        </div>
      `;
    }

    async function pollActiveJob() {
      if (!activeJobId) return;
      try {
        const { res, data: job } = await fetchJsonSafe(`/api/jobs/${activeJobId}`);
        if (!res.ok) return;

        jobsByFile[job.filename] = job;
        updateCardStatuses();
        updateQueueBanner();

        if (job.status === "queued" || job.status === "running") {
          if (selectedFile === job.filename) {
            renderRunningJob(job);
          }
        } else if (job.status === "failed") {
          isJobRunning = false;
          activeJobId = null;
          activeJobFile = null;
          clearInterval(jobPollTimer);
          updateCardStatuses();
          updateQueueBanner();
          if (selectedFile === job.filename || !selectedFile) {
            document.getElementById("jobStatusBadge").textContent = "Ошибка";
            document.getElementById("resultsContainer").innerHTML = `
              <div class="incident-item"><strong>Ошибка обработки:</strong> ${escapeHtml(job.error)}</div>
            `;
          }
          processNextInQueue();
        } else if (job.status === "completed") {
          isJobRunning = false;
          activeJobId = null;
          activeJobFile = null;
          clearInterval(jobPollTimer);
          updateCardStatuses();
          updateQueueBanner();
          const viewerBusyWithOtherCompleted =
            selectedFile && selectedFile !== job.filename && jobsByFile[selectedFile]?.status === "completed";
          if (!viewerBusyWithOtherCompleted) {
            selectedFile = job.filename;
            renderCompletedJob(job);
          }
          processNextInQueue();
        }
      } catch (err) {
        console.error("Poll error:", err);
      }
    }

    function renderCompletedJob(job) {
      document.getElementById("jobStatusBadge").textContent = `Готово · ${job.filename}`;
      const report = job.report || {};
      const tlBreakages = report.traffic_light_breakages || [];
      const camIncidents = report.camera_incidents || [];

      const tlHtml = tlBreakages.length === 0
        ? `<div class="incident-item ok">Неисправных светофоров не обнаружено</div>`
        : tlBreakages.map((b) => `
            <div class="incident-item">
              <strong>Светофор ID:${b.track_id}</strong> · с кадра ${b.frame_start}<br/>
              <span style="color:var(--muted);">${escapeHtml(b.reason)} · bbox [${b.bbox.join(", ")}]</span>
            </div>
          `).join("");

      const camHtml = camIncidents.length === 0
        ? `<div class="incident-item ok">Камера работала штатно на всём видео</div>`
        : camIncidents.map((c) => `
            <div class="incident-item camera">
              <strong>${escapeHtml(c.event_type)}</strong> · кадры ${c.frame_start}–${c.frame_end}<br/>
              <span style="color:var(--muted);">${escapeHtml(c.details?.reason || "")}</span>
            </div>
          `).join("");

      const debugHtml = (job.debug_images || []).length > 0
        ? `<div style="margin-top:14px;">
             <strong>Отладочные дашборды (${job.debug_images.length}):</strong>
             <div style="display:flex; gap:8px; overflow-x:auto; padding-top:8px;">
               ${job.debug_images.map((img) => `<a href="/api/debug/${job.job_id}/${encodeURIComponent(img)}" target="_blank"><img src="/api/debug/${job.job_id}/${encodeURIComponent(img)}" style="height:110px; border-radius:8px; border:1px solid var(--border);" /></a>`).join("")}
             </div>
           </div>`
        : "";

      const videoUrl = `/api/jobs/${job.job_id}/video?t=${Date.now()}`;
      document.getElementById("resultsContainer").innerHTML = `
        <div class="stats-row">
          <div class="stat-card">
            <div class="stat-val" style="color:${tlBreakages.length ? 'var(--danger)' : 'var(--ok)'};">${tlBreakages.length}</div>
            <div class="stat-lbl">Поломки светофоров</div>
          </div>
          <div class="stat-card">
            <div class="stat-val" style="color:${camIncidents.length ? 'var(--warn)' : 'var(--ok)'};">${camIncidents.length}</div>
            <div class="stat-lbl">Дефекты камеры</div>
          </div>
          <div class="stat-card">
            <div class="stat-val">${report.total_frames || 0}</div>
            <div class="stat-lbl">Кадров (шаг ${report.frame_stride || 1})</div>
          </div>
        </div>

        <div class="video-player-box">
          <video controls autoplay muted playsinline preload="auto" src="${videoUrl}"></video>
        </div>
        <div style="display:flex; gap:10px; margin-bottom:14px;">
          <a class="btn btn-secondary" href="/api/jobs/${job.job_id}/download">⬇ Скачать обработанное видео (MP4)</a>
        </div>

        <strong>Дефекты светофоров:</strong>
        <div class="incident-list">${tlHtml}</div>

        <div style="margin-top:12px;"><strong>Инциденты камеры:</strong></div>
        <div class="incident-list">${camHtml}</div>
        ${debugHtml}
      `;
    }

    function openPhotoModal() {
      document.getElementById("photoModalBackdrop").classList.add("open");
    }
    function closePhotoModal() {
      document.getElementById("photoModalBackdrop").classList.remove("open");
    }

    document.getElementById("testPhotosInput").addEventListener("change", () => {
      const files = document.getElementById("testPhotosInput").files;
      if (files && files.length > 0) {
        submitPhotoAnalysis();
      }
    });

    async function submitPhotoAnalysis() {
      const photosInput = document.getElementById("testPhotosInput");
      const refInput = document.getElementById("refPhotoInput");
      const statusEl = document.getElementById("photoTestStatus");
      const resultsArea = document.getElementById("photoResultsArea");

      if (!photosInput.files || photosInput.files.length === 0) {
        alert("Выберите хотя бы одну фотографию с камеры.");
        return;
      }

      const btn = document.getElementById("runPhotoTestBtn");
      btn.disabled = true;
      statusEl.textContent = `Анализ ${photosInput.files.length} фото...`;
      resultsArea.innerHTML = "";

      const fd = new FormData();
      for (const file of photosInput.files) {
        fd.append("photos", file);
      }
      if (refInput.files && refInput.files.length > 0) {
        fd.append("reference_photo", refInput.files[0]);
      }
      fd.append("use_first_as_reference", document.getElementById("useFirstAsRefCheckbox").checked ? "true" : "false");
      fd.append("model_path", document.getElementById("modelSelect").value || "best_segment.pt");

      try {
        const { res, data } = await fetchJsonSafe("/api/analyze-photos", { method: "POST", body: fd });
        if (!res.ok) {
          statusEl.textContent = data.detail || `Ошибка сервера (HTTP ${res.status})`;
          return;
        }
        statusEl.textContent = `Проверено фото: ${data.results.length}`;
        resultsArea.innerHTML = data.results.map((item) => {
          const camTag = item.camera_ok
            ? `<span class="tag tag-ok">CAMERA: OK</span>`
            : `<span class="tag tag-bad">${escapeHtml(item.camera_status)}</span>`;
          const lightsList = item.traffic_lights.length === 0
            ? `<span style="color:var(--muted);">Светофоры не обнаружены</span>`
            : item.traffic_lights.map((tl) => {
                const cls = tl.is_fault ? "tag-bad" : (tl.turned_away || tl.tilted ? "tag-warn" : "tag-ok");
                return `<span class="tag ${cls}" style="margin-right:4px;">TL#${tl.id}: ${escapeHtml(tl.display_state || tl.state)}</span>`;
              }).join("");
          const d = item.camera_details || {};
          const fullUrl = `${item.annotated_url}?t=${Date.now()}`;
          return `
            <div class="photo-result-card">
              <img src="${fullUrl}" alt="${escapeHtml(item.filename)}" title="Нажмите, чтобы открыть и приблизить"
                   onclick="openLightbox('${fullUrl}', '${escapeHtml(item.filename).replace(/'/g, "&#39;")}')" />
              <div class="photo-result-info">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                  <strong>${escapeHtml(item.filename)}</strong>
                  ${camTag}
                </div>
                <div style="color:var(--muted); margin-bottom:6px;">
                  Наклон: ${d.angle_deg ?? 0}° · Сдвиг: ${d.shift_px ?? 0} px · Яркость: ${d.mean_brightness ?? 0} · Совп.: ${d.good_matches ?? 0}
                </div>
                <div>${lightsList}</div>
                <div style="color:var(--muted); font-size:0.78rem; margin-top:6px;">${escapeHtml(d.reason || "")}</div>
              </div>
            </div>
          `;
        }).join("");
      } catch (err) {
        statusEl.textContent = `Ошибка соединения: ${err.message}`;
      } finally {
        btn.disabled = false;
      }
    }

    let lbScale = 1, lbX = 0, lbY = 0, lbDragging = false, lbStartX = 0, lbStartY = 0;

    function clampLightboxPan() {
      const img = document.getElementById("lightboxImg");
      const stageRect = lbStage.getBoundingClientRect();
      const dispW = (img.offsetWidth || 0) * lbScale;
      const dispH = (img.offsetHeight || 0) * lbScale;
      const maxX = Math.max(0, (dispW - stageRect.width) / 2);
      const maxY = Math.max(0, (dispH - stageRect.height) / 2);
      lbX = Math.min(maxX, Math.max(-maxX, lbX));
      lbY = Math.min(maxY, Math.max(-maxY, lbY));
    }

    function applyLightboxTransform() {
      clampLightboxPan();
      const img = document.getElementById("lightboxImg");
      img.style.transform = `translate(${lbX}px, ${lbY}px) scale(${lbScale})`;
      document.getElementById("lightboxZoomBadge").textContent = `${Math.round(lbScale * 100)}%`;
    }

    function openLightbox(url, title) {
      const img = document.getElementById("lightboxImg");
      img.src = url;
      document.getElementById("lightboxTitle").textContent = title || "Просмотр снимка (колёсико — масштаб, перетаскивание — сдвиг)";
      resetLightbox();
      document.getElementById("lightboxBackdrop").classList.add("open");
      img.onload = () => applyLightboxTransform();
    }

    function closeLightbox() {
      document.getElementById("lightboxBackdrop").classList.remove("open");
    }

    function resetLightbox() {
      lbScale = 1; lbX = 0; lbY = 0;
      applyLightboxTransform();
    }

    function zoomLightbox(delta) {
      lbScale = Math.min(8, Math.max(1.0, +(lbScale + delta).toFixed(2)));
      applyLightboxTransform();
    }

    const lbStage = document.getElementById("lightboxStage");
    lbStage.addEventListener("wheel", (e) => {
      e.preventDefault();
      zoomLightbox(e.deltaY < 0 ? 0.25 : -0.25);
    }, { passive: false });
    lbStage.addEventListener("mousedown", (e) => {
      if (lbScale <= 1.0) return;
      lbDragging = true;
      lbStartX = e.clientX - lbX;
      lbStartY = e.clientY - lbY;
      lbStage.classList.add("dragging");
    });
    window.addEventListener("mousemove", (e) => {
      if (!lbDragging) return;
      lbX = e.clientX - lbStartX;
      lbY = e.clientY - lbStartY;
      applyLightboxTransform();
    });
    window.addEventListener("mouseup", () => {
      lbDragging = false;
      lbStage.classList.remove("dragging");
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLightbox();
    });

    refreshVideos();
    setInterval(refreshVideos, 2500);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
