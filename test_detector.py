from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from detector import CameraHealthMonitor, TrafficLightAnalyzer, VideoTrafficMonitor
from generate_synthetic_video import (
    _apply_visor_and_vignette,
    _draw_static_scene,
    generate_synthetic_video,
)


def test_classifier_states() -> None:
    analyzer = TrafficLightAnalyzer()

    # 1. Red synthetic crop
    red_crop = np.full((150, 80, 3), 50, dtype=np.uint8)
    cv2.circle(red_crop, (40, 25), 20, (0, 0, 255), -1)
    assert analyzer.classify_state(red_crop) == "RED"

    # 2. Yellow synthetic crop
    yellow_crop = np.full((150, 80, 3), 50, dtype=np.uint8)
    cv2.circle(yellow_crop, (40, 75), 20, (0, 255, 255), -1)
    assert analyzer.classify_state(yellow_crop) == "YELLOW"

    # 3. Green synthetic crop
    green_crop = np.full((150, 80, 3), 50, dtype=np.uint8)
    cv2.circle(green_crop, (40, 125), 20, (0, 255, 0), -1)
    assert analyzer.classify_state(green_crop) == "GREEN"

    # 4. Completely dark / OFF synthetic crop
    off_crop = np.full((150, 80, 3), 10, dtype=np.uint8)
    assert analyzer.classify_state(off_crop) == "OFF"

    # 5. Conflict synthetic crop (Red + Green)
    conflict_crop = np.full((150, 80, 3), 50, dtype=np.uint8)
    cv2.circle(conflict_crop, (40, 25), 20, (0, 0, 255), -1)
    cv2.circle(conflict_crop, (40, 125), 20, (0, 255, 0), -1)
    assert analyzer.classify_state(conflict_crop) == "CONFLICT"

    # 6. Conflict synthetic crop (all 3 sections active)
    all_three = conflict_crop.copy()
    cv2.circle(all_three, (40, 75), 20, (0, 255, 255), -1)
    assert analyzer.classify_state(all_three) == "CONFLICT"

    # 7. Overexposed bright cyan-green LED (white-hot center + cyan-green halo H~92) -> GREEN, not OFF
    bright_cyan_green = np.full((120, 60, 3), 25, dtype=np.uint8)
    cv2.circle(bright_cyan_green, (30, 85), 16, (210, 220, 40), -1)   # Cyan-green halo (H~92 in BGR)
    cv2.circle(bright_cyan_green, (30, 85), 9, (255, 255, 255), -1)   # Overexposed white core
    assert analyzer.classify_state(bright_cyan_green) == "GREEN"

    # 8. Small red edge bleed (background) + strong green lamp -> GREEN, not false CONFLICT
    green_with_edge_bleed = np.full((120, 60, 3), 35, dtype=np.uint8)
    green_with_edge_bleed[:, :4] = (0, 0, 200)  # thin red background strip on outer border
    cv2.circle(green_with_edge_bleed, (30, 85), 16, (0, 255, 0), -1)
    assert analyzer.classify_state(green_with_edge_bleed) == "GREEN"

    # 9. Auxiliary arrow section (Red in left column + Green arrow in right column) -> RED+ARROW, not CONFLICT
    aux_arrow = np.full((150, 110, 3), 40, dtype=np.uint8)
    cv2.circle(aux_arrow, (30, 28), 18, (0, 0, 255), -1)   # Red top-left
    cv2.circle(aux_arrow, (85, 115), 18, (0, 255, 0), -1)  # Green arrow bottom-right
    assert analyzer.classify_state(aux_arrow) == "RED+ARROW"

    # 10. Sideways/back-facing bright gray housing with no dark lens face -> TURNED_AWAY, not OFF
    turned_crop = np.full((120, 50, 3), 145, dtype=np.uint8)
    assert analyzer.classify_state(turned_crop) == "TURNED_AWAY"

    # 11. Physically tilted fixture mask (> 12 deg) -> tilted=True in counts
    tilted_img = np.full((180, 110, 3), 40, dtype=np.uint8)
    seg_mask = np.zeros((180, 110), dtype=np.uint8)
    pts = cv2.boxPoints(((55, 90), (42, 145), 18.0)).astype(np.int32)
    cv2.fillPoly(seg_mask, [pts], 1)
    cv2.circle(tilted_img, (48, 52), 12, (0, 0, 255), -1)
    st_tilt, _, cnt_tilt = analyzer.analyze_crop(tilted_img, seg_mask=seg_mask)
    assert st_tilt == "RED"
    assert cnt_tilt["tilted"] is True
    assert cnt_tilt["tilt_deg"] > 5.0

    # 11b. Fallen horizontal fixture -> tilted=True, damage_tag="FALLEN"
    fallen_img = np.full((110, 240, 3), 40, dtype=np.uint8)
    fallen_mask = np.zeros((110, 240), dtype=np.uint8)
    cv2.rectangle(fallen_mask, (15, 20), (225, 90), 1, -1)
    cv2.circle(fallen_img, (190, 55), 18, (0, 255, 0), -1)
    st_fall, _, cnt_fall = analyzer.analyze_crop(fallen_img, seg_mask=fallen_mask)
    assert st_fall == "GREEN"
    assert cnt_fall["tilted"] is True
    assert cnt_fall["damage_tag"] == "FALLEN"
    assert cnt_fall["tilt_deg"] > 45.0

    # 12. Night overexposed RED LED with orange-red halo (H~15) + white core -> RED, not YELLOW
    night_red = np.full((150, 70, 3), 20, dtype=np.uint8)
    cv2.circle(night_red, (35, 32), 20, (50, 145, 255), -1)   # Orange-red bloom (BGR -> H~15)
    cv2.circle(night_red, (35, 32), 11, (255, 255, 255), -1)  # White-hot center
    assert analyzer.classify_state(night_red) == "RED"

    # 13. Sideways gray housing with dim red asphalt background edge bleed (V~175 < 215) -> TURNED_AWAY, not RED
    sideways_red_bg = np.full((120, 45, 3), 125, dtype=np.uint8)
    sideways_red_bg[5:30, 4:12] = (75, 80, 175)  # dim red asphalt edge bleed (< 10% of ROI)
    assert analyzer.classify_state(sideways_red_bg) == "TURNED_AWAY"


def test_accumulation_logic(tmp_path: Path) -> None:
    video_path = str(tmp_path / "test_accum.mp4")
    output_video = str(tmp_path / "test_accum_out.mp4")

    width, height = 640, 480
    fps = 30
    total_frames = 65

    # Textured background so CameraHealthMonitor sees stable reference keypoints
    bg = _draw_static_scene(1280, 720)
    bg = cv2.resize(bg, (width, height))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    gt_parsed: Dict[int, List[List[int]]] = {}
    box_short_off = [80, 140, 150, 280]     # ID 10: 10 frames OFF -> OK
    box_long_off = [240, 140, 310, 280]     # ID 20: 50 frames OFF -> BROKEN
    box_short_conf = [400, 140, 470, 280]   # ID 30: 4 frames CONFLICT -> OK
    box_long_conf = [520, 140, 590, 280]    # ID 40: 10 frames CONFLICT -> BROKEN

    for f_idx in range(total_frames):
        frame = bg.copy()
        for bx1, by1, bx2, by2 in (box_short_off, box_long_off, box_short_conf, box_long_conf):
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (35, 35, 35), -1)

        # ID 10: OFF for 10 frames, then GREEN
        if f_idx >= 10:
            cv2.circle(frame, (115, 250), 16, (0, 255, 0), -1)

        # ID 20: OFF for 50 frames (> 45 threshold), then GREEN
        if f_idx >= 50:
            cv2.circle(frame, (275, 250), 16, (0, 255, 0), -1)

        # ID 30: CONFLICT for 4 frames (<= 5), then GREEN
        if f_idx < 4:
            cv2.circle(frame, (435, 165), 16, (0, 0, 255), -1)
            cv2.circle(frame, (435, 250), 16, (0, 255, 0), -1)
        else:
            cv2.circle(frame, (435, 250), 16, (0, 255, 0), -1)

        # ID 40: CONFLICT for 10 frames (> 5), then GREEN
        if f_idx < 10:
            cv2.circle(frame, (555, 165), 16, (0, 0, 255), -1)
            cv2.circle(frame, (555, 250), 16, (0, 255, 0), -1)
        else:
            cv2.circle(frame, (555, 250), 16, (0, 255, 0), -1)

        gt_parsed[f_idx] = [
            [10, *box_short_off],
            [20, *box_long_off],
            [30, *box_short_conf],
            [40, *box_long_conf],
        ]
        out.write(frame)

    out.release()

    monitor = VideoTrafficMonitor(model_path="yolo11n.pt", off_threshold_frames=45)
    report = monitor.process_video(video_path, output_video, ground_truth_bboxes=gt_parsed)
    broken_ids = {item["track_id"] for item in report["traffic_light_breakages"]}

    assert 10 not in broken_ids, "10 frames OFF (< 45) must not trigger BROKEN"
    assert 20 in broken_ids, "50 frames OFF (> 45) must trigger BROKEN"
    assert 30 not in broken_ids, "4 frames CONFLICT (<= 5) must not trigger BROKEN"
    assert 40 in broken_ids, "10 frames CONFLICT (> 5) must trigger BROKEN"
    assert os.path.exists(output_video)


def test_camera_health_monitor_anomalies() -> None:
    ref_frame = _draw_static_scene(1280, 720)
    cam = CameraHealthMonitor(calibration_frames=1, debug=False)

    # Frame 0 sets reference and returns OK
    res_ok = cam.check_frame(ref_frame, frame_idx=0)
    assert res_ok.status == "OK"

    # 1. Blackout check
    rng = np.random.default_rng(7)
    black_frame = rng.integers(0, 12, size=ref_frame.shape, dtype=np.uint8)
    res_black = cam.check_frame(black_frame, frame_idx=1)
    assert res_black.status == "CAMERA_BLACKOUT"

    # 2. Blind / glare check
    white_frame = np.full_like(ref_frame, 248)
    res_blind = cam.check_frame(white_frame, frame_idx=2)
    assert res_blind.status == "CAMERA_BLIND"

    # 3. Translation shift check (45 px horizontal shift)
    M_shift = np.float32([[1, 0, 45], [0, 1, 15]])
    shifted_frame = cv2.warpAffine(ref_frame, M_shift, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    res_shift = cam.check_frame(shifted_frame, frame_idx=3)
    assert res_shift.status == "CAMERA_SHIFTED"
    assert res_shift.shift_px > 25.0

    # 4. Tilt / rotation check (15 degree roll)
    M_rot = cv2.getRotationMatrix2D((640, 360), 15.0, 1.0)
    tilted_frame = cv2.warpAffine(ref_frame, M_rot, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    res_tilt = cam.check_frame(tilted_frame, frame_idx=4)
    assert res_tilt.status == "CAMERA_TILTED"
    assert abs(res_tilt.angle_deg) > 10.0

    # 5. Visor / cap overlay -> HARDWARE_CHANGED
    visor_frame = _apply_visor_and_vignette(ref_frame)
    res_visor = cam.check_frame(visor_frame, frame_idx=5)
    assert res_visor.status == "HARDWARE_CHANGED"

    # 6. FOV / zoom scale change -> HARDWARE_CHANGED
    M_zoom = cv2.getRotationMatrix2D((640, 360), 0.0, 1.35)
    zoomed_frame = cv2.warpAffine(ref_frame, M_zoom, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    res_zoom = cam.check_frame(zoomed_frame, frame_idx=6)
    assert res_zoom.status == "HARDWARE_CHANGED"


def test_integration_synthetic_video(tmp_path: Path) -> None:
    video_path = str(tmp_path / "synthetic_test.mp4")
    gt_path = str(tmp_path / "ground_truth.json")
    out_video_path = str(tmp_path / "synthetic_annotated.mp4")
    debug_dir = tmp_path / "debug_artifacts"

    gt_payload = generate_synthetic_video(output_video_path=video_path, output_json_path=gt_path)
    assert os.path.exists(video_path)
    assert os.path.exists(gt_path)

    gt_bboxes = {int(k): v for k, v in gt_payload["frames"].items()}

    monitor = VideoTrafficMonitor(
        model_path="yolo11n.pt",
        off_threshold_frames=45,
        debug=True,
        debug_dir=str(debug_dir),
    )
    report = monitor.process_video(
        video_path=video_path,
        output_path=out_video_path,
        ground_truth_bboxes=gt_bboxes,
    )

    try:
        assert report["total_frames"] == 450
        assert os.path.exists(out_video_path)

        # Traffic light checks: ID 2 (OFF) & ID 3 (CONFLICT) broken; ID 1 healthy (not confused by blackout/tilt!)
        broken_ids = {b["track_id"] for b in report["traffic_light_breakages"]}
        assert 1 not in broken_ids, "Healthy traffic light ID 1 was falsely marked broken during camera fault!"
        assert 2 in broken_ids, "Broken OFF traffic light ID 2 must be detected"
        assert 3 in broken_ids, "Broken CONFLICT traffic light ID 3 must be detected"

        # Camera defect checks
        incident_types = [inc["event_type"] for inc in report["camera_incidents"]]
        assert "CAMERA_TILTED" in incident_types, f"Expected CAMERA_TILTED, got {incident_types}"
        assert "HARDWARE_CHANGED" in incident_types, f"Expected HARDWARE_CHANGED, got {incident_types}"
        assert "CAMERA_BLACKOUT" in incident_types, f"Expected CAMERA_BLACKOUT, got {incident_types}"

        # Verify debug dashboards were produced
        dashboards = list(debug_dir.glob("*.png"))
        assert len(dashboards) >= 3
    except AssertionError:
        # Preserve debug artifacts to project debug_output/test_failure on failure for visual inspection
        failure_dir = Path("debug_output") / "test_failure"
        failure_dir.mkdir(parents=True, exist_ok=True)
        for img in debug_dir.glob("*.png"):
            shutil.copy2(img, failure_dir / img.name)
        with open(failure_dir / "failed_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        raise


def test_web_app_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app as web_app

    test_videos_dir = tmp_path / "videos"
    test_photos_dir = tmp_path / "photos"
    test_videos_dir.mkdir(parents=True, exist_ok=True)
    test_photos_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(web_app, "VIDEOS_DIR", test_videos_dir)
    monkeypatch.setattr(web_app, "PHOTOS_OUTPUT_DIR", test_photos_dir)

    client = TestClient(web_app.app)

    # Homepage renders
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Проверить фото с камер" in resp.text

    # Empty state when ./videos has no files
    res_videos = client.get("/api/videos")
    assert res_videos.status_code == 200
    payload = res_videos.json()
    assert payload["videos"] == []

    # Photo inspection endpoint using existing best_segment.pt (if present) or synthetic image
    ref_img = _draw_static_scene(640, 360)
    ok_ref, buf_ref = cv2.imencode(".jpg", ref_img)
    assert ok_ref

    black_img = np.zeros((360, 640, 3), dtype=np.uint8)
    ok_blk, buf_blk = cv2.imencode(".jpg", black_img)
    assert ok_blk

    model_choice = "best_segment.pt" if (Path(__file__).resolve().parent / "best_segment.pt").exists() else "yolo11n.pt"
    if (Path(__file__).resolve().parent / model_choice).exists():
        res_photo = client.post(
            "/api/analyze-photos",
            files=[
                ("photos", ("normal.jpg", buf_ref.tobytes(), "image/jpeg")),
                ("photos", ("blackout_%D0%A1%D0%9E-0118.jpg", buf_blk.tobytes(), "image/jpeg")),
            ],
            data={"use_first_as_reference": "true", "model_path": model_choice},
        )
        assert res_photo.status_code == 200
        photo_data = res_photo.json()
        assert len(photo_data["results"]) == 2
        assert photo_data["results"][0]["camera_status"] == "OK"
        assert photo_data["results"][1]["camera_status"] == "CAMERA_BLACKOUT"
        # Ensure annotated URLs with tricky original names like %D0%A1%D0%9E still resolve 200 OK
        for item in photo_data["results"]:
            img_resp = client.get(item["annotated_url"])
            assert img_resp.status_code == 200

    # End-to-end test for video upload -> analyze -> job polling -> H.264 video playback endpoint
    import time

    test_processed_dir = tmp_path / "processed"
    test_processed_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(web_app, "PROCESSED_DIR", test_processed_dir)

    short_vid = tmp_path / "short_test.mp4"
    writer = cv2.VideoWriter(str(short_vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for _ in range(15):
        writer.write(ref_img)
    writer.release()

    with open(short_vid, "rb") as vf:
        up_res = client.post(
            "/api/videos/upload",
            files=[("files", ("кириллица_тест.mp4", vf.read(), "video/mp4"))],
        )
    assert up_res.status_code == 200
    assert "кириллица_тест.mp4" in up_res.json()["uploaded"]

    # Check thumbnail works for Cyrillic video name
    thumb_res = client.get("/api/videos/%D0%BA%D0%B8%D1%80%D0%B8%D0%BB%D0%BB%D0%B8%D1%86%D0%B0_%D1%82%D0%B5%D1%81%D1%82.mp4/thumbnail")
    assert thumb_res.status_code == 200

    if (Path(__file__).resolve().parent / model_choice).exists():
        an_res = client.post(
            "/api/videos/%D0%BA%D0%B8%D1%80%D0%B8%D0%BB%D0%BB%D0%B8%D1%86%D0%B0_%D1%82%D0%B5%D1%81%D1%82.mp4/analyze",
            data={"model_path": model_choice, "speed_mode": "fast"},
        )
        assert an_res.status_code == 200
        job_id = an_res.json()["job_id"]

        for _ in range(60):
            job_res = client.get(f"/api/jobs/{job_id}").json()
            if job_res["status"] in ("completed", "failed"):
                break
            time.sleep(0.25)

        assert job_res["status"] == "completed", f"Job failed: {job_res.get('error')}"
        vid_res = client.get(f"/api/jobs/{job_id}/video")
        assert vid_res.status_code == 200
        assert len(vid_res.content) > 1000


def test_occluded_traffic_light_persistence(tmp_path: Path) -> None:
    video_path = str(tmp_path / "occluded_tl.mp4")
    output_video = str(tmp_path / "occluded_tl_out.mp4")

    width, height = 640, 480
    bg = cv2.resize(_draw_static_scene(1280, 720), (width, height))
    tl_bbox = [280, 120, 340, 260]
    gt_bboxes: dict[int, list[list[int]]] = {}

    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    for i in range(50):
        frame = bg.copy()
        if i < 15:
            cv2.rectangle(frame, (280, 120), (340, 260), (25, 25, 25), -1)
            cv2.circle(frame, (310, 225), 14, (0, 255, 0), -1)
            gt_bboxes[i] = [[1, *tl_bbox]]
        else:
            # Large stationary truck/barrier completely hides the traffic light while camera stays steady
            cv2.rectangle(frame, (250, 90), (370, 310), (140, 140, 140), -1)
            gt_bboxes[i] = []
        writer.write(frame)
    writer.release()

    monitor = VideoTrafficMonitor(off_threshold_frames=20, debug=False)
    report = monitor.process_video(video_path, output_video, ground_truth_bboxes=gt_bboxes)

    assert report["summary"]["camera_ok"] is True
    assert report["summary"]["occlusion_events_count"] == 1
    assert report["occlusion_events"][0]["track_id"] == 1
    assert report["occlusion_events"][0]["bbox"] == tl_bbox
    assert any(b["track_id"] == 1 for b in report["traffic_light_breakages"])

    # Verify the output video still highlights the hidden traffic light's last position on frame 40
    cap = cv2.VideoCapture(output_video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    ok, f40 = cap.read()
    cap.release()
    assert ok
    # Center strip inside occluded bbox should carry the red tint/border rather than pure neutral gray (140,140,140)
    roi = f40[125:255, 285:335]
    mean_b, mean_g, mean_r = [float(x) for x in cv2.mean(roi)[:3]]
    assert mean_r > mean_g + 15.0 and mean_r > mean_b + 15.0
