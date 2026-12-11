from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _draw_static_scene(width: int, height: int) -> np.ndarray:
    """
    Draw a rich static road background with buildings, windows, trees, crosswalk,
    poles, and road markings so keypoint detectors (ORB/AKAZE) have dense stable features.
    """
    scene = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky gradient
    for y in range(int(height * 0.45)):
        t = y / max(1, int(height * 0.45))
        b = int(230 - 35 * t)
        g = int(195 - 25 * t)
        r = int(145 - 15 * t)
        scene[y, :] = (b, g, r)

    # Ground / sidewalk
    scene[int(height * 0.45):, :] = (115, 120, 110)

    # Horizon curb line
    cv2.line(scene, (0, int(height * 0.45)), (width, int(height * 0.45)), (85, 85, 85), 4)

    # Asphalt road (trapezoid perspective)
    road_pts = np.array(
        [[460, int(height * 0.45)], [820, int(height * 0.45)], [1060, height], [220, height]],
        dtype=np.int32,
    )
    cv2.fillPoly(scene, [road_pts], (58, 58, 62))
    cv2.polylines(scene, [road_pts], True, (220, 220, 220), 3)

    # Dashed center lane marking
    for y_start in range(int(height * 0.47), height, 55):
        y_end = min(height, y_start + 30)
        cv2.line(scene, (640, y_start), (640, y_end), (240, 240, 240), 5)

    # Crosswalk stripes at lower mid-frame
    for cx in range(360, 920, 56):
        cv2.rectangle(scene, (cx, 560), (cx + 32, 625), (235, 235, 235), -1)

    # Left and right buildings with high-contrast windows
    buildings: List[Tuple[int, int, int, int, Tuple[int, int, int]]] = [
        (30, 110, 175, 420, (135, 130, 125)),
        (190, 150, 320, 420, (115, 125, 140)),
        (335, 195, 445, 405, (145, 140, 135)),
        (845, 185, 955, 405, (130, 135, 145)),
        (970, 135, 1120, 420, (150, 140, 130)),
        (1135, 105, 1255, 420, (120, 120, 132)),
    ]
    for bx1, by1, bx2, by2, bcol in buildings:
        cv2.rectangle(scene, (bx1, by1), (bx2, by2), bcol, -1)
        cv2.rectangle(scene, (bx1, by1), (bx2, by2), (60, 60, 65), 2)
        # Windows grid
        for wy in range(by1 + 18, by2 - 28, 34):
            for wx in range(bx1 + 14, bx2 - 22, 28):
                cv2.rectangle(scene, (wx, wy), (wx + 16, wy + 20), (65, 85, 105), -1)
                cv2.rectangle(scene, (wx, wy), (wx + 16, wy + 20), (200, 210, 220), 1)

    # Roadside trees (static texture in lower-mid left and right)
    tree_positions = [(95, 470), (165, 515), (1105, 510), (1190, 465)]
    for tx, ty in tree_positions:
        cv2.rectangle(scene, (tx - 7, ty), (tx + 7, ty + 68), (50, 68, 92), -1)
        cv2.circle(scene, (tx, ty - 12), 34, (45, 125, 55), -1)
        cv2.circle(scene, (tx - 16, ty + 4), 24, (35, 105, 45), -1)
        cv2.circle(scene, (tx + 16, ty + 6), 24, (55, 140, 65), -1)
        cv2.circle(scene, (tx, ty - 12), 34, (25, 75, 30), 2)

    # Traffic light gantry / poles
    cv2.rectangle(scene, (175, 175), (1105, 187), (80, 82, 86), -1)
    cv2.rectangle(scene, (170, 175), (184, 520), (75, 78, 82), -1)
    cv2.rectangle(scene, (1096, 175), (1110, 520), (75, 78, 82), -1)

    # Road sign on left sidewalk for additional corner features
    cv2.rectangle(scene, (125, 540), (131, 650), (140, 140, 145), -1)
    pts_sign = np.array([[128, 495], [103, 540], [153, 540]], dtype=np.int32)
    cv2.fillPoly(scene, [pts_sign], (245, 245, 245))
    cv2.polylines(scene, [pts_sign], True, (0, 0, 220), 4)

    return scene


def _draw_traffic_light(frame: np.ndarray, box: List[int], active_sections: List[str]) -> None:
    """Draw a 3-section traffic light housing and illuminate requested sections."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (38, 38, 42), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (195, 195, 200), 2)

    cx = (x1 + x2) // 2
    step = (y2 - y1) // 3
    radius = max(10, min((x2 - x1) // 3, step // 3))

    centers = {
        "RED": (cx, y1 + step // 2),
        "YELLOW": (cx, y1 + int(1.5 * step)),
        "GREEN": (cx, y1 + int(2.5 * step)),
    }
    colors = {
        "RED": (0, 0, 255),
        "YELLOW": (0, 255, 255),
        "GREEN": (0, 255, 0),
    }

    for sec_name, center in centers.items():
        col = colors[sec_name] if sec_name in active_sections else (28, 28, 30)
        cv2.circle(frame, center, radius, col, -1)
        cv2.circle(frame, center, radius, (70, 70, 75), 1)


def _transform_bbox(box: List[int], M: np.ndarray, width: int, height: int) -> List[int]:
    """Transform an axis-aligned bbox with 2x3 affine matrix M and return enclosing clipped bbox."""
    x1, y1, x2, y2 = box
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=np.float32,
    )
    transformed = corners @ M.T
    nx1 = max(0, int(np.floor(np.min(transformed[:, 0]))))
    ny1 = max(0, int(np.floor(np.min(transformed[:, 1]))))
    nx2 = min(width - 1, int(np.ceil(np.max(transformed[:, 0]))))
    ny2 = min(height - 1, int(np.ceil(np.max(transformed[:, 1]))))
    return [nx1, ny1, nx2, ny2]


def _apply_visor_and_vignette(frame: np.ndarray) -> np.ndarray:
    """Simulate a physical visor/cap darkening the top strip + radial edge vignetting."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Top visor ("кепка" / козырёк) covering top ~20%
    visor_h = int(h * 0.20)
    out[:visor_h, :] = np.clip(out[:visor_h, :].astype(np.float32) * 0.08 + 12, 0, 255).astype(np.uint8)
    cv2.line(out, (0, visor_h), (w, visor_h), (18, 18, 20), 4)

    # Radial edge vignetting around outer borders
    y_norm = np.linspace(-1.0, 1.0, h)[:, None]
    x_norm = np.linspace(-1.0, 1.0, w)[None, :]
    r2 = x_norm ** 2 + y_norm ** 2
    vignette = np.clip(1.0 - 0.35 * np.maximum(0.0, r2 - 0.65), 0.35, 1.0).astype(np.float32)
    out = np.clip(out.astype(np.float32) * vignette[:, :, None], 0, 255).astype(np.uint8)
    return out


def generate_synthetic_video(
    output_video_path: str = "synthetic_test.mp4",
    output_json_path: str = "ground_truth.json",
) -> Dict[str, Any]:
    """
    Generate synthetic_test.mp4 (1280x720, 30 FPS, 15 seconds = 450 frames) and ground_truth.json:
      Traffic lights:
        - ID 1 (left): normal cycle (RED -> YELLOW -> GREEN)
        - ID 2 (center): broken - completely OFF throughout the video
        - ID 3 (right): broken - CONFLICT (RED + GREEN simultaneously lit)
      Camera defect timeline:
        - 0-5s   (frames   0..149): Normal operation (OK)
        - 5-8s   (frames 150..239): Pole tilt + shift (15 deg rotation + translation) -> CAMERA_TILTED
        - 8-10s  (frames 240..254): Brief return to normal (OK),
                 (frames 255..299): Visor / cap + vignetting -> HARDWARE_CHANGED
        - 10-12s (frames 300..359): Full camera blackout with light noise -> CAMERA_BLACKOUT
        - 12-15s (frames 360..449): Return to normal operation (OK)
    """
    width, height = 1280, 720
    fps = 30
    duration_sec = 15
    total_frames = fps * duration_sec

    out_dir = os.path.dirname(os.path.abspath(output_video_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ext = os.path.splitext(output_video_path)[1].lower()
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ext == ".mp4" else "XVID"))
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_video_path}")

    base_scene = _draw_static_scene(width, height)

    # Traffic light bounding boxes [x1, y1, x2, y2] positioned below top 20% visor zone
    box1 = [240, 215, 315, 385]   # ID 1: Normal cycle
    box2 = [602, 215, 677, 385]   # ID 2: Broken OFF
    box3 = [965, 215, 1040, 385]  # ID 3: Broken CONFLICT

    tilt_angle_deg = 15.0
    shift_dx, shift_dy = 35.0, 20.0
    M_tilt = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), tilt_angle_deg, 1.0)
    M_tilt[0, 2] += shift_dx
    M_tilt[1, 2] += shift_dy

    rng = np.random.default_rng(seed=42)
    frames_gt: Dict[str, List[List[int]]] = {}

    for frame_idx in range(total_frames):
        frame = base_scene.copy()

        # Traffic Light 1: Normal cycle (150-frame period: 0-59 RED, 60-84 YELLOW, 85-149 GREEN)
        cycle_pos = frame_idx % 150
        if cycle_pos < 60:
            tl1_active = ["RED"]
        elif cycle_pos < 85:
            tl1_active = ["YELLOW"]
        else:
            tl1_active = ["GREEN"]

        _draw_traffic_light(frame, box1, tl1_active)
        _draw_traffic_light(frame, box2, [])
        _draw_traffic_light(frame, box3, ["RED", "GREEN"])

        cur_b1, cur_b2, cur_b3 = box1, box2, box3

        # Apply camera fault timeline
        if 150 <= frame_idx < 240:
            # 5-8s: Pole tilt (15 deg) + shift
            frame = cv2.warpAffine(frame, M_tilt, (width, height), borderMode=cv2.BORDER_REPLICATE)
            cur_b1 = _transform_bbox(box1, M_tilt, width, height)
            cur_b2 = _transform_bbox(box2, M_tilt, width, height)
            cur_b3 = _transform_bbox(box3, M_tilt, width, height)
        elif 255 <= frame_idx < 300:
            # 8.5-10s: Visor / cap + vignetting
            frame = _apply_visor_and_vignette(frame)
        elif 300 <= frame_idx < 360:
            # 10-12s: Full camera blackout with subtle sensor noise
            frame = rng.integers(0, 12, size=(height, width, 3), dtype=np.uint8)

        frames_gt[str(frame_idx)] = [
            [1, *cur_b1],
            [2, *cur_b2],
            [3, *cur_b3],
        ]
        out.write(frame)

    out.release()

    gt_payload: Dict[str, Any] = {
        "metadata": {
            "video_path": output_video_path,
            "width": width,
            "height": height,
            "fps": fps,
            "duration_sec": duration_sec,
            "total_frames": total_frames,
        },
        "expected_broken_traffic_lights": [
            {"track_id": 2, "defect": "OFF"},
            {"track_id": 3, "defect": "CONFLICT"},
        ],
        "expected_camera_incidents": [
            {
                "event_type": "CAMERA_TILTED",
                "frame_start": 150,
                "frame_end": 239,
                "time_start_sec": 5.0,
                "time_end_sec": 8.0,
                "description": "15 degree affine roll + translation shift",
            },
            {
                "event_type": "HARDWARE_CHANGED",
                "frame_start": 255,
                "frame_end": 299,
                "time_start_sec": 8.5,
                "time_end_sec": 10.0,
                "description": "Visor/cap top occlusion + radial edge vignetting",
            },
            {
                "event_type": "CAMERA_BLACKOUT",
                "frame_start": 300,
                "frame_end": 359,
                "time_start_sec": 10.0,
                "time_end_sec": 12.0,
                "description": "Blackout screen with low-level sensor noise",
            },
        ],
        "frames": frames_gt,
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(gt_payload, f, indent=2, ensure_ascii=False)

    print(f"Synthetic video generated: {output_video_path} ({total_frames} frames @ {fps} FPS)")
    print(f"Ground truth saved: {output_json_path}")
    return gt_payload


if __name__ == "__main__":
    generate_synthetic_video()
