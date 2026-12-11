from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("traffic_monitor")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class CameraCheckResult:
    """Structured result of a single frame camera health inspection."""

    status: str  # OK, CAMERA_BLACKOUT, CAMERA_BLIND, CAMERA_SHIFTED, CAMERA_TILTED, HARDWARE_CHANGED
    frame_idx: int
    mean_brightness: float = 0.0
    std_brightness: float = 0.0
    blurred_lap_var: float = 0.0
    dark_ratio: float = 0.0
    bright_ratio: float = 0.0
    ref_keypoints_count: int = 0
    curr_keypoints_count: int = 0
    good_matches_count: int = 0
    inliers_count: int = 0
    dx: float = 0.0
    dy: float = 0.0
    shift_px: float = 0.0
    angle_deg: float = 0.0
    scale: float = 1.0
    anisotropic_diff: float = 0.0
    top_drop: float = 0.0
    edge_ratio_drop: float = 0.0
    reason: str = ""
    keypoints_ref: Any = field(default=None, repr=False)
    keypoints_curr: Any = field(default=None, repr=False)
    good_matches: Any = field(default=None, repr=False)

    def to_details_dict(self) -> Dict[str, Any]:
        return {
            "mean_brightness": round(self.mean_brightness, 2),
            "std_brightness": round(self.std_brightness, 2),
            "dark_ratio": round(self.dark_ratio, 3),
            "bright_ratio": round(self.bright_ratio, 3),
            "good_matches": self.good_matches_count,
            "inliers": self.inliers_count,
            "dx": round(self.dx, 2),
            "dy": round(self.dy, 2),
            "shift_px": round(self.shift_px, 2),
            "angle_deg": round(self.angle_deg, 2),
            "scale": round(self.scale, 3),
            "top_drop": round(self.top_drop, 2),
            "edge_ratio_drop": round(self.edge_ratio_drop, 3),
            "reason": self.reason,
        }


class CameraHealthMonitor:
    """
    Monitors camera integrity and physical alignment against a stable reference frame.
    Detects:
      - CAMERA_BLACKOUT: black screen / signal loss
      - CAMERA_BLIND: severe overexposure, glare, uniform gray occlusion, or flat noise
      - CAMERA_TILTED: camera roll/tilt exceeding angle threshold
      - CAMERA_SHIFTED: camera translation or sharp loss of static background matches
      - HARDWARE_CHANGED: visor/cap occlusion, strong vignetting, FOV/scale or geometry change
    """

    def __init__(
        self,
        blackout_mean_thresh: float = 25.0,
        blind_mean_thresh: float = 230.0,
        min_std_thresh: float = 8.0,
        shift_threshold_px: float = 18.0,
        tilt_threshold_deg: float = 4.0,
        scale_threshold: float = 0.15,
        min_good_matches: int = 10,
        min_inliers: int = 8,
        visor_darkening_thresh: float = 40.0,
        edge_ratio_drop_thresh: float = 0.25,
        calibration_frames: int = 1,
        orb_features: int = 600,
        max_orb_width: int = 640,
        debug: bool = False,
    ) -> None:
        self.blackout_mean_thresh = blackout_mean_thresh
        self.blind_mean_thresh = blind_mean_thresh
        self.min_std_thresh = min_std_thresh
        self.shift_threshold_px = shift_threshold_px
        self.tilt_threshold_deg = tilt_threshold_deg
        self.scale_threshold = scale_threshold
        self.min_good_matches = min_good_matches
        self.min_inliers = min_inliers
        self.visor_darkening_thresh = visor_darkening_thresh
        self.edge_ratio_drop_thresh = edge_ratio_drop_thresh
        self.calibration_frames = max(1, calibration_frames)
        self.max_orb_width = max(160, max_orb_width)
        self.debug = debug

        self.orb = cv2.ORB_create(nfeatures=orb_features, scaleFactor=1.2, nlevels=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.reference_frame: Optional[np.ndarray] = None
        self.reference_gray: Optional[np.ndarray] = None
        self.ref_orb_scale: float = 1.0
        self.ref_keypoints: Tuple[cv2.KeyPoint, ...] = ()
        self.ref_descriptors: Optional[np.ndarray] = None
        self.ref_zone_stats: Dict[str, float] = {}
        self._calibration_candidates: List[np.ndarray] = []

    def reset(self) -> None:
        """Reset reference frame and calibration buffers."""
        self.reference_frame = None
        self.reference_gray = None
        self.ref_orb_scale = 1.0
        self.ref_keypoints = ()
        self.ref_descriptors = None
        self.ref_zone_stats = {}
        self._calibration_candidates.clear()

    def _resize_for_orb(self, gray: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = gray.shape[:2]
        if w <= self.max_orb_width:
            return gray, 1.0
        scale = self.max_orb_width / float(w)
        small = cv2.resize(gray, (self.max_orb_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return small, scale

    @staticmethod
    def _compute_zone_stats(gray: np.ndarray) -> Dict[str, float]:
        h, w = gray.shape[:2]
        top_h = max(1, int(h * 0.18))
        border_h = max(1, int(h * 0.12))
        border_w = max(1, int(w * 0.12))

        top_strip = gray[:top_h, :]
        center = gray[int(h * 0.25):max(int(h * 0.25) + 1, int(h * 0.75)),
                      int(w * 0.25):max(int(w * 0.25) + 1, int(w * 0.75))]

        border_mask = np.zeros_like(gray, dtype=bool)
        border_mask[:border_h, :] = True
        border_mask[-border_h:, :] = True
        border_mask[:, :border_w] = True
        border_mask[:, -border_w:] = True
        border_pixels = gray[border_mask]

        center_mean = float(np.mean(center))
        top_mean = float(np.mean(top_strip))
        border_mean = float(np.mean(border_pixels))
        top_dark_frac = float(np.mean(top_strip < 40))

        return {
            "top_mean": top_mean,
            "center_mean": center_mean,
            "border_mean": border_mean,
            "top_ratio": top_mean / (center_mean + 1e-5),
            "edge_ratio": border_mean / (center_mean + 1e-5),
            "top_dark_frac": top_dark_frac,
        }

    def set_reference_frame(self, frame: np.ndarray) -> None:
        """Explicitly set the reference background frame for camera health comparison."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        orb_gray, orb_scale = self._resize_for_orb(gray)
        keypoints, descriptors = self.orb.detectAndCompute(orb_gray, None)
        self.reference_frame = frame.copy()
        self.reference_gray = gray
        self.ref_orb_scale = orb_scale
        self.ref_keypoints = keypoints if keypoints is not None else ()
        self.ref_descriptors = descriptors
        self.ref_zone_stats = self._compute_zone_stats(gray)
        if self.debug:
            logger.info(
                "CameraHealthMonitor: Reference frame locked (%dx%d, orb_scale=%.2f), keypoints=%d",
                frame.shape[1],
                frame.shape[0],
                orb_scale,
                len(self.ref_keypoints),
            )

    def _check_brightness_and_noise(self, gray: np.ndarray) -> Tuple[Optional[str], Dict[str, float], str]:
        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray))
        dark_ratio = float(np.mean(gray < 25))
        bright_ratio = float(np.mean(gray > 235))
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        blurred_lap_var = float(cv2.Laplacian(blurred, cv2.CV_64F).var())

        stats = {
            "mean": mean_val,
            "std": std_val,
            "dark_ratio": dark_ratio,
            "bright_ratio": bright_ratio,
            "blurred_lap_var": blurred_lap_var,
        }

        if mean_val < self.blackout_mean_thresh or (dark_ratio > 0.90 and std_val < 20.0):
            return (
                "CAMERA_BLACKOUT",
                stats,
                f"Blackout detected (mean={mean_val:.1f}, dark_ratio={dark_ratio:.2f}, std={std_val:.1f})",
            )

        if (
            mean_val > self.blind_mean_thresh
            or (bright_ratio > 0.85 and std_val < 25.0)
            or std_val < self.min_std_thresh
            or (blurred_lap_var < 2.5 and std_val < 40.0)
        ):
            return (
                "CAMERA_BLIND",
                stats,
                f"Blind/glare/occlusion detected (mean={mean_val:.1f}, std={std_val:.1f}, lap_var={blurred_lap_var:.2f})",
            )

        return None, stats, ""

    def check_frame(self, frame: np.ndarray, frame_idx: int = 0) -> CameraCheckResult:
        """Analyze a BGR frame for signal loss, occlusion, physical shift/tilt, or hardware changes."""
        if frame is None or frame.size == 0:
            return CameraCheckResult(
                status="CAMERA_BLACKOUT",
                frame_idx=frame_idx,
                reason="Empty or unreadable frame",
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        exposure_status, b_stats, exposure_reason = self._check_brightness_and_noise(gray)

        if exposure_status is not None:
            if self.debug:
                logger.debug("Frame %d [%s]: %s", frame_idx, exposure_status, exposure_reason)
            return CameraCheckResult(
                status=exposure_status,
                frame_idx=frame_idx,
                mean_brightness=b_stats["mean"],
                std_brightness=b_stats["std"],
                blurred_lap_var=b_stats["blurred_lap_var"],
                dark_ratio=b_stats["dark_ratio"],
                bright_ratio=b_stats["bright_ratio"],
                ref_keypoints_count=len(self.ref_keypoints),
                reason=exposure_reason,
            )

        # Auto-calibrate reference frame on first stable frame(s)
        if self.reference_gray is None:
            self._calibration_candidates.append(frame.copy())
            if len(self._calibration_candidates) >= self.calibration_frames:
                self.set_reference_frame(self._calibration_candidates[-1])
                self._calibration_candidates.clear()
            else:
                return CameraCheckResult(
                    status="OK",
                    frame_idx=frame_idx,
                    mean_brightness=b_stats["mean"],
                    std_brightness=b_stats["std"],
                    blurred_lap_var=b_stats["blurred_lap_var"],
                    dark_ratio=b_stats["dark_ratio"],
                    bright_ratio=b_stats["bright_ratio"],
                    reason="Calibrating reference frame",
                )

        assert self.reference_gray is not None

        # Keypoint detection and matching against reference background (downscaled for speed)
        orb_gray, orb_scale = self._resize_for_orb(gray)
        curr_kp, curr_desc = self.orb.detectAndCompute(orb_gray, None)
        curr_kp = curr_kp if curr_kp is not None else ()

        good_matches: List[cv2.DMatch] = []
        if self.ref_descriptors is not None and curr_desc is not None and len(curr_desc) >= 2 and len(self.ref_descriptors) >= 2:
            raw_matches = self.matcher.knnMatch(self.ref_descriptors, curr_desc, k=2)
            for pair in raw_matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)

        dx = 0.0
        dy = 0.0
        shift_px = 0.0
        angle_deg = 0.0
        scale = 1.0
        anisotropic_diff = 0.0
        inliers_count = 0

        oh, ow = orb_gray.shape[:2]
        inv_scale = 1.0 / max(1e-5, orb_scale)
        if len(good_matches) >= 4:
            src_pts = np.float32([self.ref_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([curr_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            M, inliers = cv2.estimateAffinePartial2D(
                src_pts,
                dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=4.0,
                maxIters=1000,
                confidence=0.99,
            )

            if M is not None:
                inliers_count = int(np.sum(inliers)) if inliers is not None else 0
                angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                scale = float(np.hypot(M[0, 0], M[1, 0]))

                # Measure translation at frame center (scaled back to original pixel coordinates)
                cx, cy = ow / 2.0, oh / 2.0
                new_cx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
                new_cy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
                dx = float((new_cx - cx) * inv_scale)
                dy = float((new_cy - cy) * inv_scale)
                shift_px = float(np.hypot(dx, dy))

            if len(good_matches) >= 12 and (abs(scale - 1.0) > 0.08 or frame_idx % 10 == 0):
                M_full, inliers_full = cv2.estimateAffine2D(
                    src_pts,
                    dst_pts,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=4.0,
                )
                if M_full is not None and inliers_full is not None and int(np.sum(inliers_full)) >= 10:
                    sx = float(np.hypot(M_full[0, 0], M_full[1, 0]))
                    sy = float(np.hypot(M_full[0, 1], M_full[1, 1]))
                    anisotropic_diff = abs(sx - sy)

        # Zone / visor / vignetting check
        curr_zones = self._compute_zone_stats(gray)
        top_drop = self.ref_zone_stats["top_mean"] - curr_zones["top_mean"]
        top_ratio_drop = self.ref_zone_stats["top_ratio"] - curr_zones["top_ratio"]
        top_dark_increase = curr_zones["top_dark_frac"] - self.ref_zone_stats["top_dark_frac"]
        edge_ratio_drop = self.ref_zone_stats["edge_ratio"] - curr_zones["edge_ratio"]

        status = "OK"
        reason = "Camera operating normally"

        # 1. Check severe feature loss (camera fell toward sky/ground or completely moved)
        ref_has_features = len(self.ref_keypoints) >= 20
        if ref_has_features and (len(good_matches) < self.min_good_matches or inliers_count < self.min_inliers):
            if abs(angle_deg) > self.tilt_threshold_deg:
                status = "CAMERA_TILTED"
                reason = (
                    f"Severe tilt & feature drop (angle={angle_deg:.1f} deg, "
                    f"matches={len(good_matches)}, inliers={inliers_count})"
                )
            else:
                status = "CAMERA_SHIFTED"
                reason = (
                    f"Sharp drop in background matches (matches={len(good_matches)}, "
                    f"inliers={inliers_count}, ref_kp={len(self.ref_keypoints)})"
                )
        # 2. Check physical tilt (roll)
        elif abs(angle_deg) > self.tilt_threshold_deg:
            status = "CAMERA_TILTED"
            reason = f"Camera tilt detected: angle={angle_deg:.2f} deg (shift={shift_px:.1f} px)"
        # 3. Check translation shift
        elif shift_px > self.shift_threshold_px:
            status = "CAMERA_SHIFTED"
            reason = f"Camera shift detected: dx={dx:.1f} px, dy={dy:.1f} px (total={shift_px:.1f} px)"
        # 4. Check FOV / scale / geometry distortion change
        elif abs(scale - 1.0) > self.scale_threshold or anisotropic_diff > 0.18:
            status = "HARDWARE_CHANGED"
            reason = (
                f"Optics/FOV/geometry change detected (scale={scale:.3f}, "
                f"anisotropic_diff={anisotropic_diff:.3f})"
            )
        # 5. Check visor ("кепка") or heavy edge vignetting
        elif (
            (top_drop > self.visor_darkening_thresh and (top_ratio_drop > 0.25 or top_dark_increase > 0.40))
            or edge_ratio_drop > self.edge_ratio_drop_thresh
        ):
            status = "HARDWARE_CHANGED"
            reason = (
                f"Visor/vignetting obstruction detected (top_drop={top_drop:.1f}, "
                f"top_dark_inc={top_dark_increase:.2f}, edge_ratio_drop={edge_ratio_drop:.2f})"
            )

        if self.debug:
            logger.debug(
                "Frame %d [%s]: kp=%d/%d matches=%d inliers=%d dx=%.1f dy=%.1f angle=%.2f scale=%.3f top_drop=%.1f edge_drop=%.2f",
                frame_idx,
                status,
                len(curr_kp),
                len(self.ref_keypoints),
                len(good_matches),
                inliers_count,
                dx,
                dy,
                angle_deg,
                scale,
                top_drop,
                edge_ratio_drop,
            )

        return CameraCheckResult(
            status=status,
            frame_idx=frame_idx,
            mean_brightness=b_stats["mean"],
            std_brightness=b_stats["std"],
            blurred_lap_var=b_stats["blurred_lap_var"],
            dark_ratio=b_stats["dark_ratio"],
            bright_ratio=b_stats["bright_ratio"],
            ref_keypoints_count=len(self.ref_keypoints),
            curr_keypoints_count=len(curr_kp),
            good_matches_count=len(good_matches),
            inliers_count=inliers_count,
            dx=dx,
            dy=dy,
            shift_px=shift_px,
            angle_deg=angle_deg,
            scale=scale,
            anisotropic_diff=anisotropic_diff,
            top_drop=top_drop,
            edge_ratio_drop=edge_ratio_drop,
            reason=reason,
            keypoints_ref=self.ref_keypoints,
            keypoints_curr=curr_kp,
            good_matches=good_matches,
        )


class TrafficLightAnalyzer:
    """
    Analyzes a cropped BGR traffic light image using HSV color segmentation and geometry.
    Handles dual red hue bands, cyan-green LED hues, overexposed white-core lamps,
    auxiliary arrow sections (RED+ARROW), sideways/turned-away housings (TURNED_AWAY),
    and physically tilted fixtures (TILTED).
    """

    def __init__(self, min_pixels: int = 30) -> None:
        self.min_pixels = min_pixels
        # Cover emerald -> pure green -> cyan/mint LED traffic lights (H up to 102)
        self.green_range = (np.array([35, 45, 85]), np.array([102, 255, 255]))
        # Tight pure yellow/amber (21..34) so overexposed orange-red LED bloom (11..20) stays RED
        self.yellow_range = (np.array([21, 75, 95]), np.array([34, 255, 255]))
        self.red_range1 = (np.array([0, 75, 95]), np.array([18, 255, 255]))
        self.red_range2 = (np.array([168, 75, 95]), np.array([180, 255, 255]))

    @staticmethod
    def _estimate_fixture_geometry(
        crop: np.ndarray,
        hsv: np.ndarray,
        roi_mask: np.ndarray,
        seg_mask: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        h, w = hsv.shape[:2]
        fg_mask = (seg_mask > 0) if (seg_mask is not None and seg_mask.shape[:2] == (h, w)) else (roi_mask > 0)
        fg_v = hsv[:, :, 2][fg_mask]
        if fg_v.size == 0:
            fg_v = hsv[:, :, 2].ravel()

        v_p25 = float(np.percentile(fg_v, 25))
        v_med = float(np.median(fg_v))
        dark_frac = float(np.mean(fg_v < 75))
        dark_frac_55 = float(np.mean(fg_v < 55))

        tilt_deg = 0.0
        tilted = False
        tilt_warn = False
        damage_tag = ""

        if seg_mask is not None and seg_mask.shape[:2] == (h, w) and max(h, w) >= 75:
            ys, xs = np.where(seg_mask > 0)
            if len(xs) >= 25:
                pts = np.column_stack([xs, ys]).astype(np.float32)
                _, eig, eig_vals = cv2.PCACompute2(pts, mean=None)
                if eig_vals is not None and len(eig_vals) >= 2 and eig_vals[1][0] > 0:
                    elongation = float(np.sqrt(eig_vals[0][0] / eig_vals[1][0]))
                    vx, vy = float(eig[0][0]), float(eig[0][1])
                    raw_tilt = float(np.degrees(np.arctan2(abs(vx), abs(vy))))

                    # Rule A: Fallen / horizontal or severely diagonal pole/housing
                    wh_ratio = float(w) / max(1.0, float(h))
                    if elongation >= 1.55 and raw_tilt > 45.0 and wh_ratio >= 1.28:
                        tilted = True
                        tilt_deg = raw_tilt
                        damage_tag = "FALLEN"
                    elif elongation >= 2.25 and raw_tilt >= 30.0 and max(h, w) >= 120:
                        tilted = True
                        tilt_deg = raw_tilt
                        damage_tag = "FALLEN"

            # Rule B & C: Close/medium upright fixture tilt (signed median to ignore symmetric perspective)
            # or physical bend/crush (strictly for narrow single-column housings wh < 0.58)
            if not tilted and min(w, h) >= 65 and max(w, h) >= 120:
                scale = 320.0 / max(1, h)
                nh, nw = 320, max(16, int(w * scale))
                crop_s = cv2.resize(crop, (nw, nh))
                mask_s = cv2.resize((seg_mask > 0).astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST)

                edges_mask = cv2.Canny(mask_s, 50, 150)
                gray_s = cv2.cvtColor(crop_s, cv2.COLOR_BGR2GRAY)
                edges_all = cv2.bitwise_or(cv2.Canny(gray_s, 50, 150), edges_mask)

                bend_mask = 0.0
                if (float(w) / max(1.0, float(h))) < 0.58:
                    lines_mask = cv2.HoughLinesP(edges_mask, 1, np.pi / 180, threshold=25, minLineLength=45, maxLineGap=10)
                    ta_m, ba_m = [], []
                    if lines_mask is not None:
                        for lx1, ly1, lx2, ly2 in lines_mask.reshape(-1, 4):
                            ang = float(np.degrees(np.arctan2(lx2 - lx1, ly2 - ly1)))
                            while ang > 90:
                                ang -= 180
                            while ang < -90:
                                ang += 180
                            if abs(ang) < 40:
                                (ta_m if 0.5 * (ly1 + ly2) < nh * 0.5 else ba_m).append(ang)
                    bend_mask = (
                        abs(float(np.median(ta_m)) - float(np.median(ba_m)))
                        if (len(ta_m) >= 2 and len(ba_m) >= 2)
                        else 0.0
                    )

                edges_inner = cv2.bitwise_or(
                    cv2.bitwise_and(cv2.Canny(gray_s, 50, 150), cv2.erode(mask_s, np.ones((3, 3), np.uint8), iterations=1)),
                    edges_mask,
                )
                lines_inner = cv2.HoughLinesP(edges_inner, 1, np.pi / 180, threshold=25, minLineLength=45, maxLineGap=10)
                lines_mask_for_tilt = cv2.HoughLinesP(edges_mask, 1, np.pi / 180, threshold=25, minLineLength=45, maxLineGap=10)
                va_mask: List[float] = []
                va_inner: List[float] = []
                for src_lines, bucket in ((lines_mask_for_tilt, va_mask), (lines_inner, va_inner)):
                    if src_lines is not None:
                        for lx1, ly1, lx2, ly2 in src_lines.reshape(-1, 4):
                            ang = float(np.degrees(np.arctan2(lx2 - lx1, ly2 - ly1)))
                            while ang > 90:
                                ang -= 180
                            while ang < -90:
                                ang += 180
                            if abs(ang) < 40:
                                bucket.append(ang)

                med_mask = abs(float(np.median(va_mask))) if len(va_mask) >= 2 else 0.0
                med_inner = abs(float(np.median(va_inner))) if len(va_inner) >= 2 else 0.0
                wh_ratio = float(w) / max(1.0, float(h))
                same_sign_strong = False
                same_sign_lean = False
                if len(va_mask) >= 3:
                    med_sign = float(np.median(va_mask)) >= 0
                    non_zero_same = [a for a in va_mask if abs(a) >= 2.5 and (a >= 0) == med_sign]
                    same_sign_strong = all(abs(a) >= 3.0 and (a >= 0) == med_sign for a in va_mask)
                    same_sign_lean = len(non_zero_same) >= max(3, int(np.ceil(0.75 * len(va_mask))))

                if bend_mask >= 7.5:
                    tilted = True
                    tilt_deg = max(bend_mask, med_inner, med_mask)
                    damage_tag = "BENT"
                elif med_mask >= 11.5 and (med_inner >= 8.0 or med_mask >= 18.0):
                    tilted = True
                    tilt_deg = med_mask
                    damage_tag = "TILTED"
                elif (min(med_mask, med_inner) >= 8.0 and wh_ratio < 0.65 and same_sign_strong) or (
                    wh_ratio < 0.48 and same_sign_lean and med_mask >= 3.5 and med_inner >= 3.8
                ):
                    tilt_warn = True
                    tilt_deg = max(med_mask, med_inner)
                    damage_tag = "TILTED"

        return {
            "v_p25": v_p25,
            "v_med": v_med,
            "dark_frac": dark_frac,
            "dark_frac_55": dark_frac_55,
            "tilted": tilted,
            "tilt_warn": tilt_warn,
            "tilt_deg": round(tilt_deg, 1),
            "damage_tag": damage_tag,
        }

    def analyze_crop(
        self,
        crop: np.ndarray,
        seg_mask: Optional[np.ndarray] = None,
    ) -> Tuple[str, Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Compute HSV masks, pixel counts, and fixture geometry along with the classified state.
        Returns (state, masks_dict, counts_dict).
        """
        if crop is None or crop.size == 0:
            empty = np.zeros((1, 1), dtype=np.uint8)
            return "OFF", {"red": empty, "yellow": empty, "green": empty}, {"red": 0, "yellow": 0, "green": 0}

        h, w = crop.shape[:2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Build region-of-interest mask: use slightly eroded segmentation mask if available
        # to exclude background pixels right on the housing edge; otherwise trim outer border.
        if seg_mask is not None and seg_mask.shape[:2] == (h, w):
            roi_mask = (seg_mask > 0).astype(np.uint8) * 255
            if w >= 16 and h >= 16:
                eroded = cv2.erode(roi_mask, np.ones((3, 3), np.uint8), iterations=1)
                if cv2.countNonZero(eroded) >= 25:
                    roi_mask = eroded
        else:
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            mx = max(0, int(w * 0.10)) if w >= 20 else 0
            my = max(0, int(h * 0.04)) if h >= 20 else 0
            roi_mask[my:max(my + 1, h - my), mx:max(mx + 1, w - mx)] = 255

        geom = self._estimate_fixture_geometry(crop, hsv, roi_mask, seg_mask)

        mask_red1 = cv2.inRange(hsv, self.red_range1[0], self.red_range1[1])
        mask_red2 = cv2.inRange(hsv, self.red_range2[0], self.red_range2[1])
        mask_red = cv2.bitwise_and(cv2.bitwise_or(mask_red1, mask_red2), roi_mask)
        mask_yellow = cv2.bitwise_and(cv2.inRange(hsv, self.yellow_range[0], self.yellow_range[1]), roi_mask)
        mask_green = cv2.bitwise_and(cv2.inRange(hsv, self.green_range[0], self.green_range[1]), roi_mask)

        roi_area = max(1, int(cv2.countNonZero(roi_mask)))
        adaptive_thresh = max(8, int(roi_area * 0.008))

        red_px = int(cv2.countNonZero(mask_red))
        yellow_px = int(cv2.countNonZero(mask_yellow))
        green_px = int(cv2.countNonZero(mask_green))

        # Recover overexposed white-hot LED cores ONLY when no saturated section already passes threshold
        # (prevents sun glint on a white pole/housing from adding false green/yellow to a lit RED signal).
        if max(red_px, yellow_px, green_px) < adaptive_thresh:
            white_core = cv2.bitwise_and(
                cv2.inRange(hsv, np.array([0, 0, 215]), np.array([180, 65, 255])),
                roi_mask,
            )
            if int(cv2.countNonZero(white_core)) >= 6:
                halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                dilated_core = cv2.dilate(white_core, halo_kernel)
                halo_ring = cv2.bitwise_and(cv2.subtract(dilated_core, white_core), roi_mask)

                halo_red1 = cv2.inRange(hsv, np.array([0, 45, 120]), np.array([19, 255, 255]))
                halo_red2 = cv2.inRange(hsv, np.array([168, 45, 120]), np.array([180, 255, 255]))
                halo_red = cv2.bitwise_and(cv2.bitwise_or(halo_red1, halo_red2), halo_ring)
                halo_yellow = cv2.bitwise_and(cv2.inRange(hsv, np.array([21, 55, 120]), np.array([34, 255, 255])), halo_ring)
                halo_green = cv2.bitwise_and(cv2.inRange(hsv, np.array([35, 35, 120]), np.array([104, 255, 255])), halo_ring)

                hr_px = int(cv2.countNonZero(halo_red))
                hy_px = int(cv2.countNonZero(halo_yellow))
                hg_px = int(cv2.countNonZero(halo_green))
                sorted_halos = sorted([hr_px, hy_px, hg_px], reverse=True)
                best_halo = sorted_halos[0]
                if best_halo >= 8 and best_halo >= 1.5 * sorted_halos[1]:
                    if best_halo == hg_px:
                        mask_green = cv2.bitwise_or(mask_green, white_core)
                        green_px = int(cv2.countNonZero(mask_green))
                    elif best_halo == hr_px:
                        mask_red = cv2.bitwise_or(mask_red, white_core)
                        red_px = int(cv2.countNonZero(mask_red))
                    else:
                        mask_yellow = cv2.bitwise_or(mask_yellow, white_core)
                        yellow_px = int(cv2.countNonZero(mask_yellow))

        v_chan = hsv[:, :, 2]
        s_chan = hsv[:, :, 1]
        is_bright_side_shell = geom["dark_frac_55"] < 0.10 and geom["v_p25"] >= 105.0

        def _is_luminous(mask_arr: np.ndarray, px_count: int) -> Tuple[bool, float]:
            if px_count <= adaptive_thresh:
                return False, 0.0
            v_p90 = float(np.percentile(v_chan[mask_arr > 0], 90))
            s_p75 = float(np.percentile(s_chan[mask_arr > 0], 75))
            contrast = v_p90 - geom["v_p25"]
            # If the signal itself fills >= 12% of the housing with strong brightness & saturation,
            # it is unmistakably an active LED (even if its glow raises v25 of the whole crop).
            if px_count >= 0.12 * roi_area and v_p90 >= 165.0 and s_p75 >= 110.0:
                return True, v_p90
            if is_bright_side_shell:
                # Bright gray sideways/back shell (e.g. side-facing housing over red asphalt):
                # require both substantial lit area (>= 35 px and >= 6%) and high LED brightness.
                min_shell_px = max(35, int(roi_area * 0.06))
                return (px_count >= min_shell_px and v_p90 >= 210.0 and contrast >= 80.0 and s_p75 >= 60.0), v_p90
            # Reject low-saturation exposed green PCB / matte reflections covering < 3% of large crops
            if px_count < 0.03 * roi_area and s_p75 < 110.0 and v_p90 < 220.0:
                return False, 0.0
            # Must either be bright & saturated LED or clearly stand out above housing brightness
            luminous = (v_p90 >= 165.0 and s_p75 >= 65.0) or (contrast >= 55.0 and v_p90 >= 140.0)
            return luminous, v_p90

        has_red, red_p90 = _is_luminous(mask_red, red_px)
        has_yellow, yellow_p90 = _is_luminous(mask_yellow, yellow_px)
        has_green, green_p90 = _is_luminous(mask_green, green_px)

        # Detect snow-obscured / failing dim red signal on large close-up housings (e.g. cd789e49)
        obscured_fault = False
        if (
            not has_red
            and not has_green
            and max(h, w) >= 200
            and geom["dark_frac"] >= 0.25
            and red_px >= max(300, int(0.015 * roi_area))
        ):
            r_v90 = float(np.percentile(v_chan[mask_red > 0], 90))
            r_s75 = float(np.percentile(s_chan[mask_red > 0], 75))
            if 120.0 <= r_v90 < 158.0 and r_s75 >= 80.0:
                has_red = True
                red_p90 = r_v90
                obscured_fault = True

        # If a tall 3-section traffic light has an overexposed warm signal strictly in the top section,
        # treat orange/yellow bloom as RED rather than YELLOW.
        if has_yellow and not has_green and (h / max(1.0, float(w))) >= 1.7:
            yy, _ = np.where(mask_yellow > 0)
            if len(yy) > 0 and (float(np.mean(yy)) / float(h)) < 0.36:
                has_red = True
                red_px += yellow_px
                red_p90 = max(red_p90, yellow_p90)
                has_yellow = False
                yellow_px = 0

        active_count = sum([has_red, has_yellow, has_green])
        conflict_min = max(18, adaptive_thresh)

        # Check for valid auxiliary arrow section (RED + GREEN in distinct horizontal columns)
        is_aux_arrow = False
        min_aux_px = max(20, int(roi_area * 0.012))
        wh_crop = float(w) / max(1.0, float(h))
        if has_red and has_green and wh_crop >= 0.55 and min(red_px, green_px) >= min_aux_px:
            ry, rx = np.where(mask_red > 0)
            gy, gx = np.where(mask_green > 0)
            if len(rx) > 0 and len(gx) > 0:
                cx_diff = abs(float(np.mean(rx)) - float(np.mean(gx))) / max(1.0, float(w))
                cy_red = float(np.mean(ry)) / max(1.0, float(h))
                cy_green = float(np.mean(gy)) / max(1.0, float(h))
                oblique_l_arrow = (
                    cx_diff > 0.17
                    and wh_crop >= 0.62
                    and min(red_px, green_px) >= max(80, int(roi_area * 0.03))
                    and cy_green > cy_red + 0.12
                )
                if cx_diff > 0.22 or oblique_l_arrow:
                    is_aux_arrow = True

        # Check for GREEN+ARROW (two horizontally separated green lenses in a wide L-shaped housing)
        is_green_arrow = False
        if has_green and not has_red and (float(w) / max(1.0, float(h))) >= 0.55:
            left_g = int(cv2.countNonZero(mask_green[:, :max(1, int(w * 0.48))]))
            mid_g = int(cv2.countNonZero(mask_green[:, int(w * 0.45):max(int(w * 0.45) + 1, int(w * 0.58))]))
            right_g = int(cv2.countNonZero(mask_green[:, int(w * 0.55):]))
            if left_g >= max(25, int(0.12 * green_px)) and right_g >= max(25, int(0.12 * green_px)) and mid_g <= 0.35 * min(left_g, right_g):
                is_green_arrow = True

        if is_aux_arrow:
            state = "RED+ARROW"
        elif is_green_arrow:
            state = "GREEN+ARROW"
        elif (
            has_red
            and has_green
            and red_px >= conflict_min
            and green_px >= conflict_min
            and min(red_px, green_px) >= 0.25 * max(red_px, green_px)
            and min(red_p90, green_p90) >= 175.0
            and min(red_p90, green_p90) >= max(red_p90, green_p90) - 65.0
            and float(np.percentile(s_chan[mask_red > 0], 75)) >= 115.0
            and float(np.percentile(s_chan[mask_green > 0], 75)) >= 115.0
        ) or (
            active_count == 3
            and min(red_px, yellow_px, green_px) >= conflict_min
            and min(red_p90, yellow_p90, green_p90) >= 175.0
        ):
            state = "CONFLICT"
        elif active_count > 0:
            candidates = []
            if has_red:
                candidates.append((red_px, "RED"))
            if has_yellow:
                candidates.append((yellow_px, "YELLOW"))
            if has_green:
                candidates.append((green_px, "GREEN"))
            state = max(candidates, key=lambda x: x[0])[1]
        else:
            # Distinguish front-facing deep-black lens face (OFF) from sideways/back-facing housing (TURNED_AWAY)
            if (geom["dark_frac_55"] < 0.70 and geom["v_p25"] > 38.0) or geom["v_p25"] >= 50.0:
                state = "TURNED_AWAY"
            else:
                state = "OFF"

        # L-shaped arrow housings have an asymmetric stepped silhouette that skews edge/contour tilt angles;
        # suppress false BENT and moderate (<20 deg) TILTED warnings/faults on active arrow signals.
        is_tilted = geom["tilted"]
        is_tilt_warn = geom["tilt_warn"] and not is_tilted
        damage_tag = geom["damage_tag"]
        if state in ("RED+ARROW", "GREEN+ARROW") and (
            damage_tag == "BENT" or (damage_tag == "TILTED" and geom["tilt_deg"] < 20.0)
        ):
            is_tilted = False
            is_tilt_warn = False
            damage_tag = ""

        masks = {"red": mask_red, "yellow": mask_yellow, "green": mask_green}
        counts: Dict[str, Any] = {
            "red": red_px,
            "yellow": yellow_px,
            "green": green_px,
            "threshold": adaptive_thresh,
            "tilted": is_tilted,
            "tilt_warn": is_tilt_warn,
            "tilt_deg": geom["tilt_deg"],
            "damage_tag": "OBSCURED" if obscured_fault else damage_tag,
            "obscured_fault": obscured_fault,
            "dark_frac": round(geom["dark_frac"], 2),
        }
        return state, masks, counts

    def classify_state(self, crop: np.ndarray, seg_mask: Optional[np.ndarray] = None) -> str:
        """
        Converts crop to HSV, detects active sections (RED, YELLOW, GREEN, RED+ARROW),
        or reports OFF / TURNED_AWAY / CONFLICT.
        """
        state, _, _ = self.analyze_crop(crop, seg_mask=seg_mask)
        return state


class VideoTrafficMonitor:
    """
    Monitors traffic lights and camera health over a video stream.
    Supports YOLO tracking (classes=[9], persist=True) or ground-truth bboxes from JSON.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        off_threshold_frames: int = 45,
        conflict_threshold_frames: int = 5,
        camera_monitor_params: Optional[Dict[str, Any]] = None,
        debug: bool = False,
        debug_dir: str = "debug_output",
    ) -> None:
        self.model_path = model_path
        self.model: Any = None
        self.off_threshold_frames = off_threshold_frames
        self.conflict_threshold_frames = conflict_threshold_frames
        self.debug = debug
        self.debug_dir = debug_dir

        cam_kwargs = dict(camera_monitor_params or {})
        cam_kwargs.setdefault("debug", debug)
        self.camera_monitor = CameraHealthMonitor(**cam_kwargs)
        self.analyzer = TrafficLightAnalyzer()

        if self.debug:
            os.makedirs(self.debug_dir, exist_ok=True)
            logger.setLevel(logging.DEBUG)

    def _ensure_model(self) -> Any:
        if self.model is None:
            from ultralytics import YOLO

            logger.info("Loading YOLO model from %s...", self.model_path)
            self.model = YOLO(self.model_path)
        return self.model

    @staticmethod
    def _boxes_match(box_a: List[int], box_b: List[int]) -> bool:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 > ix1 and iy2 > iy1:
            inter = float((ix2 - ix1) * (iy2 - iy1))
            area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
            area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
            if inter / max(1.0, area_a + area_b - inter) >= 0.25:
                return True
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        return (bx1 <= acx <= bx2 and by1 <= acy <= by2) or (ax1 <= bcx <= ax2 and ay1 <= bcy <= ay2)

    @staticmethod
    def _draw_detection_box(
        frame: np.ndarray,
        bbox: List[int],
        label: str,
        color: Tuple[int, int, int],
        dashed: bool = False,
    ) -> None:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(fw, x2), min(fh, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return
        if dashed:
            roi = frame[cy1:cy2, cx1:cx2]
            tint = np.full_like(roi, color)
            cv2.addWeighted(tint, 0.18, roi, 0.82, 0, dst=roi)
            step, dash = 12, 7
            for sx in range(cx1, cx2, step):
                ex = min(cx2, sx + dash)
                cv2.line(frame, (sx, cy1), (ex, cy1), color, 2)
                cv2.line(frame, (sx, cy2 - 1), (ex, cy2 - 1), color, 2)
            for sy in range(cy1, cy2, step):
                ey = min(cy2, sy + dash)
                cv2.line(frame, (cx1, sy), (cx1, ey), color, 2)
                cv2.line(frame, (cx2 - 1, sy), (cx2 - 1, ey), color, 2)
        else:
            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, 2)
        cv2.putText(
            frame,
            label,
            (cx1, max(20, cy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    @staticmethod
    def _create_video_writer(output_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        ext = os.path.splitext(output_path)[1].lower()
        codec_candidates = ["mp4v", "avc1", "XVID"] if ext == ".mp4" else ["XVID", "mp4v"]

        for codec in codec_candidates:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if writer.isOpened():
                logger.info("VideoWriter initialized with codec '%s' -> %s", codec, output_path)
                return writer
            writer.release()

        raise RuntimeError(f"Failed to initialize VideoWriter for {output_path} with codecs {codec_candidates}")

    def save_debug_dashboard(
        self,
        frame: np.ndarray,
        cam_res: CameraCheckResult,
        crops_info: List[Dict[str, Any]],
        output_file: str,
    ) -> str:
        """
        Build and save a diagnostic visual dashboard showing:
          - ORB keypoint matches against reference_frame (cv2.drawMatches)
          - Camera telemetry (brightness, std, shift, angle, matches, status)
          - Traffic light crops with their RED/YELLOW/GREEN HSV masks
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

        # Top panel: Keypoint matches or reference vs current comparison
        ref_frame = self.camera_monitor.reference_frame
        if (
            ref_frame is not None
            and cam_res.keypoints_ref is not None
            and cam_res.keypoints_curr is not None
            and cam_res.good_matches is not None
            and len(cam_res.keypoints_ref) > 0
            and len(cam_res.keypoints_curr) > 0
        ):
            ref_orb, _ = self.camera_monitor._resize_for_orb(ref_frame)
            cur_orb, _ = self.camera_monitor._resize_for_orb(frame)
            matches_to_draw = cam_res.good_matches[:80]
            match_vis = cv2.drawMatches(
                ref_orb,
                cam_res.keypoints_ref,
                cur_orb,
                cam_res.keypoints_curr,
                matches_to_draw,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
        else:
            ref_view = ref_frame if ref_frame is not None else np.zeros_like(frame)
            match_vis = np.hstack([ref_view, frame])

        # Resize top panel to fixed width 1280 while keeping aspect ratio
        target_w = 1280
        scale_f = target_w / max(1, match_vis.shape[1])
        top_h = max(120, int(match_vis.shape[0] * scale_f))
        top_panel = cv2.resize(match_vis, (target_w, top_h))

        # Middle telemetry bar
        info_panel = np.zeros((110, target_w, 3), dtype=np.uint8)
        info_panel[:] = (28, 30, 36)
        status_color = (0, 220, 120) if cam_res.status == "OK" else (0, 70, 255)
        cv2.putText(
            info_panel,
            f"Frame {cam_res.frame_idx} | CAMERA: {cam_res.status} | {cam_res.reason}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            status_color,
            2,
        )
        cv2.putText(
            info_panel,
            (
                f"Brightness: mean={cam_res.mean_brightness:.1f}, std={cam_res.std_brightness:.1f}, "
                f"lap={cam_res.blurred_lap_var:.1f} | Matches={cam_res.good_matches_count} "
                f"Inliers={cam_res.inliers_count}"
            ),
            (16, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            info_panel,
            (
                f"Geometry: dx={cam_res.dx:.1f}px, dy={cam_res.dy:.1f}px, shift={cam_res.shift_px:.1f}px, "
                f"angle={cam_res.angle_deg:.2f}deg, scale={cam_res.scale:.3f}, top_drop={cam_res.top_drop:.1f}"
            ),
            (16, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 210, 255),
            1,
        )

        # Bottom panel: Traffic light crops + HSV masks (R / Y / G)
        crop_panel_h = 200
        crop_panel = np.zeros((crop_panel_h, target_w, 3), dtype=np.uint8)
        crop_panel[:] = (20, 22, 26)

        x_cursor = 16
        cell_h = 130
        cell_w = 64
        for item in crops_info[:4]:
            crop = item.get("crop")
            masks = item.get("masks")
            counts = item.get("counts", {})
            tid = item.get("track_id")
            state = item.get("state")
            if crop is None or crop.size == 0 or masks is None:
                continue

            crop_resized = cv2.resize(crop, (cell_w, cell_h))
            r_vis = cv2.cvtColor(cv2.resize(masks["red"], (cell_w, cell_h)), cv2.COLOR_GRAY2BGR)
            r_vis[:, :, :2] = 0
            y_vis = cv2.cvtColor(cv2.resize(masks["yellow"], (cell_w, cell_h)), cv2.COLOR_GRAY2BGR)
            y_vis[:, :, 0] = 0
            g_vis = cv2.cvtColor(cv2.resize(masks["green"], (cell_w, cell_h)), cv2.COLOR_GRAY2BGR)
            g_vis[:, :, 0] = 0
            g_vis[:, :, 2] = 0

            strip = np.hstack([crop_resized, r_vis, y_vis, g_vis])
            if x_cursor + strip.shape[1] + 16 > target_w:
                break

            label = (
                f"ID:{tid} {state} (R:{counts.get('red', 0)} "
                f"Y:{counts.get('yellow', 0)} G:{counts.get('green', 0)})"
            )
            cv2.putText(
                crop_panel,
                label,
                (x_cursor, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 230, 230),
                1,
            )
            crop_panel[36:36 + cell_h, x_cursor:x_cursor + strip.shape[1]] = strip
            x_cursor += strip.shape[1] + 28

        if not crops_info:
            cv2.putText(
                crop_panel,
                "No traffic light crops inspected on this frame.",
                (16, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (160, 160, 160),
                1,
            )

        dashboard = np.vstack([top_panel, info_panel, crop_panel])
        cv2.imwrite(output_file, dashboard)
        return output_file

    def _draw_hud(self, frame: np.ndarray, cam_res: CameraCheckResult) -> None:
        is_ok = cam_res.status == "OK"
        hud_color = (0, 220, 100) if is_ok else (0, 60, 255)
        bg_color = (18, 22, 28)

        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (560, 96), bg_color, -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (12, 12), (560, 96), hud_color, 2)

        header = f"CAMERA: {cam_res.status}" if is_ok else f"ALERT: {cam_res.status}"
        cv2.putText(frame, header, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, hud_color, 2)
        metrics = (
            f"Roll: {cam_res.angle_deg:+.1f} deg | Shift: {cam_res.shift_px:.1f} px "
            f"(dx={cam_res.dx:+.0f}, dy={cam_res.dy:+.0f}) | Matches: {cam_res.good_matches_count}"
        )
        cv2.putText(frame, metrics, (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)

    @staticmethod
    def transcode_to_h264(video_path: str) -> bool:
        """
        Re-encode an OpenCV mp4v video into browser-playable H.264 (yuv420p, faststart)
        using bundled imageio-ffmpeg binary if available.
        """
        try:
            import subprocess
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return False

        tmp_path = f"{video_path}.h264.tmp.mp4"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            video_path,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "15",
            "-crf",
            "25",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            tmp_path,
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            if proc.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                os.replace(tmp_path, video_path)
                return True
        except Exception as exc:
            logger.warning("H.264 transcode failed: %s", exc)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False

    def process_video(
        self,
        video_path: str,
        output_path: str,
        ground_truth_bboxes: Optional[Dict[int, List[List[int]]]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        frame_stride: int = 1,
        subsample_output: bool = False,
        imgsz: Optional[int] = None,
        transcode_h264: bool = False,
    ) -> Dict[str, Any]:
        """
        Process video, track traffic lights, monitor camera health, draw annotations/HUD,
        save output video, and return structured report.
        """
        self.camera_monitor.reset()
        stride = max(1, int(frame_stride))

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 30.0
        total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        out_fps = min(15.0, max(8.0, fps / 3.0)) if (subsample_output and stride > 1) else fps
        out = self._create_video_writer(output_path, out_fps, width, height)

        model = None
        track_classes: Optional[List[int]] = None
        if ground_truth_bboxes is None:
            model = self._ensure_model()
            names = getattr(model, "names", {})
            if isinstance(names, dict) and 9 in names and len(names) > 10:
                track_classes = [9]

        infer_size = imgsz if imgsz is not None else min(960, max(640, ((max(width, height) + 31) // 32) * 32))
        min_samples_needed = 2 if stride > 1 else 1
        min_off_samples = 3 if stride >= 30 else min_samples_needed

        track_states: Dict[int, Dict[str, Any]] = {}
        breakage_reports: List[Dict[str, Any]] = []
        occlusion_reports: List[Dict[str, Any]] = []
        camera_incidents: List[Dict[str, Any]] = []
        active_incident: Optional[Dict[str, Any]] = None
        debug_saved_events: set[str] = set()

        last_cam_res: Optional[CameraCheckResult] = None
        last_drawn_detections: List[Tuple[int, List[int], str, Tuple[int, int, int], bool]] = []
        frame_idx = 0

        try:
            while cap.isOpened():
                should_analyze = (frame_idx % stride == 0)

                if subsample_output and stride > 1 and not should_analyze:
                    grabbed = cap.grab()
                    if not grabbed:
                        break
                    frame_idx += 1
                    if progress_callback is not None:
                        progress_callback(frame_idx, total_frames_est)
                    continue

                ret, frame = cap.read()
                if not ret:
                    break

                if not should_analyze and last_cam_res is not None:
                    annotated_frame = frame.copy()
                    for tid, bbox, label, box_color, is_dashed in last_drawn_detections:
                        self._draw_detection_box(annotated_frame, bbox, label, box_color, dashed=is_dashed)
                    self._draw_hud(annotated_frame, last_cam_res)
                    out.write(annotated_frame)
                    frame_idx += 1
                    if progress_callback is not None:
                        progress_callback(frame_idx, total_frames_est)
                    continue

                # 1. Inspect camera health before traffic light state accumulation
                cam_res = self.camera_monitor.check_frame(frame, frame_idx=frame_idx)
                last_cam_res = cam_res
                camera_compromised = cam_res.status != "OK"

                # Track contiguous camera incident intervals
                if camera_compromised:
                    if active_incident is None:
                        active_incident = {
                            "event_type": cam_res.status,
                            "frame_start": frame_idx,
                            "frame_end": frame_idx,
                            "details": cam_res.to_details_dict(),
                        }
                        logger.warning(
                            "Camera incident STARTED at frame %d: %s (%s)",
                            frame_idx,
                            cam_res.status,
                            cam_res.reason,
                        )
                    elif active_incident["event_type"] == cam_res.status:
                        active_incident["frame_end"] = frame_idx
                    else:
                        camera_incidents.append(active_incident)
                        logger.info(
                            "Camera incident ENDED [%s] frames %d..%d",
                            active_incident["event_type"],
                            active_incident["frame_start"],
                            active_incident["frame_end"],
                        )
                        active_incident = {
                            "event_type": cam_res.status,
                            "frame_start": frame_idx,
                            "frame_end": frame_idx,
                            "details": cam_res.to_details_dict(),
                        }
                        logger.warning(
                            "Camera incident STARTED at frame %d: %s (%s)",
                            frame_idx,
                            cam_res.status,
                            cam_res.reason,
                        )
                else:
                    if active_incident is not None:
                        camera_incidents.append(active_incident)
                        logger.info(
                            "Camera incident ENDED [%s] frames %d..%d",
                            active_incident["event_type"],
                            active_incident["frame_start"],
                            active_incident["frame_end"],
                        )
                        active_incident = None

                # 2. Obtain traffic light bboxes (ground-truth JSON or YOLO track)
                current_bboxes_with_ids: List[Tuple[int, List[int], Optional[np.ndarray]]] = []
                if ground_truth_bboxes is not None:
                    for item in ground_truth_bboxes.get(frame_idx, []):
                        if len(item) == 5:
                            tid, x1, y1, x2, y2 = item
                            current_bboxes_with_ids.append((int(tid), [int(x1), int(y1), int(x2), int(y2)], None))
                else:
                    assert model is not None
                    track_kwargs: Dict[str, Any] = {
                        "persist": True,
                        "verbose": False,
                        "imgsz": infer_size,
                        "conf": 0.48,
                    }
                    if track_classes is not None:
                        track_kwargs["classes"] = track_classes
                    results = model.track(frame, **track_kwargs)
                    if results and results[0].boxes is not None and results[0].boxes.id is not None:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        track_ids = results[0].boxes.id.cpu().numpy()
                        masks_data = (
                            results[0].masks.data.cpu().numpy()
                            if getattr(results[0], "masks", None) is not None and results[0].masks is not None
                            else None
                        )
                        for idx_det, (box, tid) in enumerate(zip(boxes, track_ids)):
                            x1, y1, x2, y2 = map(int, box[:4])
                            det_mask = None
                            if masks_data is not None and idx_det < len(masks_data):
                                det_mask = (
                                    cv2.resize(
                                        masks_data[idx_det].astype(np.float32),
                                        (width, height),
                                        interpolation=cv2.INTER_LINEAR,
                                    )
                                    >= 0.5
                                ).astype(np.uint8) * 255
                            current_bboxes_with_ids.append((int(tid), [x1, y1, x2, y2], det_mask))

                # 3. Inspect each traffic light crop
                debug_crops_info: List[Dict[str, Any]] = []
                annotated_frame = frame.copy()
                last_drawn_detections = []
                seen_ids = {tid for tid, _, _ in current_bboxes_with_ids}
                min_seen_for_occlusion = 2 if stride > 1 else 3

                for tid, bbox, det_mask in current_bboxes_with_ids:
                    x1, y1, x2, y2 = bbox
                    fh, fw = frame.shape[:2]
                    cx1, cy1 = max(0, x1), max(0, y1)
                    cx2, cy2 = min(fw, x2), min(fh, y2)

                    crop = frame[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])
                    crop_mask = det_mask[cy1:cy2, cx1:cx2] if (det_mask is not None and cx2 > cx1 and cy2 > cy1) else None
                    state, masks, counts = self.analyzer.analyze_crop(crop, seg_mask=crop_mask)

                    if tid not in track_states:
                        new_state: Dict[str, Any] = {
                            "off_count": 0,
                            "off_samples": 0,
                            "conflict_count": 0,
                            "conflict_samples": 0,
                            "healthy_samples": 0,
                            "signal_samples": 0,
                            "seen_samples": 0,
                            "last_signal_state": "",
                            "turned_away_streak": 0,
                            "non_turned_streak": 0,
                            "missing_count": 0,
                            "missing_samples": 0,
                            "first_missing_frame": -1,
                            "occlusion_recorded": False,
                            "broken_by_occlusion": False,
                            "superseded": False,
                            "is_broken": False,
                            "broken_recorded": False,
                            "first_off_frame": -1,
                            "first_conflict_frame": -1,
                            "last_bbox": bbox,
                            "reason": "",
                        }
                        # Re-associate with any inactive track at the same spatial location
                        for old_tid, old_state in track_states.items():
                            if old_tid == tid or old_tid in seen_ids or old_state.get("superseded", False):
                                continue
                            if self._boxes_match(bbox, old_state["last_bbox"]):
                                old_state["superseded"] = True
                                new_state["signal_samples"] = old_state.get("signal_samples", 0)
                                new_state["seen_samples"] = old_state.get("seen_samples", 0)
                                new_state["last_signal_state"] = old_state.get("last_signal_state", "")
                                new_state["occlusion_recorded"] = old_state.get("occlusion_recorded", False)
                                if old_state.get("is_broken", False):
                                    new_state["is_broken"] = True
                                    new_state["broken_recorded"] = old_state.get("broken_recorded", False)
                                    new_state["broken_by_occlusion"] = old_state.get("broken_by_occlusion", False)
                                    new_state["reason"] = old_state.get("reason", "")
                                break
                        track_states[tid] = new_state

                    t_state = track_states[tid]
                    t_state["last_bbox"] = bbox
                    t_state["seen_samples"] += 1
                    t_state["missing_count"] = 0
                    t_state["missing_samples"] = 0
                    t_state["first_missing_frame"] = -1

                    if state in ("RED", "YELLOW", "GREEN", "RED+ARROW", "GREEN+ARROW"):
                        t_state["signal_samples"] += 1
                        t_state["last_signal_state"] = state

                    # A confirmed front-facing traffic light cannot physically turn sideways during a
                    # momentary dark blink phase; treat transient TURNED_AWAY gaps as OFF instead.
                    if state == "TURNED_AWAY" and t_state["signal_samples"] >= 2:
                        state = "OFF"

                    # Temporal hysteresis for sideways/turned-away housings so passing pedestrians
                    # uncovering colored asphalt behind the housing do not cause transient flips.
                    if state == "TURNED_AWAY":
                        t_state["turned_away_streak"] += 1
                        t_state["non_turned_streak"] = 0
                    else:
                        t_state["non_turned_streak"] += 1
                        if t_state["turned_away_streak"] >= 3 and t_state["non_turned_streak"] < 3:
                            state = "TURNED_AWAY"
                        elif t_state["non_turned_streak"] >= 3:
                            t_state["turned_away_streak"] = 0

                    # Suspend traffic light fault accumulation when camera is compromised
                    if not camera_compromised:
                        if state == "OFF":
                            if t_state["off_count"] == 0:
                                t_state["first_off_frame"] = frame_idx
                            t_state["off_count"] += stride
                            t_state["off_samples"] += 1
                            t_state["conflict_count"] = 0
                            t_state["conflict_samples"] = 0
                            t_state["healthy_samples"] = 0
                        elif state == "CONFLICT":
                            if t_state["conflict_count"] == 0:
                                t_state["first_conflict_frame"] = frame_idx
                            t_state["conflict_count"] += stride
                            t_state["conflict_samples"] += 1
                            t_state["off_count"] = 0
                            t_state["off_samples"] = 0
                            t_state["healthy_samples"] = 0
                        elif state == "TURNED_AWAY":
                            # Sideways/back-facing housing: neither healthy signal nor broken OFF
                            t_state["off_count"] = 0
                            t_state["off_samples"] = 0
                            t_state["conflict_count"] = 0
                            t_state["conflict_samples"] = 0
                        else:
                            t_state["off_count"] = 0
                            t_state["off_samples"] = 0
                            t_state["conflict_count"] = 0
                            t_state["conflict_samples"] = 0
                            t_state["healthy_samples"] += 1
                            if t_state["is_broken"] and t_state.get("broken_by_occlusion", False) and t_state["healthy_samples"] >= 2:
                                t_state["is_broken"] = False
                                t_state["broken_by_occlusion"] = False
                            elif t_state["is_broken"] and t_state["healthy_samples"] >= 3:
                                t_state["is_broken"] = False

                        if not t_state["is_broken"]:
                            if (
                                t_state["off_count"] > self.off_threshold_frames
                                and t_state["off_samples"] >= min_off_samples
                            ):
                                t_state["is_broken"] = True
                                t_state["reason"] = (
                                    f"OFF state persisted for {t_state['off_count']} frames "
                                    f"(> {self.off_threshold_frames})"
                                )
                            elif (
                                t_state["conflict_count"] > self.conflict_threshold_frames
                                and t_state["conflict_samples"] >= min_samples_needed
                            ):
                                t_state["is_broken"] = True
                                t_state["reason"] = (
                                    f"CONFLICT state persisted for {t_state['conflict_count']} frames "
                                    f"(> {self.conflict_threshold_frames})"
                                )

                        if t_state["is_broken"] and not t_state["broken_recorded"]:
                            t_state["broken_recorded"] = True
                            start_f = (
                                t_state["first_off_frame"]
                                if t_state["off_count"] > self.off_threshold_frames
                                else t_state["first_conflict_frame"]
                            )
                            report_entry = {
                                "track_id": tid,
                                "frame_start": start_f,
                                "bbox": list(t_state["last_bbox"]),
                                "reason": t_state["reason"],
                            }
                            breakage_reports.append(report_entry)
                            logger.warning(
                                "Traffic light BROKEN detected: track_id=%d frame_start=%d reason=%s",
                                tid,
                                start_f,
                                t_state["reason"],
                            )

                    is_broken = t_state["is_broken"]
                    is_tilted = bool(counts.get("tilted", False))
                    is_tilt_warn = bool(counts.get("tilt_warn", False))
                    is_obscured = bool(counts.get("obscured_fault", False))
                    dmg_tag = counts.get("damage_tag") or "TILTED"
                    if camera_compromised:
                        color = (0, 165, 255)
                        label = f"ID:{tid} PAUSED (CAM {cam_res.status})"
                    elif is_broken:
                        color = (0, 0, 255)
                        label = f"ID:{tid} BROKEN ({state})"
                    elif is_tilted or is_obscured:
                        color = (0, 0, 255)
                        label = f"ID:{tid} BROKEN: {state} ({dmg_tag} {counts.get('tilt_deg', 0):.0f}deg)"
                    elif is_tilt_warn:
                        color = (0, 165, 255)
                        label = f"ID:{tid} {state} (TILTED {counts.get('tilt_deg', 0):.0f}deg)"
                    elif state == "TURNED_AWAY":
                        color = (0, 180, 230)
                        label = f"ID:{tid} TURNED_AWAY"
                    else:
                        color = (0, 220, 80)
                        label = f"ID:{tid} OK ({state})"

                    last_drawn_detections.append((tid, bbox, label, color, False))
                    self._draw_detection_box(annotated_frame, bbox, label, color, dashed=False)

                    if self.debug:
                        debug_crops_info.append(
                            {
                                "track_id": tid,
                                "state": state,
                                "crop": crop,
                                "masks": masks,
                                "counts": counts,
                            }
                        )

                # 3b. Highlight previously observed stationary traffic lights when occluded/missing
                for tid, t_state in track_states.items():
                    if tid in seen_ids or t_state.get("superseded", False):
                        continue
                    if t_state.get("seen_samples", 0) < min_seen_for_occlusion:
                        continue

                    occ_bbox = t_state["last_bbox"]
                    if camera_compromised:
                        occ_color = (0, 165, 255)
                        occ_label = f"ID:{tid} PAUSED (CAM {cam_res.status})"
                    else:
                        if t_state["missing_count"] == 0:
                            t_state["first_missing_frame"] = frame_idx
                        t_state["missing_count"] += stride
                        t_state["missing_samples"] += 1
                        t_state["healthy_samples"] = 0

                        persist_occ = (
                            t_state["missing_count"] > self.off_threshold_frames
                            and t_state["missing_samples"] >= min_off_samples
                        )
                        if persist_occ:
                            if not t_state["occlusion_recorded"]:
                                t_state["occlusion_recorded"] = True
                                t_state["is_broken"] = True
                                t_state["broken_by_occlusion"] = True
                                occ_reason = (
                                    f"OCCLUDED / NOT VISIBLE for {t_state['missing_count']} frames "
                                    f"(> {self.off_threshold_frames})"
                                )
                                t_state["reason"] = occ_reason
                                occ_entry = {
                                    "track_id": tid,
                                    "frame_start": t_state["first_missing_frame"],
                                    "bbox": list(occ_bbox),
                                    "reason": occ_reason,
                                    "event_type": "TRAFFIC_LIGHT_OCCLUDED",
                                }
                                breakage_reports.append(occ_entry)
                                occlusion_reports.append(occ_entry)
                                logger.warning(
                                    "Traffic light OCCLUDED/MISSING: track_id=%d frame_start=%d reason=%s",
                                    tid,
                                    t_state["first_missing_frame"],
                                    occ_reason,
                                )
                            occ_color = (0, 0, 255)
                            occ_label = f"ID:{tid} OCCLUDED ({t_state.get('last_signal_state') or 'MISSING'})"
                        else:
                            occ_color = (0, 165, 255)
                            occ_label = f"ID:{tid} OCCLUDED (HIDDEN)"

                    self._draw_detection_box(annotated_frame, occ_bbox, occ_label, occ_color, dashed=True)
                    last_drawn_detections.append((tid, occ_bbox, occ_label, occ_color, True))

                # 4. Draw HUD and write output frame
                self._draw_hud(annotated_frame, cam_res)
                out.write(annotated_frame)

                # 5. Save diagnostic debug dashboard on anomalies & keyframes
                if self.debug:
                    is_first_anomaly = camera_compromised and cam_res.status not in debug_saved_events
                    if is_first_anomaly or (frame_idx % max(stride, 45) == 0):
                        debug_saved_events.add(cam_res.status)
                        dash_path = os.path.join(
                            self.debug_dir,
                            f"dashboard_f{frame_idx:04d}_{cam_res.status.lower()}.png",
                        )
                        self.save_debug_dashboard(frame, cam_res, debug_crops_info, dash_path)

                frame_idx += 1
                if progress_callback is not None:
                    progress_callback(frame_idx, total_frames_est)

            if active_incident is not None:
                camera_incidents.append(active_incident)
                logger.info(
                    "Camera incident ENDED [%s] frames %d..%d",
                    active_incident["event_type"],
                    active_incident["frame_start"],
                    active_incident["frame_end"],
                )
        finally:
            cap.release()
            out.release()

        if transcode_h264:
            self.transcode_to_h264(output_path)

        report = {
            "video_path": video_path,
            "output_path": output_path,
            "total_frames": frame_idx,
            "fps": fps,
            "frame_stride": stride,
            "traffic_light_breakages": breakage_reports,
            "occlusion_events": occlusion_reports,
            "camera_incidents": camera_incidents,
            "summary": {
                "broken_traffic_lights_count": len(breakage_reports),
                "occlusion_events_count": len(occlusion_reports),
                "camera_incidents_count": len(camera_incidents),
                "camera_ok": len(camera_incidents) == 0,
                "tracked_lights_count": sum(1 for t in track_states.values() if not t.get("superseded")),
            },
        }
        return report
