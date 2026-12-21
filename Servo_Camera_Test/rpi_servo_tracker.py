#!/usr/bin/env python3
"""
Standalone Raspberry Pi 180-Degree Servo Camera Tracker & 90-Degree QR Scanner
==============================================================================
Bench/flight-rig hardware test for migrating ADDC from a fixed 2-camera setup
(25 deg oblique discovery + 90 deg downward QR) to a single servo-pitched USB
webcam (0..180 deg) WITHOUT modifying Mission_Simulation or requiring MAVROS.

Mechanical Mounting Convention (Recommended):
  - Command servo to 90 deg (--calibrate-90) before tightening the servo horn.
  - Mount the camera so that:
      *   0 deg = Camera pointing straight FORWARD (horizon)
      *  25 deg = Default oblique DISCOVERY angle (matches mission.yaml)
      *  90 deg = Camera pointing straight DOWN (nadir) for QR scanning
      * 180 deg = Camera pointing BACKWARD (allows overshoot tracking past 90 deg!)
  - If your servo is mounted on the opposite side of the bracket, press 'I' in
    the VNC window (or pass --invert) to flip rotation direction live.

VNC Viewer Controls (click the OpenCV video window first):
  [T]       : Return to active ORANGE TRACKING mode
  [Q]       : Lock servo to 90 deg DOWNWARD mode for QR scanning
  [D]       : Move servo to 25 deg DISCOVERY angle
  [I]       : Invert servo direction live (fixes upside-down/opposite mount)
  [A]       : Toggle tracking axis: Vertical Pitch (Y) <-> Horizontal Pan (X)
  [S]       : Toggle automatic 0..180 deg search sweep when target is lost
  [R]       : Reset HSV orange filter back to default range
  [LeftClick]: Click an orange object in the video feed to auto-tune HSV around it
  [+ / -]   : Manually nudge servo angle by +/- 2 deg (when in manual/QR hold)
  [ESC / X] : Safely park servo and quit
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Servo Hardware Abstraction (Pi 5 lgpio/gpiozero, Pi 4 pigpio, RPi.GPIO, Sim)
# ---------------------------------------------------------------------------

class ServoController:
    """Drives a 180-degree hobby servo (50 Hz, 500..2500 us pulse width)."""

    def __init__(
        self,
        pin: int = 18,
        min_pulse_us: int = 500,
        max_pulse_us: int = 2500,
        min_angle: float = 0.0,
        max_angle: float = 180.0,
        initial_angle: float = 25.0,
        backend: str = "auto",
        dry_run: bool = False,
    ) -> None:
        self.pin = pin
        self.min_pulse_us = min_pulse_us
        self.max_pulse_us = max_pulse_us
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.angle = self._clamp(initial_angle)
        self._last_written_angle: Optional[float] = None
        self.backend_name = "dry-run"
        self._driver = None
        self._cleanup_fn = None

        if not dry_run:
            self._init_backend(backend)
        self.set_angle(self.angle, force=True)

    def _clamp(self, angle: float) -> float:
        return max(self.min_angle, min(self.max_angle, float(angle)))

    def _angle_to_pulse_us(self, angle: float) -> float:
        ratio = angle / 180.0
        return self.min_pulse_us + ratio * (self.max_pulse_us - self.min_pulse_us)

    def _init_backend(self, requested: str) -> None:
        order = (
            [requested]
            if requested != "auto"
            else ["pigpio", "gpiozero", "rpigpio"]
        )
        errors = []

        for candidate in order:
            try:
                if candidate == "pigpio":
                    import pigpio  # type: ignore

                    pi = pigpio.pi()
                    if not pi.connected:
                        raise RuntimeError("pigpiod daemon not running (run: sudo systemctl start pigpiod)")
                    self._driver = pi
                    self.backend_name = "pigpio (DMA hardware-timed)"
                    self._cleanup_fn = lambda: (
                        pi.set_servo_pulsewidth(self.pin, 0),
                        pi.stop(),
                    )
                    return

                if candidate == "gpiozero":
                    from gpiozero import Servo  # type: ignore

                    # Try PiGPIOFactory first if pigpiod is active, else default (lgpio on Pi 5 / Bookworm)
                    factory = None
                    factory_label = "default/lgpio"
                    try:
                        from gpiozero.pins.pigpio import PiGPIOFactory  # type: ignore

                        test_factory = PiGPIOFactory()
                        factory = test_factory
                        factory_label = "PiGPIOFactory"
                    except Exception:
                        factory = None

                    init_val = max(-1.0, min(1.0, (self.angle / 90.0) - 1.0))
                    servo = Servo(
                        self.pin,
                        initial_value=init_val,
                        min_pulse_width=self.min_pulse_us / 1_000_000.0,
                        max_pulse_width=self.max_pulse_us / 1_000_000.0,
                        pin_factory=factory,
                    )
                    self._driver = servo
                    self.backend_name = f"gpiozero ({factory_label})"
                    self._cleanup_fn = servo.close
                    return

                if candidate == "rpigpio":
                    import RPi.GPIO as GPIO  # type: ignore

                    GPIO.setwarnings(False)
                    GPIO.setmode(GPIO.BCM)
                    GPIO.setup(self.pin, GPIO.OUT)
                    pwm = GPIO.PWM(self.pin, 50)  # 50 Hz = 20 ms period
                    pwm.start(0)
                    self._driver = pwm
                    self.backend_name = "RPi.GPIO (50Hz software PWM)"
                    self._cleanup_fn = lambda: (
                        pwm.ChangeDutyCycle(0),
                        pwm.stop(),
                        GPIO.cleanup(self.pin),
                    )
                    return

            except Exception as exc:
                errors.append(f"{candidate}: {exc}")

        if requested != "auto":
            raise RuntimeError(f"Failed to initialize servo backend '{requested}': {'; '.join(errors)}")

        print(
            "[WARN] No Raspberry Pi GPIO backend available ("
            + " | ".join(errors)
            + "). Falling back to DRY-RUN simulated servo.",
            file=sys.stderr,
        )
        self.backend_name = "dry-run (simulated)"

    def set_angle(self, angle: float, deadband_deg: float = 0.45, force: bool = False) -> float:
        target = self._clamp(angle)
        if (
            not force
            and self._last_written_angle is not None
            and abs(target - self._last_written_angle) < deadband_deg
        ):
            return self.angle

        self.angle = target
        self._last_written_angle = target
        pulse_us = self._angle_to_pulse_us(target)

        if self.backend_name.startswith("pigpio"):
            self._driver.set_servo_pulsewidth(self.pin, pulse_us)
        elif self.backend_name.startswith("gpiozero"):
            self._driver.value = max(-1.0, min(1.0, (target / 90.0) - 1.0))
        elif self.backend_name.startswith("RPi.GPIO"):
            # Duty cycle % out of 20,000 us period
            duty = (pulse_us / 20_000.0) * 100.0
            self._driver.ChangeDutyCycle(duty)

        return self.angle

    def close(self) -> None:
        if self._cleanup_fn is not None:
            try:
                self._cleanup_fn()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Vision: Orange Object Detector + QR Code Scanner
# ---------------------------------------------------------------------------

@dataclass
class OrangeDetection:
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    area: float
    touching_edge: bool


class OrangeDetector:
    """HSV orange detector derived from Mission_Simulation/vision.py with real-webcam filtering."""

    DEFAULT_LOW = np.array([4, 115, 70], dtype=np.uint8)
    DEFAULT_HIGH = np.array([26, 255, 255], dtype=np.uint8)

    def __init__(self, min_area: float = 250.0) -> None:
        self.min_area = min_area
        self.hsv_low = self.DEFAULT_LOW.copy()
        self.hsv_high = self.DEFAULT_HIGH.copy()
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset_hsv(self) -> None:
        self.hsv_low = self.DEFAULT_LOW.copy()
        self.hsv_high = self.DEFAULT_HIGH.copy()

    def calibrate_from_patch(self, bgr_frame: np.ndarray, x: int, y: int, radius: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        h_img, w_img = bgr_frame.shape[:2]
        x0, x1 = max(0, x - radius), min(w_img, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h_img, y + radius + 1)
        patch = bgr_frame[y0:y1, x0:x1]
        hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        median = np.median(hsv_patch.reshape(-1, 3), axis=0)
        h_med, s_med, v_med = int(median[0]), int(median[1]), int(median[2])

        self.hsv_low = np.array(
            [max(0, h_med - 12), max(60, s_med - 65), max(45, v_med - 75)],
            dtype=np.uint8,
        )
        self.hsv_high = np.array(
            [min(179, h_med + 12), 255, 255],
            dtype=np.uint8,
        )
        return self.hsv_low, self.hsv_high

    def detect(self, bgr_frame: np.ndarray) -> Tuple[Optional[OrangeDetection], np.ndarray]:
        blurred = cv2.GaussianBlur(bgr_frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_low, self.hsv_high)

        # Also capture deep red-orange wrap-around near Hue 0..3 when using default orange range
        if self.hsv_low[0] <= 6:
            wrap_mask = cv2.inRange(
                hsv,
                np.array([174, int(self.hsv_low[1]), int(self.hsv_low[2])], dtype=np.uint8),
                np.array([179, 255, 255], dtype=np.uint8),
            )
            mask = cv2.bitwise_or(mask, wrap_mask)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = bgr_frame.shape[:2]
        edge_margin = 12

        best = None
        best_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 8 or h < 8 or not (0.15 < (w / h) < 8.0) or (area / (w * h)) < 0.25:
                continue
            if area > best_area:
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = float(M["m10"] / M["m00"])
                    cy = float(M["m01"] / M["m00"])
                else:
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                touching = (
                    x <= edge_margin
                    or y <= edge_margin
                    or (x + w) >= (w_img - edge_margin)
                    or (y + h) >= (h_img - edge_margin)
                )
                best = OrangeDetection(cx=cx, cy=cy, bbox=(x, y, w, h), area=area, touching_edge=touching)
                best_area = area

        return best, mask


class LightweightQRScanner:
    """Uses WeChat QR if opencv-contrib + weights exist in ../QR_Scanning, else OpenCV QRCodeDetector."""

    def __init__(self) -> None:
        self.backend_name = "OpenCV QRCodeDetector"
        self._wechat = None
        self._cv_qr = cv2.QRCodeDetector()

        repo_models = Path(__file__).resolve().parents[1] / "QR_Scanning" / "wechat_models"
        model_files = ("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel")
        if hasattr(cv2, "wechat_qrcode") and all((repo_models / f).is_file() for f in model_files):
            try:
                self._wechat = cv2.wechat_qrcode.WeChatQRCode(
                    str(repo_models / "detect.prototxt"),
                    str(repo_models / "detect.caffemodel"),
                    str(repo_models / "sr.prototxt"),
                    str(repo_models / "sr.caffemodel"),
                )
                self.backend_name = "WeChatQRCode (QR_Scanning models)"
            except Exception:
                self._wechat = None

    def detect(self, frame: np.ndarray) -> Tuple[str, Optional[np.ndarray]]:
        if self._wechat is not None:
            texts, points = self._wechat.detectAndDecode(frame)
            if texts and points:
                pts = np.asarray(points[0], dtype=np.float32).reshape(-1, 2)
                return texts[0], pts

        try:
            ok, decoded_info, points, _ = self._cv_qr.detectAndDecodeMulti(frame)
            if ok and points is not None and len(points) > 0:
                pts = np.asarray(points[0], dtype=np.float32).reshape(-1, 2)
                text = decoded_info[0] if decoded_info and len(decoded_info) > 0 else ""
                return text, pts
        except cv2.error:
            pass

        return "", None


# ---------------------------------------------------------------------------
# Closed-Loop Servo Tracker & Edge-Departure Recovery State Machine
# ---------------------------------------------------------------------------

class ServoTrackerStateMachine:
    """
    Modes:
      - TRACK_ORANGE : Closed-loop lock-on to orange target + edge-departure recovery.
      - QR_SCAN_90   : Servo slews/locks to 90 deg downward nadir to scan QR code.
      - HOLD_MANUAL  : Hold fixed user-requested angle (e.g., 25 deg discovery check).
    """

    def __init__(
        self,
        discovery_angle: float = 25.0,
        qr_down_angle: float = 90.0,
        axis: str = "y",
        invert: bool = False,
        kp_deg: float = 7.5,
        kd_deg: float = 2.0,
        deadband_norm: float = 0.06,
        edge_zone_norm: float = 0.62,
        edge_boost: float = 1.85,
        max_step_deg: float = 10.0,
        coast_duration_s: float = 1.6,
        auto_qr_near_down: bool = True,
        auto_sweep: bool = False,
    ) -> None:
        self.discovery_angle = discovery_angle
        self.qr_down_angle = qr_down_angle
        self.axis = axis  # 'y' = vertical pitch (forward -> 90 deg down), 'x' = horizontal pan
        self.invert = invert
        self.kp_deg = kp_deg
        self.kd_deg = kd_deg
        self.deadband_norm = deadband_norm
        self.edge_zone_norm = edge_zone_norm
        self.edge_boost = edge_boost
        self.max_step_deg = max_step_deg
        self.coast_duration_s = coast_duration_s
        self.auto_qr_near_down = auto_qr_near_down
        self.auto_sweep = auto_sweep

        self.mode = "TRACK_ORANGE"
        self.status_label = "SEARCHING"
        self.prev_err: Optional[float] = None
        self.last_seen_time = -math.inf
        self.last_exit_dir = 0.0  # -1 or +1 servo direction when object leaves view
        self.last_err_norm = 0.0
        self.sweep_dir = 1.0

        self.qr_candidate = ""
        self.qr_hits = 0
        self.qr_confirmed = ""

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.prev_err = None

    def update(
        self,
        now: float,
        current_angle: float,
        detection: Optional[OrangeDetection],
        frame_w: int,
        frame_h: int,
    ) -> float:
        # 1. Fixed 90-degree QR scan mode (smooth slew to 90 deg so bracket doesn't slam)
        if self.mode == "QR_SCAN_90":
            self.status_label = f"QR SCAN LOCK ({self.qr_down_angle:.0f} deg)"
            diff = self.qr_down_angle - current_angle
            step = max(-8.0, min(8.0, diff))
            return current_angle + step

        if self.mode == "HOLD_MANUAL":
            self.status_label = f"MANUAL HOLD ({current_angle:.1f} deg)"
            return current_angle

        # 2. Active Orange Tracking Mode
        if detection is not None:
            # Normalized image error in [-1.0, +1.0]
            # For vertical pitch ('y'): +err means object is in LOWER half of image -> tilt further DOWN (+angle)
            # For horizontal pan ('x'): +err means object is in RIGHT half of image
            if self.axis == "y":
                err = (detection.cy - (frame_h / 2.0)) / (frame_h / 2.0)
            else:
                err = (detection.cx - (frame_w / 2.0)) / (frame_w / 2.0)

            sign = -1.0 if self.invert else 1.0
            d_err = 0.0 if self.prev_err is None else (err - self.prev_err)
            self.prev_err = err
            self.last_seen_time = now
            self.last_err_norm = err

            # Record which direction the servo must move if the object exits the frame
            if abs(err) > 0.15:
                self.last_exit_dir = math.copysign(1.0, sign * err)

            if abs(err) <= self.deadband_norm:
                self.status_label = "LOCKED ON TARGET"
                return current_angle

            # Boost gain when object is approaching/touching the edge of the camera view
            leaving_view = abs(err) >= self.edge_zone_norm or detection.touching_edge
            gain_mult = self.edge_boost if leaving_view else 1.0
            self.status_label = "EDGE BOOST (KEEP IN VIEW)" if leaving_view else "TRACKING ORANGE"

            delta = sign * (self.kp_deg * gain_mult * err + self.kd_deg * d_err)
            delta = max(-self.max_step_deg, min(self.max_step_deg, delta))
            return current_angle + delta

        # 3. Target Not Currently Visible -> Re-acquire in Exit Direction!
        self.prev_err = None
        lost_age = now - self.last_seen_time

        if lost_age <= self.coast_duration_s and self.last_exit_dir != 0.0:
            # Object just left the camera's FOV: rotate servo in the exit direction to catch it
            coast_speed = 3.8 if abs(self.last_err_norm) >= 0.45 else 2.2
            next_angle = current_angle + self.last_exit_dir * coast_speed
            self.status_label = (
                f"EXIT RECOVERY ({'+' if self.last_exit_dir > 0 else '-'} dir)"
            )
            return next_angle

        if self.auto_sweep:
            self.status_label = "AUTO-SWEEP SEARCH"
            next_angle = current_angle + self.sweep_dir * 1.8
            if next_angle >= 175.0:
                self.sweep_dir = -1.0
            elif next_angle <= 5.0:
                self.sweep_dir = 1.0
            return next_angle

        self.status_label = "TARGET LOST (HOLDING)"
        return current_angle

    def register_qr(self, payload: str, confirm_needed: int = 3) -> None:
        if not payload:
            return
        if payload == self.qr_candidate:
            self.qr_hits += 1
        else:
            self.qr_candidate = payload
            self.qr_hits = 1
        if self.qr_hits >= confirm_needed:
            self.qr_confirmed = payload


# ---------------------------------------------------------------------------
# VNC HUD Overlay Drawing
# ---------------------------------------------------------------------------

def draw_hud(
    frame: np.ndarray,
    servo: ServoController,
    tracker: ServoTrackerStateMachine,
    detector: OrangeDetector,
    detection: Optional[OrangeDetection],
    qr_text: str,
    qr_pts: Optional[np.ndarray],
    fps: float,
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    cx_mid, cy_mid = w // 2, h // 2

    # Outer edge-departure zone boundary
    ex_x = int((w / 2) * (1.0 - tracker.edge_zone_norm))
    ex_y = int((h / 2) * (1.0 - tracker.edge_zone_norm))
    cv2.rectangle(vis, (ex_x, ex_y), (w - ex_x, h - ex_y), (60, 60, 60), 1)

    # Center lock-on deadband reticle
    db_x = int((w / 2) * tracker.deadband_norm)
    db_y = int((h / 2) * tracker.deadband_norm)
    cv2.rectangle(vis, (cx_mid - db_x, cy_mid - db_y), (cx_mid + db_x, cy_mid + db_y), (180, 180, 180), 1)
    cv2.line(vis, (cx_mid - 14, cy_mid), (cx_mid + 14, cy_mid), (200, 200, 200), 1)
    cv2.line(vis, (cx_mid, cy_mid - 14), (cx_mid, cy_mid + 14), (200, 200, 200), 1)

    # Draw Orange Detection
    if detection is not None:
        x, y, bw, bh = detection.bbox
        box_color = (0, 140, 255) if not detection.touching_edge else (0, 0, 255)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), box_color, 2)
        pt = (int(detection.cx), int(detection.cy))
        cv2.circle(vis, pt, 6, (0, 255, 255), -1)
        cv2.arrowedLine(vis, (cx_mid, cy_mid), pt, box_color, 2, tipLength=0.15)
        cv2.putText(
            vis,
            f"ORANGE ({int(detection.area)} px)",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            box_color,
            2,
        )

    # Draw QR Detection
    if qr_pts is not None:
        poly = qr_pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [poly], True, (0, 255, 0), 3)
        label = f"QR: {qr_text}" if qr_text else "QR LOCALIZED"
        cv2.putText(
            vis,
            label,
            (int(poly[0, 0, 0]), max(24, int(poly[0, 0, 1]) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

    # Top Translucent Telemetry Banner
    banner_h = 84
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

    status_color = (0, 230, 118) if "LOCKED" in tracker.status_label or "QR" in tracker.status_label else (0, 190, 255)
    if "LOST" in tracker.status_label or "EXIT" in tracker.status_label:
        status_color = (80, 120, 255)

    cv2.putText(
        vis,
        f"SERVO: {servo.angle:5.1f} deg  |  {tracker.status_label}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
    )
    axis_name = "PITCH (Y: 0=Fwd, 90=Down)" if tracker.axis == "y" else "PAN (X: Left/Right)"
    cv2.putText(
        vis,
        f"Axis: {axis_name} | Inv: {tracker.invert} | Sweep: {tracker.auto_sweep} | {fps:4.1f} FPS",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
    )
    qr_banner = (
        f"CONFIRMED QR: {tracker.qr_confirmed}"
        if tracker.qr_confirmed
        else (f"QR Candidate: '{tracker.qr_candidate}' ({tracker.qr_hits}/3)" if tracker.qr_candidate else "QR: waiting (active near 90 deg or press [Q])")
    )
    cv2.putText(
        vis,
        f"{qr_banner}  |  GPIO{servo.pin} [{servo.backend_name}]",
        (12, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (120, 255, 160) if tracker.qr_confirmed else (190, 190, 190),
        1,
    )

    # Bottom 0..180 Degree Servo Gauge Bar
    bar_x0, bar_x1 = 20, w - 20
    bar_y = h - 34
    cv2.rectangle(vis, (bar_x0, bar_y - 6), (bar_x1, bar_y + 6), (45, 45, 45), -1)

    def angle_to_x(deg: float) -> int:
        return int(bar_x0 + (deg / 180.0) * (bar_x1 - bar_x0))

    # Markers for 0 (Fwd), 25 (Discovery), 90 (QR Down), 180 (Aft)
    for mark_deg, label, col in [
        (0, "0 Fwd", (170, 170, 170)),
        (tracker.discovery_angle, f"{int(tracker.discovery_angle)} Disc", (0, 180, 255)),
        (tracker.qr_down_angle, f"{int(tracker.qr_down_angle)} QR-Down", (0, 255, 120)),
        (180, "180", (170, 170, 170)),
    ]:
        mx = angle_to_x(mark_deg)
        cv2.line(vis, (mx, bar_y - 10), (mx, bar_y + 10), col, 2)
        cv2.putText(vis, label, (max(4, mx - 22), bar_y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)

    cur_x = angle_to_x(servo.angle)
    cv2.circle(vis, (cur_x, bar_y), 8, (0, 255, 255), -1)
    cv2.circle(vis, (cur_x, bar_y), 8, (20, 20, 20), 2)

    cv2.putText(
        vis,
        "Keys: [T]rack  [Q]R-90deg  [D]isc-25deg  [I]nvert  [A]xis  [S]weep  [Click]PickOrange  [ESC]Quit",
        (12, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (215, 215, 215),
        1,
    )
    return vis


# ---------------------------------------------------------------------------
# Camera Opening Helper (Linux V4L2 friendly for Raspberry Pi USB Webcams)
# ---------------------------------------------------------------------------

def open_webcam(camera_arg: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    source: int | str = int(camera_arg) if camera_arg.isdigit() else camera_arg
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(source, backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam '{camera_arg}'. Check 'ls /dev/video*' or 'v4l2-ctl --list-devices'."
        )

    # Prefer MJPEG on Raspberry Pi USB 2.0/3.0 buses for low CPU and smooth VNC display
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone RPi 180-deg Servo Camera Orange Tracker & 90-deg QR Scanner"
    )
    parser.add_argument("--camera", default="0", help="Webcam index (0, 1) or path (/dev/video0)")
    parser.add_argument("--width", type=int, default=640, help="Capture width (640 recommended for smooth VNC)")
    parser.add_argument("--height", type=int, default=480, help="Capture height (480 recommended for smooth VNC)")
    parser.add_argument("--fps", type=int, default=30, help="Target webcam FPS")
    parser.add_argument("--gpio-pin", type=int, default=18, help="BCM GPIO pin for servo signal (default: GPIO 18 / Physical Pin 12)")
    parser.add_argument("--servo-backend", choices=["auto", "pigpio", "gpiozero", "rpigpio"], default="auto")
    parser.add_argument("--min-pulse", type=int, default=500, help="Servo pulse width in us at 0 deg (default: 500)")
    parser.add_argument("--max-pulse", type=int, default=2500, help="Servo pulse width in us at 180 deg (default: 2500)")
    parser.add_argument("--discovery-angle", type=float, default=25.0, help="Initial oblique discovery angle in deg (default: 25)")
    parser.add_argument("--qr-angle", type=float, default=90.0, help="Downward QR scan angle in deg (default: 90)")
    parser.add_argument("--axis", choices=["y", "x"], default="y", help="'y' = vertical pitch tilt (default), 'x' = horizontal pan")
    parser.add_argument("--invert", action="store_true", help="Invert servo rotation direction")
    parser.add_argument("--flip-camera", action="store_true", help="Rotate webcam image 180 deg if camera is mounted upside down")
    parser.add_argument("--kp", type=float, default=7.5, help="Proportional servo tracking gain (deg per full-frame error)")
    parser.add_argument("--min-area", type=float, default=250.0, help="Minimum orange contour area in pixels")
    parser.add_argument("--auto-sweep", action="store_true", help="Sweep 0..180 deg automatically if target remains lost")
    parser.add_argument("--show-mask", action="store_true", help="Also show binary HSV orange mask window")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI windows (SSH-only console test)")
    parser.add_argument("--dry-run", action="store_true", help="Simulate servo commands without touching Raspberry Pi GPIO")
    parser.add_argument(
        "--calibrate-90",
        action="store_true",
        help="Move servo to 90 deg neutral and wait so you can attach the camera horn pointing straight down",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    servo = ServoController(
        pin=args.gpio_pin,
        min_pulse_us=args.min_pulse,
        max_pulse_us=args.max_pulse,
        initial_angle=args.qr_angle if args.calibrate_90 else args.discovery_angle,
        backend=args.servo_backend,
        dry_run=args.dry_run,
    )
    print(f"[INFO] Servo initialized on BCM GPIO {args.gpio_pin} via {servo.backend_name} at {servo.angle:.1f} deg")

    if args.calibrate_90:
        print(
            f"\n[CALIBRATION] Servo is holding {args.qr_angle:.1f} deg (neutral).\n"
            "Attach your camera horn pointing STRAIGHT DOWN (90 deg nadir), then press Enter (or Ctrl+C) to exit."
        )
        try:
            input()
        except KeyboardInterrupt:
            pass
        finally:
            servo.close()
        return 0

    cap = open_webcam(args.camera, args.width, args.height, args.fps)
    detector = OrangeDetector(min_area=args.min_area)
    qr_scanner = LightweightQRScanner()
    tracker = ServoTrackerStateMachine(
        discovery_angle=args.discovery_angle,
        qr_down_angle=args.qr_angle,
        axis=args.axis,
        invert=args.invert,
        kp_deg=args.kp,
        auto_sweep=args.auto_sweep,
    )

    print(f"[INFO] QR backend: {qr_scanner.backend_name}")
    print("[INFO] Starting tracking loop. Focus the VNC OpenCV window for keyboard shortcuts (ESC to quit).")

    win_name = "ADDC Single-Camera Servo Tracker (VNC)"
    latest_frame: Optional[np.ndarray] = None

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and latest_frame is not None:
            low, high = detector.calibrate_from_patch(latest_frame, x, y)
            print(f"[HSV] Tuned orange HSV from click ({x}, {y}) -> low={low.tolist()}, high={high.tolist()}")

    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win_name, on_mouse)

    fps_ema = float(args.fps)
    prev_t = time.monotonic()
    qr_frame_divider = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Dropped webcam frame; retrying...", file=sys.stderr)
                time.sleep(0.02)
                continue

            if args.flip_camera:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            latest_frame = frame

            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now
            fps_ema = 0.88 * fps_ema + 0.12 * (1.0 / dt)

            # 1. Detect orange target
            detection, mask = detector.detect(frame)

            # 2. Update servo angle controller
            next_angle = tracker.update(
                now=now,
                current_angle=servo.angle,
                detection=detection,
                frame_w=frame.shape[1],
                frame_h=frame.shape[0],
            )
            servo.set_angle(next_angle)

            # 3. Run QR detection when in 90-deg QR mode OR automatically when camera is pitched near 90 deg
            qr_text, qr_pts = "", None
            near_down = abs(servo.angle - tracker.qr_down_angle) <= 22.0
            qr_frame_divider = (qr_frame_divider + 1) % 2
            if tracker.mode == "QR_SCAN_90" or (tracker.auto_qr_near_down and near_down and qr_frame_divider == 0):
                qr_text, qr_pts = qr_scanner.detect(frame)
                if qr_text:
                    tracker.register_qr(qr_text)
                    print(f"[QR] Decoded '{qr_text}' at servo={servo.angle:.1f} deg (hits={tracker.qr_hits})")

            if args.headless:
                print(
                    f"\rServo={servo.angle:5.1f} deg | {tracker.status_label:<26} | "
                    f"Orange={'YES' if detection else 'NO ':<3} | QR='{tracker.qr_confirmed or qr_text}'   ",
                    end="",
                    flush=True,
                )
                continue

            # 4. Render VNC HUD
            hud = draw_hud(frame, servo, tracker, detector, detection, qr_text, qr_pts, fps_ema)
            cv2.imshow(win_name, hud)
            if args.show_mask:
                cv2.imshow("Orange HSV Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("x"), ord("X")):  # ESC or X
                break
            elif key in (ord("q"), ord("Q")):
                tracker.set_mode("QR_SCAN_90")
                print(f"[MODE] Locking servo down to {tracker.qr_down_angle:.1f} deg for QR scanning")
            elif key in (ord("t"), ord("T")):
                tracker.set_mode("TRACK_ORANGE")
                print("[MODE] Active ORANGE TRACKING enabled")
            elif key in (ord("d"), ord("D")):
                tracker.set_mode("HOLD_MANUAL")
                servo.set_angle(tracker.discovery_angle, force=True)
                print(f"[MODE] Holding discovery angle ({tracker.discovery_angle:.1f} deg)")
            elif key in (ord("i"), ord("I")):
                tracker.invert = not tracker.invert
                print(f"[CFG] Invert servo direction = {tracker.invert}")
            elif key in (ord("a"), ord("A")):
                tracker.axis = "x" if tracker.axis == "y" else "y"
                print(f"[CFG] Tracking axis = {tracker.axis.upper()}")
            elif key in (ord("s"), ord("S")):
                tracker.auto_sweep = not tracker.auto_sweep
                print(f"[CFG] Auto-sweep on target loss = {tracker.auto_sweep}")
            elif key in (ord("r"), ord("R")):
                detector.reset_hsv()
                print("[HSV] Reset orange HSV thresholds to default")
            elif key in (ord("+"), ord("=")):
                tracker.set_mode("HOLD_MANUAL")
                servo.set_angle(servo.angle + 2.0, force=True)
            elif key in (ord("-"), ord("_")):
                tracker.set_mode("HOLD_MANUAL")
                servo.set_angle(servo.angle - 2.0, force=True)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        print("\n[INFO] Parking servo to discovery angle and releasing hardware...")
        servo.set_angle(args.discovery_angle, force=True)
        time.sleep(0.25)
        servo.close()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
