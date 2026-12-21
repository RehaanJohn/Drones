# Standalone Raspberry Pi Single-Camera 180° Servo Tracker & 90° QR Test

This folder contains a **100% standalone** bench-test script (`rpi_servo_tracker.py`) for testing the single-camera + 180° pitch servo upgrade on a real **Raspberry Pi + USB Webcam over VNC Viewer**, without touching `Mission_Simulation` or requiring ROS 2 / MAVROS.

---

## 1. Servo-to-Raspberry Pi Hardware Wiring

> **CRITICAL POWER RULE:**
> - **Small micro-servo (SG90 / MG90S, unloaded webcam):** You *can* briefly bench-test from the Pi's `5V` pin (Pin 2 or 4) **only** if your Raspberry Pi has an official 5V 3A/5A power supply and a lightweight webcam.
> - **High-torque servo (MG996R / DS3218) or heavy USB webcam:** Power the servo `VCC (+5V)` from an **external 5V BEC / buck converter (5V 2A–3A)** — **NEVER** draw stall current from the Pi's 5V rail or the Pi will brown-out / reboot!
> - **COMMON GROUND IS MANDATORY:** Always connect the External 5V Supply `GND (-)` to a Raspberry Pi `GND` pin (e.g. Physical Pin 6 or Pin 14) alongside the servo ground wire, otherwise the PWM signal has no reference and the servo will twitch wildly.

### Standard 3-Wire Hobby Servo Color Codes
| Function | TowerPro / SG90 / MG996R | Futaba / Savöx | Hitec | Connect To |
| :--- | :--- | :--- | :--- | :--- |
| **PWM Signal** | **Orange** (or Yellow) | White | Yellow | **RPi BCM GPIO 18 (Physical Pin 12)** *(Hardware PWM0)* |
| **Power (+4.8V–6V)** | **Red** | Red | Red | **External 5V BEC `+`** *(or RPi Physical Pin 2 / 4 `5V` for light SG90 bench test only)* |
| **Ground (GND)** | **Brown** (or Black) | Black | Black | **External 5V BEC `-` AND RPi Physical Pin 6 (or 14) `GND`** |

### Raspberry Pi 40-Pin Header Diagram (Top Edge = Pins 1–16)
```text
               Raspberry Pi 40-Pin GPIO Header
              +---------------+---------------+
     3.3V     |  (1)          |  (2)  5V      | ---> [Optional: SG90 bench-only +5V]
     GPIO 2   |  (3)          |  (4)  5V      |
     GPIO 3   |  (5)          |  (6)  GND     | ---> Servo GND (Brown/Black) + External BEC GND (-)
     GPIO 4   |  (7)          |  (8)  GPIO 14 |
     GND      |  (9)          | (10)  GPIO 15 |
     GPIO 17  | (11)          | (12)  GPIO 18 | ---> Servo PWM Signal (Orange/Yellow/White)
     GPIO 27  | (13)          | (14)  GND     |
     GPIO 22  | (15)          | (16)  GPIO 23 |
              +---------------+---------------+

  USB Port ---> External USB Webcam (/dev/video0)
```

---

## 2. Mechanical Horn Alignment (0° Forward → 25° Discovery → 90° Down QR)

Before screwing the camera bracket onto the servo splines, run:

```bash
python3 rpi_servo_tracker.py --calibrate-90
```

1. The servo moves to its **90° midpoint (`1500 µs`)** and holds.
2. Attach the camera bracket pointing **straight down (90° nadir)**.
3. That gives you:
   - **`0°`** = Camera looking straight **forward** (horizon)
   - **`25°`** = Initial oblique **discovery** tilt (matches `discovery_tilt_deg: 25.0` in `Mission_Simulation`)
   - **`90°`** = Camera looking **straight down** for QR scanning
   - **`90°–180°`** = Aft travel so the camera can keep locking onto the target even if the drone overshoots past directly overhead!

---

## 3. Raspberry Pi Dependencies & Running on VNC Viewer

### Install packages on Raspberry Pi OS
```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-gpiozero v4l-utils

# Recommended on Raspberry Pi 3 / 4 / Zero 2W for zero-jitter DMA servo pulses:
sudo apt install -y pigpio python3-pigpio
sudo systemctl enable --now pigpiod
```
*(On **Raspberry Pi 5**, `python3-gpiozero` automatically uses `python3-lgpio`, which works out of the box without `pigpiod`.)*

### Run inside a VNC Viewer Terminal
Open Terminal on the Raspberry Pi desktop inside **VNC Viewer** and run:

```bash
python3 rpi_servo_tracker.py
```

Useful flags:
- `--camera 0` (or `--camera /dev/video2` if multiple V4L2 nodes exist)
- `--invert` (if servo moves away from the orange object instead of toward it — or just press **`I`** live!)
- `--axis x` (if bench-testing the servo flat on a desk panning Left/Right instead of vertical Pitch Up/Down — or press **`A`** live!)
- `--flip-camera` (if your webcam is mounted upside-down on the servo bracket)
- `--show-mask` (opens a second window showing the live HSV orange binary mask)

### Live Keyboard & Mouse Controls in VNC Window
| Key / Action | Effect |
| :--- | :--- |
| **`T`** | Active **Orange Tracking** mode (locks onto orange + chases exit direction if leaving view) |
| **`Q`** | Smoothly slew and lock servo to **`90°` downward** for **QR scanning** |
| **`D`** | Move and hold servo at **`25°` discovery** angle |
| **`I`** | **Invert** servo direction live |
| **`A`** | Switch tracking axis between **Vertical Pitch (`Y`)** and **Horizontal Pan (`X`)** |
| **`S`** | Toggle **0°–180° auto-sweep** when orange target stays lost |
| **`Left-Click`** | Click directly on your orange test object in the video window to auto-calibrate HSV for your room lighting |
| **`R`** | Reset HSV back to default orange thresholds |
| **`+` / `-`** | Manually step servo `±2°` |
| **`ESC` / `X`** | Park servo safely at `25°` and quit |
