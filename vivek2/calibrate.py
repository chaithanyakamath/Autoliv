"""
STEP 1 OF 2 — Camera Calibration
=================================
Run this ONCE when you set up the rig.
Produces: camera_calibration.npz

Instructions:
  1. Print the chessboard image from:
     https://docs.opencv.org/4.x/pattern.png
     (or generate one via the helper at the bottom of this file)
  2. Hold the printed board flat and steady in front of the camera
  3. Move it slowly to different positions/angles when prompted
  4. Script auto-captures when it detects a good board position
  5. After 20 captures, calibration runs and saves automatically

Usage:
    python calibrate.py
"""

import cv2
import numpy as np
import os
import time

# ---------------------------------------------------------------------------
# CONFIG — match this to your printed chessboard
# ---------------------------------------------------------------------------
CHESSBOARD_COLS   = 9       # inner corners horizontally
CHESSBOARD_ROWS   = 6       # inner corners vertically
SQUARE_SIZE_MM    = 25.0    # physical size of one square in mm
CAPTURES_NEEDED   = 20      # how many board positions to collect
OUTPUT_FILE       = "camera_calibration.npz"
PREVIEW_FOLDER    = "calibration_captures"
# ---------------------------------------------------------------------------

os.makedirs(PREVIEW_FOLDER, exist_ok=True)

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# 3D world points for one board position (Z=0, flat plane)
objp = np.zeros((CHESSBOARD_ROWS * CHESSBOARD_COLS, 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_COLS, 0:CHESSBOARD_ROWS].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

obj_points = []   # 3D points from each capture
img_points = []   # 2D points from each capture


# ---------------------------------------------------------------------------
# CAMERA INIT
# ---------------------------------------------------------------------------
def get_camera():
    for i in [1, 2, 0, 3]:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, f = cap.read()
            if ret and f is not None:
                print(f"Camera found at index {i}")
                return cap
        cap.release()
    raise RuntimeError("No camera found.")

cap = get_camera()
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Drain buffer
for _ in range(10):
    cap.read()

print(f"\nCalibration started — need {CAPTURES_NEEDED} board positions")
print("Move the chessboard slowly to different angles and positions")
print("Auto-captures when a clear board is detected\n")

last_capture_time = 0
capture_cooldown  = 1.5   # seconds between captures to ensure variety

while len(obj_points) < CAPTURES_NEEDED:

    ret, frame = cap.read()
    if not ret:
        continue

    display = frame.copy()
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect chessboard corners
    found, corners = cv2.findChessboardCorners(
        gray,
        (CHESSBOARD_COLS, CHESSBOARD_ROWS),
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    n = len(obj_points)
    progress_pct = int((n / CAPTURES_NEEDED) * 100)

    if found:
        now = time.time()

        # Refine corners
        corners_refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

        # Draw detected corners
        cv2.drawChessboardCorners(
            display, (CHESSBOARD_COLS, CHESSBOARD_ROWS), corners_refined, found
        )

        if now - last_capture_time >= capture_cooldown:
            obj_points.append(objp)
            img_points.append(corners_refined)
            last_capture_time = now

            # Save preview
            preview_path = f"{PREVIEW_FOLDER}/cap_{n+1:02d}.jpg"
            cv2.imwrite(preview_path, display)

            print(f"  Captured {n+1}/{CAPTURES_NEEDED}")

        cv2.putText(display, "BOARD DETECTED — HOLD STEADY",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
    else:
        cv2.putText(display, "LOOKING FOR CHESSBOARD...",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 100, 255), 2)

    # Progress bar
    bar_w = int((progress_pct / 100) * 400)
    cv2.rectangle(display, (30, 80),  (430, 105), (50, 50, 50),   -1)
    cv2.rectangle(display, (30, 80),  (30 + bar_w, 105), (0, 200, 80), -1)
    cv2.putText(display, f"{n}/{CAPTURES_NEEDED} captures  ({progress_pct}%)",
                (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

    cv2.imshow("CALIBRATION", display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Cancelled.")
        cap.release()
        cv2.destroyAllWindows()
        exit()

cap.release()
cv2.destroyAllWindows()

# ---------------------------------------------------------------------------
# RUN CALIBRATION
# ---------------------------------------------------------------------------
print("\nRunning calibration...")

h, w = frame.shape[:2]

rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, (w, h), None, None
)

print(f"Calibration RMS error: {rms:.4f}  (good if < 1.0)")
print(f"Camera matrix:\n{K}")
print(f"Distortion coefficients: {dist.ravel()}")

# Save
np.savez(OUTPUT_FILE, K=K, dist=dist, rms=rms, image_size=(w, h))
print(f"\nSaved to: {OUTPUT_FILE}")
print("You can now run your main capture script.")
