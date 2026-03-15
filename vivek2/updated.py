"""
Octopus Sled — Full Pose + Standardized View
=============================================
Requires: camera_calibration.npz  (run calibrate.py once first)

Features:
  - Real-time ArUco detection (IDs 0, 1, 2, 3)
  - solvePnP 3D pose estimation
  - Yaw / Pitch / Roll live readout panel
  - 3D coordinate axes drawn over the sled (X=red, Y=green, Z=blue)
  - Bounding polygon drawn around the marker quad
  - Perspective warp → standardized top view in a second window
  - Save gate: only saves when angles are within tolerance

Dependencies:
    pip install opencv-contrib-python numpy

Usage:
    python main.py
"""

import cv2
import numpy as np
import time
import os

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

OUTPUT_WIDTH  = 1280
OUTPUT_HEIGHT = 720
SAVE_INTERVAL = 5
SAVE_FOLDER   = "OCTOPUS_SLED_DATA"

# Calibration file produced by calibrate.py
CALIBRATION_FILE = "camera_calibration.npz"

# Physical size of each printed ArUco marker (mm, side length)
# Used to draw the 3D axes at the correct physical scale
MARKER_SIZE_MM = 50.0

# Physical layout — distance between marker centroids (mm)
# Measure on your actual sled with a ruler
MARKER_SPACING_X = 300.0   # left  ↔ right
MARKER_SPACING_Y = 200.0   # top   ↔ bottom

# Angle tolerances — save is blocked if any exceeds these (degrees)
PITCH_LIMIT = 8.0
YAW_LIMIT   = 8.0
ROLL_LIMIT  = 5.0

# Axis length drawn on screen (mm in world space)
AXIS_LENGTH_MM = 60.0

# EMA stabilisation — 0.35 = responsive, lower = smoother
ALPHA = 0.35

# Detection upscale
SCALE = 1.2

# ---------------------------------------------------------------------------
os.makedirs(SAVE_FOLDER, exist_ok=True)

sharpen_kernel = np.array([[0, -1, 0],
                            [-1, 5, -1],
                            [0, -1, 0]])

clahe           = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# 3D world points of marker centroids (flat plane Z=0)
# Order: TL(2), TR(3), BR(0), BL(1)
OBJECT_POINTS = np.array([
    [0,                0,               0],
    [MARKER_SPACING_X, 0,               0],
    [MARKER_SPACING_X, MARKER_SPACING_Y, 0],
    [0,                MARKER_SPACING_Y, 0],
], dtype=np.float32)

# Axis endpoints in 3D (origin at TL marker)
AXIS_POINTS = np.array([
    [0,              0,              0             ],  # origin
    [AXIS_LENGTH_MM, 0,              0             ],  # X axis tip
    [0,              AXIS_LENGTH_MM, 0             ],  # Y axis tip
    [0,              0,              -AXIS_LENGTH_MM],  # Z axis tip (toward camera)
], dtype=np.float32)


# ---------------------------------------------------------------------------
# LOAD CALIBRATION
# ---------------------------------------------------------------------------

if not os.path.exists(CALIBRATION_FILE):
    raise FileNotFoundError(
        f"'{CALIBRATION_FILE}' not found.\n"
        "Run calibrate.py first to generate it.\n"
        "Without calibration, solvePnP angles will be unreliable."
    )

cal  = np.load(CALIBRATION_FILE)
K    = cal["K"]
dist = cal["dist"]
print(f"Calibration loaded  (RMS={float(cal['rms']):.3f})")


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def centroid(mc):
    return mc.mean(axis=0)


def get_pose(tl, tr, br, bl):
    """
    solvePnP → rvec, tvec, and Euler angles (roll, pitch, yaw) in degrees.
    Returns (rvec, tvec, roll, pitch, yaw) or None on failure.
    """
    img_pts = np.array([tl, tr, br, bl], dtype=np.float32)

    ok, rvec, tvec = cv2.solvePnP(
        OBJECT_POINTS, img_pts, K, dist,
        flags=cv2.SOLVEPNP_IPPE
    )
    if not ok:
        return None, None, None, None, None

    # Rotation vector → rotation matrix
    R, _ = cv2.Rodrigues(rvec)

    # Extract Euler angles from rotation matrix
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    if sy > 1e-6:
        roll  = np.degrees(np.arctan2( R[2, 1], R[2, 2]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw   = np.degrees(np.arctan2( R[1, 0], R[0, 0]))
    else:
        roll  = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw   = 0.0

    return rvec, tvec, roll, pitch, yaw


def draw_3d_axes(frame, rvec, tvec):
    """
    Projects 3D axis endpoints into the image plane and draws
    X (red), Y (green), Z (blue) lines from the origin (TL marker).
    """
    pts_2d, _ = cv2.projectPoints(AXIS_POINTS, rvec, tvec, K, dist)
    pts_2d    = pts_2d.reshape(-1, 2).astype(int)

    origin = tuple(pts_2d[0])
    x_tip  = tuple(pts_2d[1])
    y_tip  = tuple(pts_2d[2])
    z_tip  = tuple(pts_2d[3])

    cv2.arrowedLine(frame, origin, x_tip,  (0,   0,   255), 3, tipLength=0.2)  # X red
    cv2.arrowedLine(frame, origin, y_tip,  (0,   255, 0  ), 3, tipLength=0.2)  # Y green
    cv2.arrowedLine(frame, origin, z_tip,  (255, 0,   0  ), 3, tipLength=0.2)  # Z blue

    # Axis labels
    offset = 12
    cv2.putText(frame, "X", (x_tip[0] + offset, x_tip[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, "Y", (y_tip[0] + offset, y_tip[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "Z", (z_tip[0] + offset, z_tip[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


def draw_info_panel(frame, roll, pitch, yaw, tvec, angle_ok, countdown):
    """
    Semi-transparent info panel showing pose data, angles, and save status.
    """
    # Panel background
    panel_x, panel_y = 10, 10
    panel_w, panel_h = 310, 210
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Panel border
    cv2.rectangle(frame, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h),
                  (80, 80, 80), 1)

    # Title
    cv2.putText(frame, "3D POSE", (panel_x + 10, panel_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    cv2.line(frame,
             (panel_x + 10, panel_y + 38),
             (panel_x + panel_w - 10, panel_y + 38),
             (80, 80, 80), 1)

    def angle_color(val, limit):
        return (0, 210, 0) if abs(val) <= limit else (0, 60, 255)

    # Angle rows
    rows = [
        (f"Roll  : {roll:+7.2f} deg",  angle_color(roll,  ROLL_LIMIT),  55),
        (f"Pitch : {pitch:+7.2f} deg", angle_color(pitch, PITCH_LIMIT), 83),
        (f"Yaw   : {yaw:+7.2f} deg",   angle_color(yaw,   YAW_LIMIT),  111),
    ]
    for text, color, y in rows:
        cv2.putText(frame, text, (panel_x + 12, panel_y + y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 1)

    cv2.line(frame,
             (panel_x + 10, panel_y + 124),
             (panel_x + panel_w - 10, panel_y + 124),
             (80, 80, 80), 1)

    # Translation (distance from camera)
    if tvec is not None:
        tx, ty, tz = tvec.flatten()
        cv2.putText(frame, f"Tx: {tx:+.1f}  Ty: {ty:+.1f}",
                    (panel_x + 12, panel_y + 148),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.putText(frame, f"Tz (dist): {tz:.1f} mm",
                    (panel_x + 12, panel_y + 172),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    cv2.line(frame,
             (panel_x + 10, panel_y + 183),
             (panel_x + panel_w - 10, panel_y + 183),
             (80, 80, 80), 1)

    # Save status
    if angle_ok:
        save_text  = f"CAPTURE IN: {countdown}s"
        save_color = (0, 220, 0)
    else:
        save_text  = "BLOCKED — FIX ANGLE"
        save_color = (0, 60, 255)

    cv2.putText(frame, save_text, (panel_x + 12, panel_y + 203),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, save_color, 2)


def draw_correction_arrows(frame, roll, pitch, yaw):
    """
    Draws directional correction arrows when angles exceed tolerances.
    Only shown when out of range.
    """
    h, w   = frame.shape[:2]
    cx, cy = w // 2, h // 2
    ARROW  = 80

    if abs(pitch) > PITCH_LIMIT:
        d   = -1 if pitch > 0 else 1
        end = (cx, cy + d * ARROW)
        cv2.arrowedLine(frame, (cx, cy), end, (0, 50, 255), 3, tipLength=0.3)
        cv2.putText(frame, "TILT UP" if pitch > 0 else "TILT DOWN",
                    (cx + 12, cy + d * (ARROW // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 50, 255), 2)

    if abs(yaw) > YAW_LIMIT:
        d   = -1 if yaw > 0 else 1
        end = (cx + d * ARROW, cy)
        cv2.arrowedLine(frame, (cx, cy), end, (0, 100, 255), 3, tipLength=0.3)
        cv2.putText(frame, "MOVE LEFT" if yaw > 0 else "MOVE RIGHT",
                    (cx + d * (ARROW + 8), cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)


# ---------------------------------------------------------------------------
# CAMERA INIT
# ---------------------------------------------------------------------------

def get_camera():
    print("Scanning for camera...")
    for i in [1, 2, 0, 3]:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, f = cap.read()
            if ret and f is not None:
                print(f"Connected to Camera Index {i}")
                return cap
        cap.release()
    raise RuntimeError("No camera found.")

cap = get_camera()
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE,    1)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE,     -6)

print("Camera:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

print("Warming up...")
for _ in range(15):
    cap.read()


# ---------------------------------------------------------------------------
# ARUCO SETUP
# ---------------------------------------------------------------------------

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
params     = cv2.aruco.DetectorParameters()
params.adaptiveThreshWinSizeMin    = 5
params.adaptiveThreshWinSizeMax    = 35
params.adaptiveThreshWinSizeStep   = 5
params.minMarkerPerimeterRate      = 0.03
params.maxMarkerPerimeterRate      = 4.0
params.polygonalApproxAccuracyRate = 0.03
params.cornerRefinementMethod      = cv2.aruco.CORNER_REFINE_SUBPIX
params.minDistanceToBorder         = 5
params.minCornerDistanceRate       = 0.05
detector = cv2.aruco.ArucoDetector(aruco_dict, params)


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

prev_pts       = None
last_save_time = time.time()
photo_count    = 0

pts_dst = np.array([
    [0,            0],
    [OUTPUT_WIDTH, 0],
    [OUTPUT_WIDTH, OUTPUT_HEIGHT],
    [0,            OUTPUT_HEIGHT]
], dtype="float32")

print(f"Running — saving to /{SAVE_FOLDER}  |  Q to quit")

while True:

    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    current_time = time.time()
    time_elapsed = current_time - last_save_time
    countdown    = max(0, int(SAVE_INTERVAL - time_elapsed))

    # --- DETECTION ---
    detect = cv2.resize(frame, None, fx=SCALE, fy=SCALE,
                        interpolation=cv2.INTER_LINEAR)
    gray   = clahe.apply(cv2.cvtColor(detect, cv2.COLOR_BGR2GRAY))

    corners, ids, _ = detector.detectMarkers(gray)

    # Subpixel refinement before scaling back
    if corners and len(corners) > 0:
        for c in corners:
            cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), subpix_criteria)
        corners = [c / SCALE for c in corners]

    # --- POSE + WARP ---
    if ids is not None and len(ids) >= 4:

        ids_flat       = ids.flatten()
        marker_corners = {}
        for i, mid in enumerate(ids_flat):
            marker_corners[int(mid)] = corners[i][0]

        if all(k in marker_corners for k in [0, 1, 2, 3]):

            tl = centroid(marker_corners[2])
            tr = centroid(marker_corners[3])
            br = centroid(marker_corners[0])
            bl = centroid(marker_corners[1])

            # --- 3D POSE ESTIMATION ---
            rvec, tvec, roll, pitch, yaw = get_pose(tl, tr, br, bl)

            angle_ok = (
                rvec is not None and
                abs(roll)  <= ROLL_LIMIT  and
                abs(pitch) <= PITCH_LIMIT and
                abs(yaw)   <= YAW_LIMIT
            )

            # --- BOUNDING POLYGON ---
            quad = np.array([tl, tr, br, bl], dtype=np.int32)
            cv2.polylines(frame, [quad], True, (0, 255, 0), 2)

            # Corner dot markers
            for pt, label in zip([tl, tr, br, bl], ["TL", "TR", "BR", "BL"]):
                cv2.circle(frame, tuple(pt.astype(int)), 6, (0, 255, 0), -1)
                cv2.putText(frame, label,
                            (int(pt[0]) + 8, int(pt[1]) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # --- 3D AXES ---
            if rvec is not None:
                draw_3d_axes(frame, rvec, tvec)

            # --- INFO PANEL ---
            if rvec is not None:
                draw_info_panel(frame, roll, pitch, yaw, tvec,
                                angle_ok, countdown)
                if not angle_ok:
                    draw_correction_arrows(frame, roll, pitch, yaw)
            else:
                cv2.putText(frame, "POSE FAILED — CHECK CALIBRATION",
                            (20, 240), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

            # --- PERSPECTIVE WARP ---
            pts_src = np.array([tl, tr, br, bl], dtype="float32")

            if prev_pts is None:
                prev_pts = pts_src.copy()
            pts_src  = ALPHA * pts_src + (1.0 - ALPHA) * prev_pts
            prev_pts = pts_src.copy()

            matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
            warped  = cv2.warpPerspective(
                frame, matrix, (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                flags=cv2.INTER_LINEAR
            )
            warped = cv2.filter2D(warped, -1, sharpen_kernel)

            # --- SAVE ---
            if time_elapsed >= SAVE_INTERVAL:
                if angle_ok:
                    photo_count += 1
                    ts       = time.strftime("%H%M%S")
                    filename = (f"{SAVE_FOLDER}/Octopus_{ts}"
                                f"_{photo_count}.jpg")
                    cv2.imwrite(filename, warped,
                                [cv2.IMWRITE_JPEG_QUALITY, 100])
                    print(f"SAVED: {filename}  "
                          f"R={roll:.1f} P={pitch:.1f} Y={yaw:.1f}  "
                          f"Z={tvec.flatten()[2]:.0f}mm")
                last_save_time = current_time

            # --- WARPED VIEW HUD ---
            status_text  = (f"NEXT CAPTURE: {countdown}s"
                            if angle_ok else "BLOCKED — FIX ANGLE")
            status_color = (0, 220, 0) if angle_ok else (0, 50, 255)
            cv2.putText(warped, status_text,
                        (30, OUTPUT_HEIGHT - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

            if rvec is not None:
                cv2.putText(warped,
                            f"R:{roll:.1f}  P:{pitch:.1f}  Y:{yaw:.1f}",
                            (30, OUTPUT_HEIGHT - 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (200, 200, 200), 1)

            cv2.imshow("STANDARDIZED VIEW", warped)

    else:
        prev_pts = None

    # --- RAW MONITOR ---
    cv2.imshow("RAW MONITOR  |  3D POSE", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()