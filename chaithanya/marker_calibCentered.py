import cv2
import numpy as np
import time
import os

# --- CONFIGURATION ---
OUTPUT_WIDTH  = 1920
OUTPUT_HEIGHT = 1080
SAVE_INTERVAL = 5
SAVE_FOLDER   = "OCTOPUS_SLED_DATA"

if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

# --- PHYSICAL SLED DIMENSIONS ---
# Measure the real-world distance between marker centroids on your sled (mm).
# These are used by solvePnP to compute true 3D angles.
MARKER_SPACING_X = 300.0   # left marker centroid → right marker centroid
MARKER_SPACING_Y = 200.0   # top marker centroid  → bottom marker centroid

# --- ANGLE TOLERANCES (degrees) ---
# Save is blocked if any angle exceeds these limits.
# Loosen if your mount has natural variance; tighten for stricter consistency.
PITCH_LIMIT = 5.0   # camera tilting toward / away from sled
YAW_LIMIT   = 5.0   # camera swung left / right
ROLL_LIMIT  = 3.0   # camera rotated clockwise / counterclockwise

# --- PRECOMPUTED FILTERS ---
sharpen_kernel = np.array([[0, -1, 0],
                            [-1, 5, -1],
                            [0, -1, 0]])

clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

# 3D world points of the 4 marker centroids (flat plane, Z = 0)
# Order matches pts_src: TL, TR, BR, BL
OBJECT_POINTS = np.array([
    [0,               0,               0],
    [MARKER_SPACING_X, 0,               0],
    [MARKER_SPACING_X, MARKER_SPACING_Y, 0],
    [0,               MARKER_SPACING_Y, 0],
], dtype=np.float32)


# --- HELPERS ---

def centroid(marker_corners):
    """Center of a marker's 4 corners — rotation-invariant."""
    return marker_corners.mean(axis=0)


def estimate_camera_matrix(frame):
    """
    Quick intrinsic estimate from frame size.
    Good enough for angle guidance without running full calibration.
    For best accuracy, replace K and dist with values from calibrate.py.
    """
    h, w   = frame.shape[:2]
    f      = float(w)          # focal length estimate ≈ image width
    K      = np.array([[f,   0, w / 2],
                       [0,   f, h / 2],
                       [0,   0,     1]], dtype=np.float32)
    dist   = np.zeros((4, 1), dtype=np.float32)
    return K, dist


def get_angles(tl, tr, br, bl, K, dist):
    """
    Compute true 3D camera rotation angles via solvePnP.
    Returns (roll, pitch, yaw) in degrees, or (None, None, None) on failure.
    """
    img_pts = np.array([tl, tr, br, bl], dtype=np.float32)

    ok, rvec, _ = cv2.solvePnP(
        OBJECT_POINTS, img_pts, K, dist,
        flags=cv2.SOLVEPNP_IPPE   # best solver for flat planar targets
    )
    if not ok:
        return None, None, None

    R, _ = cv2.Rodrigues(rvec)
    sy    = np.sqrt(R[0, 0]**2 + R[1, 0]**2)

    if sy > 1e-6:
        roll  = np.degrees(np.arctan2( R[2, 1], R[2, 2]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw   = np.degrees(np.arctan2( R[1, 0], R[0, 0]))
    else:
        roll  = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw   = 0.0

    return roll, pitch, yaw


def draw_angle_hud(frame, roll, pitch, yaw):
    """
    Draws angle readouts and correction arrows on the RAW monitor frame.
    Green text = within tolerance. Red text + arrow = needs correction.
    """
    if None in (roll, pitch, yaw):
        cv2.putText(frame, "ANGLE: UNAVAILABLE",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        return

    h, w   = frame.shape[:2]
    cx, cy = w // 2, h // 2
    ARROW  = 90

    roll_ok  = abs(roll)  <= ROLL_LIMIT
    pitch_ok = abs(pitch) <= PITCH_LIMIT
    yaw_ok   = abs(yaw)   <= YAW_LIMIT

    # --- Text readouts (stacked below the existing timer line) ---
    entries = [
        (f"Roll  {roll:+.1f} deg",  roll_ok,  75),
        (f"Pitch {pitch:+.1f} deg", pitch_ok, 105),
        (f"Yaw   {yaw:+.1f} deg",   yaw_ok,   135),
    ]
    for text, ok, y in entries:
        color = (0, 210, 0) if ok else (0, 50, 255)
        cv2.putText(frame, text, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # --- Correction arrows (only when out of tolerance) ---

    # Pitch: camera too far down (pitch > 0) → tell operator to tilt up
    if not pitch_ok and abs(pitch) > 0.5:
        direction = -1 if pitch > 0 else 1
        end       = (cx, cy + direction * ARROW)
        cv2.arrowedLine(frame, (cx, cy), end, (0, 50, 255), 3, tipLength=0.3)
        label = "TILT UP" if pitch > 0 else "TILT DOWN"
        cv2.putText(frame, label,
                    (cx + 15, cy + direction * (ARROW // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 50, 255), 2)

    # Yaw: camera too far right (yaw > 0) → tell operator to move left
    if not yaw_ok and abs(yaw) > 0.5:
        direction = -1 if yaw > 0 else 1
        end       = (cx + direction * ARROW, cy)
        cv2.arrowedLine(frame, (cx, cy), end, (0, 100, 255), 3, tipLength=0.3)
        label = "MOVE LEFT" if yaw > 0 else "MOVE RIGHT"
        cv2.putText(frame, label,
                    (cx + direction * (ARROW + 8), cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

    # Roll: draw a tilted horizon line so the operator can see the rotation
    rad = np.radians(roll)
    dx  = int(130 * np.cos(rad))
    dy  = int(130 * np.sin(rad))
    col = (0, 210, 0) if roll_ok else (0, 50, 255)
    cv2.line(frame, (cx - dx, cy - dy), (cx + dx, cy + dy), col, 2)
    cv2.putText(frame, "horizon", (cx + dx + 6, cy + dy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)


# --- CAMERA SCANNER ---
def get_camera():
    print("Scanning for camera...")
    for i in [1, 2, 0, 3]:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"SUCCESS: Connected to Camera Index {i}")
                return cap
        cap.release()
    raise RuntimeError("ERROR: No camera found. Check your USB/Iriun connection.")


# --- ARUCO SETUP ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

parameters = cv2.aruco.DetectorParameters()
parameters.adaptiveThreshWinSizeMin    = 5
parameters.adaptiveThreshWinSizeMax    = 35
parameters.adaptiveThreshWinSizeStep   = 5
parameters.minMarkerPerimeterRate      = 0.03
parameters.maxMarkerPerimeterRate      = 4.0
parameters.polygonalApproxAccuracyRate = 0.03
parameters.cornerRefinementMethod      = cv2.aruco.CORNER_REFINE_SUBPIX
parameters.minDistanceToBorder         = 5
parameters.minCornerDistanceRate       = 0.05

detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)


# --- CAMERA INIT ---
cap = get_camera()

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  3840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
if cap.get(cv2.CAP_PROP_FRAME_WIDTH) < 2000:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

print("Camera resolution:",
      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

cap.set(cv2.CAP_PROP_BUFFERSIZE,    1)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE,     -6)

print("Warming up camera...")
for _ in range(15):
    cap.read()

last_save_time  = time.time()
photo_count     = 0
scale           = 1.5
alpha           = 0.35
prev_pts        = None
subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Camera matrix estimated once from the first real frame
K    = None
dist = None

print(f"ACTIVE: Saving to /{SAVE_FOLDER}")

while True:

    ret, frame = cap.read()
    if not ret or frame is None:
        print("WARNING: Empty frame, retrying...")
        continue

    # Estimate camera matrix once (uses frame size — no calibration file needed)
    if K is None:
        K, dist = estimate_camera_matrix(frame)

    current_time = time.time()
    time_elapsed = current_time - last_save_time
    countdown    = max(0, int(SAVE_INTERVAL - time_elapsed))

    # --- DETECTION FRAME ---
    detect_frame = cv2.resize(frame, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)

    corners, ids, rejected = detector.detectMarkers(gray)

    # --- SUBPIXEL REFINEMENT (before dividing by scale) ---
    if corners is not None and len(corners) > 0:
        for c in corners:
            cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), subpix_criteria)
        corners = [c / scale for c in corners]

    # --- MARKER DETECTION & PERSPECTIVE WARP ---
    if ids is not None and len(ids) >= 4:

        ids_flat       = ids.flatten()
        marker_corners = {}
        for i in range(len(ids_flat)):
            marker_corners[ids_flat[i]] = corners[i][0]

        if all(k in marker_corners for k in [0, 1, 2, 3]):

            top_left     = centroid(marker_corners[2])
            top_right    = centroid(marker_corners[3])
            bottom_right = centroid(marker_corners[0])
            bottom_left  = centroid(marker_corners[1])

            pts_src = np.array(
                [top_left, top_right, bottom_right, bottom_left],
                dtype="float32"
            )

            # --- EMA STABILIZATION ---
            if prev_pts is None:
                prev_pts = pts_src.copy()
            pts_src  = alpha * pts_src + (1.0 - alpha) * prev_pts
            prev_pts = pts_src.copy()

            # --- ANGLE CHECK (solvePnP) ---
            roll, pitch, yaw = get_angles(
                top_left, top_right, bottom_right, bottom_left, K, dist
            )

            roll_ok  = (roll  is not None) and abs(roll)  <= ROLL_LIMIT
            pitch_ok = (pitch is not None) and abs(pitch) <= PITCH_LIMIT
            yaw_ok   = (yaw   is not None) and abs(yaw)   <= YAW_LIMIT
            angle_ok = roll_ok and pitch_ok and yaw_ok

            # --- PERSPECTIVE WARP ---
            pts_dst = np.array([
                [0,            0],
                [OUTPUT_WIDTH, 0],
                [OUTPUT_WIDTH, OUTPUT_HEIGHT],
                [0,            OUTPUT_HEIGHT]
            ], dtype="float32")

            matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
            warped  = cv2.warpPerspective(
                frame, matrix, (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                flags=cv2.INTER_LANCZOS4
            )
            warped = cv2.filter2D(warped, -1, sharpen_kernel)

            # --- AUTO SAVE (blocked if camera angle is off) ---
            if time_elapsed >= SAVE_INTERVAL:
                if angle_ok:
                    photo_count += 1
                    timestamp = time.strftime("%H%M%S")
                    filename  = (f"{SAVE_FOLDER}/Octopus_Standardized_"
                                 f"{timestamp}_{photo_count}.jpg")
                    cv2.imwrite(filename, warped, [cv2.IMWRITE_JPEG_QUALITY, 100])
                    print(f"SAVED: {filename}  "
                          f"roll={roll:.1f} pitch={pitch:.1f} yaw={yaw:.1f}")
                    last_save_time = current_time
                else:
                    # Reset timer so it retries in SAVE_INTERVAL seconds
                    # once the operator corrects the angle
                    last_save_time = current_time

            # --- WARPED VIEW HUD ---
            if angle_ok:
                hud_text  = f"NEXT AUTO-CAPTURE: {countdown}s"
                hud_color = (0, 255, 0)
            else:
                parts = []
                if not roll_ok:  parts.append(f"ROLL {roll:.1f}")
                if not pitch_ok: parts.append(f"PITCH {pitch:.1f}")
                if not yaw_ok:   parts.append(f"YAW {yaw:.1f}")
                hud_text  = "FIX ANGLE: " + "  ".join(parts)
                hud_color = (0, 60, 255)

            cv2.putText(warped, hud_text, (50, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, hud_color, 2)

            cv2.imshow("AUTOLIV - STANDARDIZED VIEW", warped)

            # Draw quad on raw frame
            cv2.polylines(frame, [pts_src.astype(int)], True, (0, 255, 0), 3)

    else:
        prev_pts = None

    # --- RAW MONITOR HUD ---
    cv2.putText(frame, f"AUTO-CAPTURE TIMER: {countdown}s",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Angle overlay on raw monitor (arrows + readouts)
    if ids is not None and len(ids) >= 4:
        if all(k in marker_corners for k in [0, 1, 2, 3]):
            draw_angle_hud(frame, roll, pitch, yaw)

    if corners is not None and ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    cv2.imshow("RAW DATA MONITOR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()