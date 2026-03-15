import cv2
import numpy as np
import time
import os

# --- CONFIGURATION ---
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080
SAVE_INTERVAL = 5
SAVE_FOLDER = "OCTOPUS_SLED_DATA"

if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

# --- PRECOMPUTED FILTERS ---
# Sharpening kernel applied ONLY to final warped output, not the detection frame
sharpen_kernel = np.array([[0, -1, 0],
                            [-1, 5, -1],
                            [0, -1, 0]])

# CLAHE for detection contrast enhancement only
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


# --- CENTROID HELPER ---
def centroid(marker_corners):
    """Returns the center point of a marker's 4 corners.
    
    More robust than using a specific corner index because it is
    rotation-invariant and unaffected by slight marker placement variance.
    """
    return marker_corners.mean(axis=0)


# --- CAMERA SCANNER ---
def get_camera():
    """Scans common camera indices and returns the first working one."""
    print("Scanning for camera...")
    for i in [1, 2, 0, 3]:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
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

# Adaptive threshold window — wide range catches markers under uneven lighting
parameters.adaptiveThreshWinSizeMin = 5
parameters.adaptiveThreshWinSizeMax = 35
parameters.adaptiveThreshWinSizeStep = 5

# Marker size tolerance — 0.03 min catches small/distant markers
parameters.minMarkerPerimeterRate = 0.03
parameters.maxMarkerPerimeterRate = 4.0

# Polygon approximation — 0.03 is standard; go lower (0.01) if corners are missing
parameters.polygonalApproxAccuracyRate = 0.03

# Subpixel corner refinement — CORNER_REFINE_SUBPIX is the most accurate
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

# Minimum distance from image border before a marker is rejected
parameters.minDistanceToBorder = 5

# Minimum distance between two corners of the same marker (as fraction of perimeter)
parameters.minCornerDistanceRate = 0.05

detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)


# --- CAMERA INIT ---
# FIX: use get_camera() scanner instead of hardcoded index
cap = get_camera()

# Try 4K, fallback to 1080p
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

if cap.get(cv2.CAP_PROP_FRAME_WIDTH) < 2000:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

print(
    "Camera resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

# Reduce latency: single frame buffer
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Manual exposure (disable auto first, then set level)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)

# FIX: drain the buffer so first frames aren't stale/underexposed
print("Warming up camera...")
for _ in range(15):
    cap.read()

last_save_time = time.time()
photo_count = 0

# --- DETECTION SCALE ---
# Upscale before detection so small/distant markers are found more reliably.
# 1.5x is a good tradeoff; increase to 2.0 if markers are very small in frame.
scale = 1.5

# --- CORNER EMA STABILIZATION ---
# FIX: alpha now correctly weights new vs old.
# alpha = how fast the stabilized corners follow the detected corners.
#   0.0 = frozen (never updates)     → maximum lag
#   1.0 = no smoothing (raw output)  → maximum jitter
# 0.35 gives smooth output that still tracks fast sled movement.
# Increase toward 0.5 if the warp feels sluggish.
alpha = 0.35

prev_pts = None

# Subpixel refinement termination criteria
subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

print(f"ACTIVE: Saving to /{SAVE_FOLDER}")

while True:

    ret, frame = cap.read()
    if not ret or frame is None:
        print("WARNING: Empty frame received, retrying...")
        continue

    current_time = time.time()
    time_elapsed = current_time - last_save_time
    countdown = max(0, int(SAVE_INTERVAL - time_elapsed))

    # --- DETECTION FRAME ---
    # Scale up for better detection accuracy on small/distant markers.
    # NOTE: NO sharpening or blurring applied here. Sharpening is reserved
    # for the final warped output only. Blurring before detection hurts corners.
    detect_frame = cv2.resize(frame, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)

    corners, ids, rejected = detector.detectMarkers(gray)

    # --- SUBPIXEL REFINEMENT ---
    # FIX: refinement happens BEFORE dividing by scale, so corners
    # and gray are in the same coordinate space.
    if corners is not None and len(corners) > 0:
        for c in corners:
            cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), subpix_criteria)

        # Now rescale corners back to original frame space
        corners = [c / scale for c in corners]

    # --- MARKER DETECTION & PERSPECTIVE WARP ---
    if ids is not None and len(ids) >= 4:

        ids_flat = ids.flatten()
        marker_corners = {}

        for i in range(len(ids_flat)):
            marker_id = ids_flat[i]
            marker_corners[marker_id] = corners[i][0]

        if all(k in marker_corners for k in [0, 1, 2, 3]):

            # FIX: Use marker centroids instead of specific corner indices.
            # Centroid is rotation-invariant and robust to print/placement variance.
            # Marker ID → physical position on sled:
            #   2 = top-left,  3 = top-right
            #   1 = bottom-left, 0 = bottom-right
            top_left     = centroid(marker_corners[2])
            top_right    = centroid(marker_corners[3])
            bottom_right = centroid(marker_corners[0])
            bottom_left  = centroid(marker_corners[1])

            pts_src = np.array([
                top_left,
                top_right,
                bottom_right,
                bottom_left
            ], dtype="float32")

            # --- EMA CORNER STABILIZATION ---
            # FIX: alpha now correctly weights new measurement vs history.
            # Formula: stabilized = alpha * new + (1 - alpha) * old
            if prev_pts is None:
                prev_pts = pts_src.copy()

            pts_src = alpha * pts_src + (1.0 - alpha) * prev_pts
            prev_pts = pts_src.copy()

            pts_dst = np.array([
                [0, 0],
                [OUTPUT_WIDTH, 0],
                [OUTPUT_WIDTH, OUTPUT_HEIGHT],
                [0, OUTPUT_HEIGHT]
            ], dtype="float32")

            # --- PERSPECTIVE WARP ---
            matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
            warped = cv2.warpPerspective(
                frame,
                matrix,
                (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                flags=cv2.INTER_LANCZOS4
            )

            # FIX: Apply sharpening ONLY to the final warped output.
            # This improves visual quality without interfering with detection.
            warped = cv2.filter2D(warped, -1, sharpen_kernel)

            # --- AUTO SAVE ---
            if time_elapsed >= SAVE_INTERVAL:

                photo_count += 1
                timestamp = time.strftime("%H%M%S")
                filename = f"{SAVE_FOLDER}/Octopus_Standardized_{timestamp}_{photo_count}.jpg"
                cv2.imwrite(filename, warped, [cv2.IMWRITE_JPEG_QUALITY, 100])
                print(f"SAVED: {filename}")
                last_save_time = current_time

            # --- HUD OVERLAY ON WARPED VIEW ---
            cv2.putText(
                warped,
                f"NEXT AUTO-CAPTURE: {countdown}s",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            cv2.imshow("AUTOLIV - STANDARDIZED VIEW", warped)

            # Draw the quadrilateral on the raw monitor frame
            cv2.polylines(frame, [pts_src.astype(int)], True, (0, 255, 0), 3)

    else:
        # FIX: Reset EMA when markers are lost so stale data doesn't
        # cause a position snap on re-detection.
        prev_pts = None

    # --- RAW MONITOR HUD ---
    cv2.putText(
        frame,
        f"AUTO-CAPTURE TIMER: {countdown}s",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    if corners is not None and ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    cv2.imshow("RAW DATA MONITOR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()