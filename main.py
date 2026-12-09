import os
import cv2
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

CALIB_DIR = "Calibrated_constants"
SCAN_DIR = "Scan"
OUTPUT_DIR = "."  # Current working directory where the script runs

VIDEOS = [
    (os.path.join(SCAN_DIR, "scan_0deg.mp4"), 0),
    (os.path.join(SCAN_DIR, "scan_120deg.mp4"), 120),
    (os.path.join(SCAN_DIR, "scan_240deg.mp4"), 240),
]

# Lighting theme: "dark" or "light"
LIGHTING_THEME = "dark"

THEME_PRESETS = {
    "dark": {
        "min_intensity_diff": 40,
        "peak_min_brightness": 50,
        "core_threshold_ratio": 0.65,
        "roi_padding": 6,
        "max_column_jump_px": 20.0,
    },
    "light": {
        "min_intensity_diff": 65,
        "peak_min_brightness": 90,
        "core_threshold_ratio": 0.70,
        "roi_padding": 5,
        "max_column_jump_px": 12.0,
    },
}

if LIGHTING_THEME not in THEME_PRESETS:
    raise ValueError(
        f"Invalid LIGHTING_THEME '{LIGHTING_THEME}'. Choose from: {list(THEME_PRESETS.keys())}"
    )

_theme = THEME_PRESETS[LIGHTING_THEME]

# Camera calibration resolution
CALIB_WIDTH = 1280
CALIB_HEIGHT = 720

# Laser detection thresholds (set by LIGHTING_THEME)
MIN_INTENSITY_DIFF = _theme["min_intensity_diff"]
PEAK_MIN_BRIGHTNESS = _theme["peak_min_brightness"]
CORE_THRESHOLD_RATIO = _theme["core_threshold_ratio"]
ROI_PADDING = _theme["roi_padding"]
MAX_COLUMN_JUMP_PX = _theme["max_column_jump_px"]

# Vertical camera movement (270 mm in 115 s)
CAMERA_SPEED_MM_S = 270.0 / 115.0
DEFAULT_FPS = 30.0

# Camera coordinate system
# X = horizontal
# Y = vertical (downward)
# Z = forward
CAMERA_ORIGIN = np.array([0.0, 0.0, 0.0])

# Rotation axis parallel to Y
# Located 460 mm (46 cm) ahead of camera along Z
ROTATION_CENTER = np.array([0.0, 0.0, 460.0])

# RGB colours
SCAN_COLORS = {
    0: [255, 0, 0],
    120: [0, 255, 0],
    240: [0, 0, 255],
}


# ============================================================
# 2. LOAD CALIBRATION FILES
# ============================================================

camera_calib_path = os.path.join(CALIB_DIR, "camera_calibration.npz")
laser_plane_path = os.path.join(CALIB_DIR, "laser_plane.npz")

if not os.path.exists(camera_calib_path):
    raise FileNotFoundError(f"{camera_calib_path} missing")

if not os.path.exists(laser_plane_path):
    raise FileNotFoundError(f"{laser_plane_path} missing")

calib = np.load(camera_calib_path)

K = calib["mtx"]
dist = calib["dist"]

laser = np.load(laser_plane_path)

A = float(laser["A"])
B = float(laser["B"])
C = float(laser["C"])
D = float(laser["D"])

laser_normal = np.array(
    [A, B, C],
    dtype=np.float64
)

print("\n========== CALIBRATION ==========")
print("Lighting theme:", LIGHTING_THEME)
print("Camera matrix:\n", K)
print("Distortion coefficients:", dist)
print(f"Laser plane: {A}X + {B}Y + {C}Z + {D} = 0")
print("Camera origin:", CAMERA_ORIGIN)
print("Rotation centre:", ROTATION_CENTER)
print("Output directory:", os.path.abspath(OUTPUT_DIR))
print("=================================\n")


# ============================================================
# 3. LASER LINE DETECTION (RED ROI + BRIGHT CORE CENTROID)
# ============================================================

def detect_laser_pixels(frame):
    b, g, r = cv2.split(frame)

    red_intensity = (
        r.astype(np.float32)
        - np.maximum(
            b.astype(np.float32),
            g.astype(np.float32)
        )
    )

    red_intensity[red_intensity < MIN_INTENSITY_DIFF] = 0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    candidates_u = []
    candidates_v = []

    for u in range(CALIB_WIDTH):
        col_red = red_intensity[:, u]

        # Step 1: Locate the red laser halo in this column
        red_rows = np.where(col_red > 0)[0]

        if len(red_rows) == 0:
            continue

        v_start = max(0, int(red_rows.min()) - ROI_PADDING)
        v_end = min(CALIB_HEIGHT, int(red_rows.max()) + ROI_PADDING + 1)

        # Step 2: Examine grayscale brightness inside the ROI
        roi = gray[v_start:v_end, u].astype(np.float32)

        if len(roi) == 0:
            continue

        peak_idx = int(np.argmax(roi))
        peak_val = float(roi[peak_idx])

        if peak_val < PEAK_MIN_BRIGHTNESS:
            continue

        # Step 3: Adaptive threshold around the bright core
        threshold = max(
            float(PEAK_MIN_BRIGHTNESS),
            peak_val * CORE_THRESHOLD_RATIO
        )

        left = peak_idx
        right = peak_idx

        while left > 0 and roi[left - 1] >= threshold:
            left -= 1

        while right < len(roi) - 1 and roi[right + 1] >= threshold:
            right += 1

        region = roi[left:right + 1]
        weights = np.maximum(region - threshold, 0.0)
        total_intensity = float(np.sum(weights))

        if total_intensity <= 0.0:
            continue

        positions = np.arange(
            v_start + left,
            v_start + right + 1,
            dtype=np.float64
        )

        v_center = float(np.sum(positions * weights) / total_intensity)

        candidates_u.append(float(u))
        candidates_v.append(v_center)

    if len(candidates_u) < 2:
        return [], []

    us_arr = np.array(candidates_u, dtype=np.float64)
    vs_arr = np.array(candidates_v, dtype=np.float64)

    keep = np.zeros(len(us_arr), dtype=bool)
    for i in range(len(us_arr)):
        close_prev = (
            (i > 0)
            and (abs(us_arr[i] - us_arr[i - 1]) <= 2.0)
            and (abs(vs_arr[i] - vs_arr[i - 1]) <= MAX_COLUMN_JUMP_PX)
        )
        close_next = (
            (i < len(us_arr) - 1)
            and (abs(us_arr[i + 1] - us_arr[i]) <= 2.0)
            and (abs(vs_arr[i + 1] - vs_arr[i]) <= MAX_COLUMN_JUMP_PX)
        )
        if close_prev or close_next:
            keep[i] = True

    return us_arr[keep].tolist(), vs_arr[keep].tolist()


# ============================================================
# 4. LASER TRIANGULATION
# ============================================================

def triangulate(us, vs):
    if len(us) == 0:
        return np.empty((0, 3), dtype=np.float64)

    pixels = np.column_stack(
        (us, vs)
    ).astype(np.float32).reshape(-1, 1, 2)

    # Undistort image coordinates into normalized
    # camera coordinates
    normalized = cv2.undistortPoints(
        pixels,
        K,
        dist
    ).reshape(-1, 2)

    # Camera viewing rays
    rays = np.column_stack((
        normalized,
        np.ones(len(normalized))
    ))

    # Intersect rays with laser plane
    denominator = rays @ laser_normal

    valid = np.abs(denominator) > 1e-6

    rays = rays[valid]
    denominator = denominator[valid]

    if len(rays) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Calculate intersection parameter
    t = -D / denominator

    # Keep points in front of camera
    positive_depth = t > 0

    rays = rays[positive_depth]
    t = t[positive_depth]

    if len(rays) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # 3D coordinates relative to camera
    points = rays * t[:, None]

    return points


# ============================================================
# 5. CAMERA VERTICAL MOTION COMPENSATION
# ============================================================

def compensate_camera_motion(points, frame_idx, fps):
    # Camera moves downward along positive Y
    elapsed_time = frame_idx / fps

    camera_y_offset = (
        CAMERA_SPEED_MM_S * elapsed_time
    )

    # Convert camera coordinates to common world coordinates
    world_points = points.copy()

    world_points[:, 1] += camera_y_offset

    return world_points


# ============================================================
# 6. PLY EXPORT
# ============================================================

def save_ply(filename, points, colors):
    if len(points) == 0:
        print("No points to save:", filename)
        return

    out_dir = os.path.dirname(filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    print(f"Saving {len(points)} points -> {filename}")

    with open(filename, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")

        f.write(f"element vertex {len(points)}\n")

        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")

        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")

        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(
                f"{p[0]:.4f} "
                f"{p[1]:.4f} "
                f"{p[2]:.4f} "
                f"{int(c[0])} "
                f"{int(c[1])} "
                f"{int(c[2])}\n"
            )


# ============================================================
# 7. PROCESS ALL THREE VIDEOS
# ============================================================

for video_file, angle in VIDEOS:
    if not os.path.exists(video_file):
        print("Video not found:", video_file)
        continue

    print("\n====================================")
    print("PROCESSING:", video_file)
    print("Physical rotation:", angle)
    print("====================================")

    cap = cv2.VideoCapture(video_file)

    if not cap.isOpened():
        print("Could not open video:", video_file)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = DEFAULT_FPS

    print("Video FPS:", fps)

    frame_idx = 0

    scan_points = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # --------------------------------------------
        # A. RESIZE FRAME
        # --------------------------------------------
        frame = cv2.resize(
            frame,
            (CALIB_WIDTH, CALIB_HEIGHT)
        )

        # --------------------------------------------
        # B. DETECT LASER
        # --------------------------------------------
        us, vs = detect_laser_pixels(frame)

        # --------------------------------------------
        # C. LASER TRIANGULATION
        # --------------------------------------------
        points = triangulate(us, vs)

        if len(points) > 0:
            # ----------------------------------------
            # D. CAMERA MOTION COMPENSATION
            # ----------------------------------------
            points = compensate_camera_motion(
                points,
                frame_idx,
                fps
            )

            scan_points.append(points)

        frame_idx += 1

        if frame_idx % 100 == 0:
            print(
                f"Frames: {frame_idx} | "
                f"Points: {sum(len(p) for p in scan_points)}"
            )

    cap.release()

    # --------------------------------------------
    # E. COMBINE ALL FRAMES
    # --------------------------------------------
    if not scan_points:
        print("No points generated for:", video_file)
        continue

    raw_points = np.vstack(scan_points)

    print("Raw reconstructed points:", len(raw_points))

    # --------------------------------------------
    # F. SAVE ORIGINAL WORLD-COORDINATE SCAN
    # --------------------------------------------
    color = SCAN_COLORS[angle]

    raw_colors = np.tile(
        color,
        (len(raw_points), 1)
    )

    base_name = os.path.basename(video_file).replace(".mp4", "_raw.ply")
    raw_filename = os.path.join(OUTPUT_DIR, base_name)

    save_ply(
        raw_filename,
        raw_points,
        raw_colors
    )

    print("Completed:", video_file)


# ============================================================
# 8. FINAL STATISTICS
# ============================================================

print("\n========== FINAL RESULTS ==========")

print("Camera origin:", CAMERA_ORIGIN)
print("Rotation axis:", ROTATION_CENTER)

print("Camera speed:", CAMERA_SPEED_MM_S, "mm/s")

print("\nGenerated files:")

print("1.", os.path.abspath(os.path.join(OUTPUT_DIR, "scan_0deg_raw.ply")))
print("2.", os.path.abspath(os.path.join(OUTPUT_DIR, "scan_120deg_raw.ply")))
print("3.", os.path.abspath(os.path.join(OUTPUT_DIR, "scan_240deg_raw.ply")))

print("\nRECONSTRUCTION COMPLETE!")