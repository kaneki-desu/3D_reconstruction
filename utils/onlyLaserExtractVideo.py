import os
import cv2
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

root_location = r"../"

VIDEOS = [
    (os.path.join(root_location, "Scan", "scan_0deg.mp4"), 0),
    (os.path.join(root_location, "Scan", "scan_120deg.mp4"), 120),
    (os.path.join(root_location, "Scan", "scan_240deg.mp4"), 240),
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

# Calibration resolution
CALIB_WIDTH = 1280
CALIB_HEIGHT = 720

# Laser detection parameters (set by LIGHTING_THEME)
MIN_INTENSITY_DIFF = _theme["min_intensity_diff"]
PEAK_MIN_BRIGHTNESS = _theme["peak_min_brightness"]
CORE_THRESHOLD_RATIO = _theme["core_threshold_ratio"]
ROI_PADDING = _theme["roi_padding"]
MAX_COLUMN_JUMP_PX = _theme["max_column_jump_px"]


# ============================================================
# 2. LASER LINE DETECTION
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
# 3. LASER DEBUG VIDEO GENERATION
# ============================================================

def generate_laser_debug_video(video_path, output_path):
    """
    Generates a debug video showing:
    - Original camera footage
    - Green dots representing extracted subpixel laser points
    - Frame number
    - Number of detected laser points per frame
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    width = CALIB_WIDTH
    height = CALIB_HEIGHT

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        print(f"ERROR: Cannot create output video {output_path}")
        cap.release()
        return

    frame_idx = 0
    print(f"\nProcessing: {video_path} [theme={LIGHTING_THEME}]")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (width, height))

        us, vs = detect_laser_pixels(frame)

        for u_val, v_val in zip(us, vs):
            cv2.circle(
                frame,
                (int(round(u_val)), int(round(v_val))),
                2,
                (0, 255, 0),
                -1
            )

        detected_count = len(us)

        cv2.putText(
            frame,
            f"Frame: {frame_idx}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Detected laser points: {detected_count}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        writer.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx} frames")

    cap.release()
    writer.release()

    print(f"Completed: {output_path}")
    print(f"Total frames: {frame_idx}")


# ============================================================
# 4. PROCESS ALL THREE SCANS
# ============================================================

if __name__ == "__main__":
    for video_file, angle in VIDEOS:
        if os.path.exists(video_file):
            output_file = os.path.join(root_location, f"laser_debug_{angle}deg.mp4")

            print("\n" + "=" * 50)
            print(f"GENERATING DEBUG VIDEO: {angle} DEGREES ({LIGHTING_THEME.upper()})")
            print("=" * 50)

            generate_laser_debug_video(video_file, output_file)
        else:
            print(f"\nWARNING: Video not found: {video_file}")

    print("\n" + "=" * 50)
    print("ALL DEBUG VIDEOS GENERATED!")
    print("=" * 50)