
import cv2
import numpy as np
import os

# ============================================================
# 1. CONFIGURATION
# ============================================================

VIDEOS = [
    ("scan_0deg.mp4", 0),
    ("scan_120deg.mp4", 120),
    ("scan_240deg.mp4", 240)
]

# Calibration resolution
CALIB_WIDTH = 1280
CALIB_HEIGHT = 720

# Laser detection thresholds
MIN_INTENSITY_DIFF = 40
PEAK_MIN_BRIGHTNESS = 50

#Improvement for laser detection
CORE_THRESHOLD_RATIO = 0.65
ROI_PADDING = 6
# ============================================================
# 2. LASER DEBUG VIDEO GENERATION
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

    if fps <= 0:
        fps = 30

    width = CALIB_WIDTH
    height = CALIB_HEIGHT

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        print(f"ERROR: Cannot create output video {output_path}")
        cap.release()
        return

    frame_idx = 0

    print(f"\nProcessing: {video_path}")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # ----------------------------------------------------
        # Resize to calibration resolution
        # ----------------------------------------------------

        frame = cv2.resize(
            frame,
            (width, height)
        )

        # ----------------------------------------------------
        # Isolate red laser
        # ----------------------------------------------------

        B, G, R = cv2.split(frame)

        red_intensity = (
            R.astype(np.float32) -
            np.maximum(B, G).astype(np.float32)
        )

        red_intensity[
            red_intensity < MIN_INTENSITY_DIFF
        ] = 0

        # ----------------------------------------------------
        # Subpixel centroid detection per column
        # ----------------------------------------------------

        detected_count = 0


        # Convert original frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for u in range(width):

            col_red = red_intensity[:, u]

            # Step 1: Locate the red laser halo
            red_rows = np.where(col_red > 0)[0]

            if len(red_rows) == 0:
                continue

            # Approximate vertical region occupied by laser
            v_start = max(0, red_rows.min() - ROI_PADDING)
            v_end = min(height, red_rows.max() + ROI_PADDING + 1)

            # Step 2: Examine grayscale brightness in this region
            roi = gray[v_start:v_end, u].astype(np.float32)

            if len(roi) == 0:
                continue

            # Find brightest pixel (ideally white laser core)
            peak_idx = np.argmax(roi)
            peak_val = roi[peak_idx]

            if peak_val < PEAK_MIN_BRIGHTNESS:
                continue

            # Step 3: Adaptive threshold around the bright core
            threshold = max(
                PEAK_MIN_BRIGHTNESS,
                peak_val * CORE_THRESHOLD_RATIO
            )

            # Find contiguous bright region containing the peak
            left = peak_idx
            right = peak_idx

            while left > 0 and roi[left - 1] >= threshold:
                left -= 1

            while right < len(roi) - 1 and roi[right + 1] >= threshold:
                right += 1

            # Extract central bright stripe
            region = roi[left:right + 1]

            # Weighted centroid
            weights = np.maximum(region - threshold, 0)

            total_intensity = np.sum(weights)

            if total_intensity <= 0:
                continue

            positions = np.arange(
                v_start + left,
                v_start + right + 1
            )

            v_center = np.sum(positions * weights) / total_intensity

            # Step 4: Draw detected centre
            cv2.circle(
                frame,
                (u, int(round(v_center))),
                2,
                (0, 255, 0),
                -1
            )

            detected_count += 1

        # ----------------------------------------------------
        # Display debugging information
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Write output frame
        # ----------------------------------------------------

        writer.write(frame)

        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx} frames")

    # --------------------------------------------------------
    # Release resources
    # --------------------------------------------------------

    cap.release()
    writer.release()

    print(f"Completed: {output_path}")
    print(f"Total frames: {frame_idx}")


# ============================================================
# 3. PROCESS ALL THREE SCANS
# ============================================================

if __name__ == "__main__":

    for video_file, angle in VIDEOS:

        if os.path.exists(video_file):

            output_file = f"laser_debug_{angle}deg.mp4"

            print("\n" + "=" * 50)
            print(f"GENERATING DEBUG VIDEO: {angle} DEGREES")
            print("=" * 50)

            generate_laser_debug_video(
                video_file,
                output_file
            )

        else:

            print(f"\nWARNING: Video not found: {video_file}")

    print("\n" + "=" * 50)
    print("ALL DEBUG VIDEOS GENERATED!")
    print("=" * 50)
