import numpy as np
import cv2
import glob
import os

# 1. Board parameters
checkerboard_size = (7, 7) 
square_size_mm = 25.0 

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
objp *= square_size_mm

objpoints = [] 
imgpoints = [] 

# 2. Load images (handles both jpg and png)
images = glob.glob('calibration_images/*.jpg') + glob.glob('calibration_images/*.png')
print(f"Found {len(images)} images. Detecting corners...")

success_count = 0

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find the chess board corners
    ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)

    if ret == True:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        success_count += 1
        print(f"[OK] Found corners in {os.path.basename(fname)}")
    else:
        print(f"[FAILED] Could not find all 49 corners in {os.path.basename(fname)}")

print(f"\nSuccessfully processed {success_count} out of {len(images)} images.")

if success_count > 0:
    # 3. Perform calibration
    print("Calculating calibration parameters... this may take a moment.")
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    print("\n--- RESULTS ---")
    print("Camera Intrinsic Matrix (K):\n", camera_matrix)
    print("\nDistortion Coefficients:\n", dist_coeffs)

    # Save the arrays to a file
    np.savez('camera_calibration.npz', mtx=camera_matrix, dist=dist_coeffs)
    print("\n[SAVED] Calibration parameters saved to 'camera_calibration.npz'")

    # 4. Calculate Reprojection Error using NumPy to prevent OpenCV 5.0 type mismatch
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        
        # Flatten and align arrays
        pts1 = imgpoints[i].reshape(-1, 2)
        pts2 = imgpoints2.reshape(-1, 2)
        
        # Calculate L2 norm using NumPy
        error = np.linalg.norm(pts1 - pts2) / len(pts1)
        mean_error += error

    final_error = mean_error/len(objpoints)
    print(f"\nTotal Reprojection Error: {final_error:.4f} pixels")
else:
    print("\nCalibration failed. No valid images found.")