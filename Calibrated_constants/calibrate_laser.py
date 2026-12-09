import numpy as np
import cv2
import glob
import os

if not os.path.exists('camera_calibration.npz'):
    exit()

calib_data = np.load('camera_calibration.npz')
camera_matrix = calib_data['mtx']
dist_coeffs = calib_data['dist']

checkerboard_size = (7, 7) 
square_size_mm = 25.0 

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
objp *= square_size_mm

images = glob.glob('laser_calibration_images/*.jpg') + glob.glob('laser_calibration_images/*.png')

all_laser_points_3d = []

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)
    if not ret:
        continue

    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    ret_pose, rvec, tvec = cv2.solvePnP(objp, corners2, camera_matrix, dist_coeffs)
    if not ret_pose:
        continue

    B, G, R = cv2.split(img)
    laser_mask = (R > 180) & (R > (B.astype(int) + 40))
    
    v_indices, u_indices = np.where(laser_mask)
    if len(u_indices) == 0:
        continue

    pts_uv = np.array(list(zip(u_indices, v_indices)), dtype=np.float32).reshape(-1, 1, 2)
    pts_undistorted = cv2.undistortPoints(pts_uv, camera_matrix, dist_coeffs, P=camera_matrix)

    R_matrix, _ = cv2.Rodrigues(rvec)
    
    for pt in pts_undistorted:
        u, v = pt[0][0], pt[0][1]
        ray = np.dot(np.linalg.inv(camera_matrix), np.array([u, v, 1.0]))
        
        N = R_matrix[:, 2]
        P0 = tvec.reshape(3)
        
        denominator = np.dot(N, ray)
        if abs(denominator) > 1e-6:
            lam = np.dot(N, P0) / denominator
            point_3d = lam * ray
            all_laser_points_3d.append(point_3d)

all_laser_points_3d = np.array(all_laser_points_3d)

if len(all_laser_points_3d) > 100:
    centroid = np.mean(all_laser_points_3d, axis=0)
    centered_pts = all_laser_points_3d - centroid
    
    # full_matrices=False keeps SVD numerically stable without memory overflow
    _, _, Vt = np.linalg.svd(centered_pts, full_matrices=False)
    normal = Vt[2, :] 
    
    A, B, C = normal
    D = -np.dot(normal, centroid)

    np.savez('laser_plane.npz', A=A, B=B, C=C, D=D)
    print(f"Laser Plane Equation: {A:.6f}x + {B:.6f}y + {C:.6f}z + {D:.6f} = 0")